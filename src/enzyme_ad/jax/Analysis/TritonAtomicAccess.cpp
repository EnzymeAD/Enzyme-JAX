//===- TritonAtomicAccess.cpp - TTIR write conflicts ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "TritonAtomicAccess.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "src/enzyme_ad/jax/Passes/RemoveAtomics.h"
#include "llvm/Support/MathExtras.h"
#include <isl/options.h>
#include <memory>

using namespace mlir;
namespace tt = mlir::triton;

namespace {
// The domain axes are (pid_x, pid_y, pid_z, logical tile indices...). Keep
// even unused axes: two programs or lanes using the same index must collide.
class TileAccess {
  isl::space space;
  isl::set box;
  SmallVector<unsigned> lanes;
  // Do not recursively expand an unbounded DAG of shared expressions.
  unsigned budget = 128;

  isl::aff variable(unsigned axis) const {
    return isl::aff::var_on_domain(isl::local_space(space), isl::dim::set,
                                   axis);
  }

  // ISL uses mathematical integers. Check *each* intermediate over the
  // unmasked launch before using it in an address or a mask constraint.
  bool fits(const isl::aff &expr, unsigned bits) const {
    return box.min_val(expr).ge(llvm::minIntN(bits)).is_true() &&
           box.max_val(expr).le(llvm::maxIntN(bits)).is_true();
  }

  // Walk through broadcasting and rank changes, tracking which output
  // coordinate a make_range denotes. A broadcasted unit range is constant.
  static bool peelShape(Value &value, SmallVectorImpl<unsigned> &axes) {
    if (auto expand = value.getDefiningOp<tt::ExpandDimsOp>()) {
      if (expand.getAxis() >= axes.size())
        return false;
      axes.erase(axes.begin() + expand.getAxis());
      value = expand.getSrc();
    } else if (auto cast = value.getDefiningOp<tt::BroadcastOp>()) {
      value = cast.getSrc();
    } else if (auto splat = value.getDefiningOp<tt::SplatOp>()) {
      if (isa<ShapedType>(splat.getSrc().getType()))
        return false;
      axes.clear();
      value = splat.getSrc();
    } else {
      return false;
    }
    return true;
  }

  isl::aff index(Value v, SmallVector<unsigned> axes) {
    if (!budget)
      return {};
    --budget;
    auto ty = dyn_cast<IntegerType>(getElementTypeOrSelf(v));
    if (!ty || (ty.getWidth() != 32 && ty.getWidth() != 64))
      return {};
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return isl::aff::zero_on_domain(space).add_constant(c.getSExtValue());
    if (auto pid = v.getDefiningOp<tt::GetProgramIdOp>())
      return variable(static_cast<unsigned>(pid.getAxis()));
    if (auto range = v.getDefiningOp<tt::MakeRangeOp>()) {
      if (axes.size() != 1 || range.getEnd() <= range.getStart() ||
          range.getEnd() > INT32_MAX)
        return {};
      auto start =
          isl::aff::zero_on_domain(space).add_constant(range.getStart());
      if (range.getEnd() - range.getStart() == 1)
        return start;
      return start.add(variable(axes.front()));
    }
    if (peelShape(v, axes))
      return index(v, axes);
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      return index(ext.getIn(), axes);

    Operation *op = v.getDefiningOp();
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      return {};
    auto a = index(op->getOperand(0), axes);
    auto b = index(op->getOperand(1), axes);
    if (a.is_null() || b.is_null())
      return {};
    isl::aff expr;
    if (isa<arith::AddIOp>(op))
      expr = a.add(b);
    else if (isa<arith::SubIOp>(op))
      expr = a.sub(b);
    else if (a.is_cst().is_true() || b.is_cst().is_true())
      expr = a.mul(b);
    if (expr.is_null() || !fits(expr, ty.getWidth()))
      return {};
    return expr;
  }

  // Ignoring an unknown predicate only enlarges the set of potential
  // writers. For example, a runtime tail bound need not be specialized.
  isl::set active(Value mask, SmallVector<unsigned> axes) {
    if (!mask || !budget)
      return box;
    --budget;
    if (peelShape(mask, axes))
      return active(mask, axes);
    if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
      auto lhs = active(both.getLhs(), axes);
      return lhs.intersect(active(both.getRhs(), axes));
    }
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return box;
    auto a = index(cmp.getLhs(), axes);
    auto b = index(cmp.getRhs(), axes);
    if (a.is_null() || b.is_null())
      return box;
    using Pred = arith::CmpIPredicate;
    switch (cmp.getPredicate()) {
    case Pred::slt:
      return box.intersect(a.lt_set(b));
    case Pred::sle:
      return box.intersect(a.le_set(b));
    case Pred::sgt:
      return box.intersect(b.lt_set(a));
    case Pred::sge:
      return box.intersect(b.le_set(a));
    case Pred::eq:
      return box.intersect(a.eq_set(b));
    default:
      return box;
    }
  }

public:
  TileAccess(isl::ctx ctx, ArrayRef<int64_t> grid, ArrayRef<int64_t> shape)
      : space(ctx, 0, grid.size() + shape.size()),
        box(isl::set::universe(space)) {
    SmallVector<int64_t> bounds(grid);
    bounds.append(shape.begin(), shape.end());
    for (auto [i, size] : llvm::enumerate(bounds)) {
      box = box.lower_bound_si(isl::dim::set, i, 0)
                .upper_bound_val(isl::dim::set, i, size - 1);
      if (i >= grid.size())
        lanes.push_back(i);
    }
  }

  bool isExclusive(tt::AtomicRMWOp op, BlockArgument base) {
    // The entire address chain must lead only to this one update. Accept
    // offsets on both sides of a pointer splat.
    isl::aff offset = isl::aff::zero_on_domain(space);
    Value ptr = op.getPtr();
    while (ptr != base) {
      if (!ptr.hasOneUse())
        return false;
      if (auto splat = ptr.getDefiningOp<tt::SplatOp>()) {
        if (isa<ShapedType>(splat.getSrc().getType()))
          return false;
        ptr = splat.getSrc();
        continue;
      }
      auto add = ptr.getDefiningOp<tt::AddPtrOp>();
      if (!add)
        return false;
      auto term = index(add.getOffset(), lanes);
      if (term.is_null())
        return false;
      offset = offset.add(term);
      ptr = add.getPtr();
    }
    // Leave room for byte scaling even for FP32 elements.
    if (!base.hasOneUse() || !fits(offset, 62))
      return false;
    auto writes = offset.as_map().intersect_domain(active(op.getMask(), lanes));
    if (writes.is_null())
      return false;
    auto conflicts = enzyme::getAtomicSelfConflicts(writes);
    return !conflicts.is_null() && conflicts.is_empty().is_true();
  }
};
} // namespace

bool mlir::enzyme::hasUniqueTritonWriters(tt::AtomicRMWOp op,
                                          BlockArgument base,
                                          ArrayRef<int64_t> grid) {
  if (grid.size() != 3 ||
      llvm::any_of(grid, [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
    return false;
  auto type = dyn_cast<RankedTensorType>(op.getVal().getType());
  if (!type || !type.hasStaticShape() || type.getEncoding())
    return false;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return false;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  // A failed or overly expensive proof must leave the atomic intact.
  isl_ctx_set_max_operations(ctx.get(), 100000);
  return TileAccess(ctx.get(), grid, type.getShape()).isExclusive(op, base);
}
#endif
