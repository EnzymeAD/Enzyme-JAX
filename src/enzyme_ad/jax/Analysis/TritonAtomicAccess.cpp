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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "src/enzyme_ad/jax/Passes/RemoveAtomics.h"
#include "llvm/Support/MathExtras.h"
#include <isl/options.h>
#include <memory>

using namespace mlir;
namespace tt = mlir::triton;

namespace {
// Keep every axis, including unused ones. Programs, iterations and lanes
// that compute the same offset must collide even within a single site.
struct LoopAxis {
  Value iv;
  int64_t lower, step, count;
};
class TileAccess {
  isl::space space;
  isl::set box;
  SmallVector<unsigned> lanes;
  ArrayRef<LoopAxis> loops;
  const DenseMap<Value, int64_t> &constants;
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
    Type ty = getElementTypeOrSelf(v);
    if (!ty.isInteger(32) && !ty.isInteger(64) && !ty.isIndex())
      return {};
    unsigned bits = ty.isInteger(64) ? 64 : 32;
    if (auto it = constants.find(v); it != constants.end())
      return isl::aff::zero_on_domain(space).add_constant(it->second);
    for (auto [i, loop] : llvm::enumerate(loops))
      if (v == loop.iv)
        return variable(3 + i).scale(loop.step).add_constant(loop.lower);
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c))) {
      if (!c.isSignedIntN(bits))
        return {};
      return isl::aff::zero_on_domain(space).add_constant(c.getSExtValue());
    }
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

    if (auto cast = v.getDefiningOp<arith::IndexCastOp>()) {
      auto expr = index(cast.getIn(), axes);
      return !expr.is_null() && fits(expr, bits) ? expr : isl::aff();
    }
    Operation *op = v.getDefiningOp();
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                         arith::DivSIOp, arith::RemSIOp>(op))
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
    else if (isa<arith::MulIOp>(op)) {
      if (a.is_cst().is_true() || b.is_cst().is_true())
        expr = a.mul(b);
    } else if (b.is_cst().is_true() && b.constant_val().is_pos().is_true() &&
               box.min_val(a).is_nonneg().is_true()) {
      // Triton's signed division rounds toward zero. On this domain it
      // agrees with floor division, as used when unflattening a program id.
      expr = isa<arith::DivSIOp>(op) ? a.scale_down(b.constant_val()).floor()
                                     : a.mod(b.constant_val());
    }
    if (expr.is_null() || !fits(expr, bits))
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
  TileAccess(isl::ctx ctx, ArrayRef<int64_t> grid, ArrayRef<LoopAxis> loops,
             ArrayRef<int64_t> shape, const DenseMap<Value, int64_t> &constants)
      : space(ctx, 0, grid.size() + loops.size() + shape.size()),
        box(isl::set::universe(space)), loops(loops), constants(constants) {
    SmallVector<int64_t> bounds(grid);
    for (auto &loop : loops)
      bounds.push_back(loop.count);
    bounds.append(shape.begin(), shape.end());
    for (auto [i, size] : llvm::enumerate(bounds)) {
      box = box.lower_bound_si(isl::dim::set, i, 0)
                .upper_bound_val(isl::dim::set, i, size - 1);
      if (i >= grid.size() + loops.size())
        lanes.push_back(i);
    }
  }

  isl::map writes(tt::AtomicRMWOp op, BlockArgument base) {
    isl::aff offset = isl::aff::zero_on_domain(space);
    Value ptr = op.getPtr();
    auto axes = lanes;
    while (ptr != base) {
      if (peelShape(ptr, axes))
        continue;
      auto add = ptr.getDefiningOp<tt::AddPtrOp>();
      if (!add)
        return {};
      auto term = index(add.getOffset(), axes);
      if (term.is_null())
        return {};
      offset = offset.add(term);
      ptr = add.getPtr();
    }
    // Leave room for byte scaling even for FP32 elements.
    if (!fits(offset, 62))
      return {};
    return offset.as_map().intersect_domain(active(op.getMask(), lanes));
  }
};

static isl::map getWrites(isl::ctx ctx, tt::AtomicRMWOp op, BlockArgument base,
                          ArrayRef<int64_t> grid,
                          const DenseMap<Value, int64_t> &constants) {
  auto type = dyn_cast<RankedTensorType>(op.getVal().getType());
  if (!type || !type.hasStaticShape() || type.getEncoding())
    return {};
  SmallVector<LoopAxis> loops;
  for (Block *block = op->getBlock(); block != base.getOwner();) {
    auto loop = dyn_cast<scf::ForOp>(block->getParentOp());
    if (!loop || loop.getUnsignedCmp())
      return {};
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto ub = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lb || !ub || !step || *lb < 0 || *ub <= *lb || *ub > INT32_MAX ||
        *step <= 0 || *step > INT32_MAX)
      return {};
    int64_t count = llvm::divideCeilSigned(*ub - *lb, *step);
    Value iv = loop.getInductionVar();
    if (!iv.getType().isInteger(64) &&
        ((!iv.getType().isInteger(32) && !iv.getType().isIndex()) ||
         *lb + count * *step > INT32_MAX))
      return {};
    loops.push_back({iv, *lb, *step, count});
    block = loop->getBlock();
  }
  return TileAccess(ctx, grid, loops, type.getShape(), constants)
      .writes(op, base);
}
} // namespace

bool mlir::enzyme::hasUniqueTritonWriters(ArrayRef<tt::AtomicRMWOp> updates,
                                          BlockArgument base,
                                          ArrayRef<int64_t> grid,
                                          ArrayRef<int64_t> gradientConstants) {
  if (grid.size() != 3 || gradientConstants.size() % 2 != 0 ||
      llvm::any_of(grid, [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
    return false;
  DenseMap<Value, int64_t> constants;
  Block *entry = base.getOwner();
  for (size_t i = 0; i < gradientConstants.size(); i += 2) {
    int64_t pos = gradientConstants[i], value = gradientConstants[i + 1];
    if (pos < 0 || pos >= entry->getNumArguments() || !llvm::isInt<32>(value))
      return false;
    Value arg = entry->getArgument(pos);
    if (!arg.getType().isInteger(32) ||
        !constants.try_emplace(arg, value).second)
      return false;
  }
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return false;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  // Share one budget across all sites. A failed proof keeps all atomics.
  isl_ctx_set_max_operations(ctx.get(), 100000);
  auto empty = [](const isl::map &conflicts) {
    return !conflicts.is_null() && conflicts.is_empty().is_true();
  };
  SmallVector<isl::map> previous;
  for (auto op : updates) {
    auto writes = getWrites(ctx.get(), op, base, grid, constants);
    if (writes.is_null() || !empty(getAtomicSelfConflicts(writes)))
      return false;
    // Different instructions are distinct writers even at identical
    // program, iteration and lane coordinates.
    for (const auto &other : previous)
      if (!empty(getAtomicConflicts(writes, other)))
        return false;
    previous.push_back(std::move(writes));
  }
  return true;
}
#endif
