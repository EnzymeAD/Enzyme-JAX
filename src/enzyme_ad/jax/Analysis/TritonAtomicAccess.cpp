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
  arith::MinSIOp clipped = {};
  Value upper = {};
  int64_t limit = 0;
};
class TileAccess {
  isl::space space;
  isl::set box;
  SmallVector<unsigned> lanes;
  SmallVector<std::pair<Value, isl::aff>> limits;
  ArrayRef<LoopAxis> loops;
  const DenseMap<Value, int64_t> &constants;
  // Do not recursively expand an unbounded DAG of shared expressions.
  unsigned budget = 128;
  bool exactMask = true;
  // For split reductions the two loop dimensions follow the three
  // program dimensions. The remaining coordinates are tensor lanes.
  static constexpr unsigned subtileDim = 3, producerDim = 4;
  // Optional substitutions for the producer in a split reduction.
  Value remappedIV;
  isl::aff oldIV;
  std::optional<unsigned> remappedAxis;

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
    for (auto &[upper, limit] : limits)
      if (v == upper)
        return limit;
    if (v == remappedIV)
      return oldIV;
    for (auto [i, loop] : llvm::enumerate(loops)) {
      if (v == loop.iv)
        return variable(3 + i).scale(loop.step).add_constant(loop.lower);
      // Reverse addresses can reuse an expensive bound many times.
      // Reuse its exact value without spending the expression budget again.
      if (v == loop.upper && !loop.clipped)
        return isl::aff::zero_on_domain(space).add_constant(loop.limit);
    }
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c))) {
      if (!c.isSignedIntN(bits))
        return {};
      return isl::aff::zero_on_domain(space).add_constant(c.getSExtValue());
    }
    if (auto pid = v.getDefiningOp<tt::GetProgramIdOp>()) {
      unsigned axis = static_cast<unsigned>(pid.getAxis());
      return variable(axis == remappedAxis ? producerDim : axis);
    }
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
                         arith::DivSIOp, arith::RemSIOp, arith::DivUIOp,
                         arith::CeilDivUIOp, arith::MinSIOp, arith::MaxSIOp>(
            op))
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
    } else if (isa<arith::MinSIOp, arith::MaxSIOp>(op)) {
      // A clipped tile bound is affine if clipping is provably inactive.
      if (box.is_subset(a.le_set(b)).is_true())
        expr = isa<arith::MinSIOp>(op) ? a : b;
      else if (box.is_subset(b.le_set(a)).is_true())
        expr = isa<arith::MinSIOp>(op) ? b : a;
    } else if (b.is_cst().is_true() && b.constant_val().is_pos().is_true() &&
               box.min_val(a).is_nonneg().is_true()) {
      // Triton's signed division rounds toward zero. On this domain it
      // agrees with floor division, as used when unflattening a program id.
      if (isa<arith::RemSIOp>(op))
        expr = a.mod(b.constant_val());
      else if (isa<arith::CeilDivUIOp>(op))
        expr = a.scale_down(b.constant_val()).ceil();
      else
        expr = a.scale_down(b.constant_val()).floor();
    }
    if (expr.is_null() || !fits(expr, bits))
      return {};
    return expr;
  }

  // Ignoring an unknown predicate only enlarges the set of potential
  // writers. For example, a runtime tail bound need not be specialized.
  isl::set active(Value mask, SmallVector<unsigned> axes) {
    if (!mask)
      return box;
    auto unknown = [&] {
      exactMask = false;
      return box;
    };
    if (!budget)
      return unknown();
    --budget;
    if (peelShape(mask, axes))
      return active(mask, axes);
    if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
      auto lhs = active(both.getLhs(), axes);
      return lhs.intersect(active(both.getRhs(), axes));
    }
    if (auto inv = mask.getDefiningOp<arith::XOrIOp>()) {
      // Complement only an exact predicate. Inverting an overestimate
      // would discard potential writers.
      auto isTrue = [](Value v) {
        APInt c;
        return matchPattern(v, m_ConstantInt(&c)) && c.getBitWidth() == 1 &&
               c.isAllOnes();
      };
      Value input;
      if (isTrue(inv.getRhs()))
        input = inv.getLhs();
      else if (isTrue(inv.getLhs()))
        input = inv.getRhs();
      else
        return unknown();
      auto domain = active(input, axes);
      return exactMask ? box.subtract(domain) : unknown();
    }
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return unknown();
    using Pred = arith::CmpIPredicate;
    auto pred = cmp.getPredicate();
    auto a = index(cmp.getLhs(), axes);
    auto b = index(cmp.getRhs(), axes);
    // A partial final tile makes min(tile, end - base) piecewise affine.
    // For a signed upper bound the active lanes are the intersection of
    // two affine tests. Check both operands over the full launch before
    // restricting the domain. Keep the mask on the eventual store.
    if (!a.is_null() && b.is_null() &&
        (pred == Pred::slt || pred == Pred::sle)) {
      Value bound = cmp.getRhs();
      while (budget && peelShape(bound, axes))
        --budget;
      if (auto clip = bound.getDefiningOp<arith::MinSIOp>()) {
        auto x = index(clip.getLhs(), axes);
        auto y = index(clip.getRhs(), axes);
        if (!x.is_null() && !y.is_null())
          return pred == Pred::slt
                     ? box.intersect(a.lt_set(x)).intersect(a.lt_set(y))
                     : box.intersect(a.le_set(x)).intersect(a.le_set(y));
      }
    }
    if (a.is_null() || b.is_null())
      return unknown();
    switch (pred) {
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
      return unknown();
    }
  }

public:
  TileAccess(isl::ctx ctx, ArrayRef<int64_t> grid, ArrayRef<LoopAxis> loops,
             ArrayRef<int64_t> shape, const DenseMap<Value, int64_t> &constants)
      : space(ctx, 0,
              grid.size() + loops.size() + shape.size() +
                  llvm::count_if(loops,
                                 [](const LoopAxis &axis) {
                                   return static_cast<bool>(axis.clipped);
                                 })),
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

    // A final chunk can have fewer iterations than its neighbors. Give
    // each clipped upper bound a coordinate determined by the program and
    // outer loops. Both the iteration domain and reverse addresses such as
    // upper - 1 - iv must use the same value. Counting the entire cap would
    // also be unsound for the full-write proof.
    for (auto &axis : llvm::reverse(loops)) {
      auto min = axis.clipped;
      if (!min)
        continue;
      auto a = index(min.getLhs(), {});
      auto b = index(min.getRhs(), {});
      auto limit = variable(bounds.size() + limits.size());
      auto iv = index(axis.iv, {});
      if (a.is_null() || b.is_null() || iv.is_null()) {
        box = {};
        return;
      }
      auto left = limit.eq_set(a).intersect(a.le_set(b));
      auto right = limit.eq_set(b).intersect(b.lt_set(a));
      box = box.intersect(left.unite(right)).intersect(iv.lt_set(limit));
      if (box.is_null())
        return;
      limits.emplace_back(min.getResult(), limit);
    }
  }

  int64_t uniformWidth(Value value, int64_t width) {
    if (box.is_null() || lanes.size() != 1)
      return 1;
    auto offset = index(value, lanes);
    if (offset.is_null())
      return 1;
    // Forget the lane coordinate. If this is still a function of the
    // program and loop coordinates, lane zero represents the whole tile.
    unsigned lane = lanes.front();
    auto addresses = offset.as_map().intersect_domain(box);
    auto map = addresses.project_out(isl::dim::in, lane, 1);
    if (!map.is_null() && map.is_single_valued().is_true())
      return width;

    // A flat tile may span several complete rows. Preserve the group
    // number as an input and project out only the position within it.
    // Try descending powers of two, avoiding very short reductions.
    for (int64_t group = width / 2; group >= 16; group /= 2) {
      auto id = variable(lane).scale_down(group).floor();
      auto rows = addresses.flat_range_product(id.as_map())
                      .project_out(isl::dim::in, lane, 1)
                      .move_dims(isl::dim::in, lane, isl::dim::out, 1, 1);
      if (!rows.is_null() && rows.is_single_valued().is_true())
        return group;
    }
    return 1;
  }

  // A straddling tile may touch two or three rows without having any
  // aligned groups. Check that projection onto the candidate lanes
  // preserves the set of offsets for *each* program and loop iteration.
  SmallVector<int64_t> indexLeaders(Value value, int64_t width) {
    if (box.is_null() || lanes.size() != 1)
      return {};
    auto offset = index(value, lanes);
    if (offset.is_null())
      return {};
    unsigned lane = lanes.front();
    auto accesses = offset.as_map().intersect_domain(box);
    auto all = accesses.project_out(isl::dim::in, lane, 1);
    if (all.is_null())
      return {};
    auto position = [&](int64_t n) {
      return variable(lane).eq_set(
          isl::aff::zero_on_domain(space).add_constant(n));
    };
    auto covers = [&](const isl::set &selected) {
      auto seen = accesses.intersect_domain(selected).project_out(isl::dim::in,
                                                                  lane, 1);
      return !seen.is_null() && all.is_subset(seen).is_true();
    };
    auto ends = position(0).unite(position(width - 1));
    if (covers(ends))
      return {0, width - 1};
    if (covers(ends.unite(position(width / 2))))
      return {0, width - 1, width / 2};
    return {};
  }

  // Only replace a predicate if it has the same value for every program,
  // iteration and lane. An unknown conjunct can be ignored for checking
  // conflicts, but never for removing a bounds check.
  std::optional<bool> constantMask(Value mask) {
    if (box.is_null())
      return std::nullopt;
    auto domain = active(mask, lanes);
    if (domain.is_null() || !exactMask)
      return std::nullopt;
    if (domain.is_equal(box).is_true())
      return true;
    if (domain.is_empty().is_true())
      return false;
    return std::nullopt;
  }

  // Resolve a launch-dependent loop bound, such as min(ceil(T / BT), cap),
  // with the same checked integer arithmetic used for pointer offsets.
  std::optional<int64_t> constantBound(Value bound) {
    auto expr = index(bound, {});
    if (expr.is_null() || !expr.is_cst().is_true())
      return std::nullopt;
    auto c = expr.constant_val();
    if (!c.is_int().is_true() || !c.is_pos().is_true() ||
        !c.le(INT32_MAX).is_true())
      return std::nullopt;
    return c.get_num_si();
  }

  template <typename Op>
  isl::map writes(Op op, Value base, bool requireExact = false,
                  bool useGuards = false) {
    if (box.is_null())
      return {};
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
    // Leave room for signed byte scaling, including FP64 gradients.
    auto type = dyn_cast<tt::PointerType>(base.getType());
    if (!type || !fits(offset, type.getPointeeType().isF64() ? 61 : 62))
      return {};
    auto domain = active(op.getMask(), lanes);
    // An unknown mask may overestimate conflicts, but must never be
    // counted as a guaranteed store or used to synthesize a new load mask.
    if (requireExact && !exactMask)
      return {};
    // A reverse loop can read the final seed on just one iteration
    // and read the remaining seeds at shifted offsets on the others.
    // Keep the loop coordinate in the domain. In particular a repeated
    // access to a fixed address must still conflict across iterations.
    if (useGuards)
      if (auto branch = dyn_cast<scf::IfOp>(op->getParentOp())) {
        auto taken = active(branch.getCondition(), {});
        // An overestimated predicate cannot be complemented safely.
        if (exactMask && !taken.is_null())
          domain = op->getParentRegion() == &branch.getThenRegion()
                       ? domain.intersect(taken)
                       : domain.subtract(taken);
      }
    return offset.as_map().intersect_domain(domain);
  }

  // A conservative overestimate of the zero arm is sufficient.
  bool excludes(Value mask, const isl::set &domain) {
    auto zero = active(mask, lanes);
    return !zero.is_null() && zero.is_disjoint(domain).is_true();
  }

  // The caller checked a one-dimensional grid and a rank-one tile.
  isl::map linear(int32_t width, int32_t active, int32_t period = 0,
                  int32_t distance = 0) {
    isl::aff idx = variable(0).scale(width).add(variable(lanes.front()));
    auto high = isl::aff::zero_on_domain(space).add_constant(active);
    auto valid = box.intersect(idx.lt_set(high));
    if (!period)
      return idx.as_map().intersect_domain(valid);
    auto d = isl::aff::zero_on_domain(space).add_constant(distance);
    auto m = isl::aff::zero_on_domain(space).add_constant(period);
    auto inside = d.le_set(idx.mod(m.constant_val()));
    return idx.sub(d).as_map().intersect_domain(valid.intersect(inside));
  }

  // Box coordinates are [program x/y/z, subtile, contributor, lanes...].
  // Originally, contributor q visits [0, q * width) plus its diagonal,
  // or [0, (q + 1) * width) in a single loop. Partition that interval
  // into blocks of width and assign each block to program p. For a given
  // p, all q >= p contribute, with q == p handled by the diagonal if any.
  bool matches(tt::AtomicRMWOp update, tt::AtomicRMWOp diagonal,
               BlockArgument base, enzyme::TritonReductionSchedule schedule) {
    auto [axis, width, reverse] = schedule;
    auto loop = cast<scf::ForOp>(update->getParentOp());
    auto p = variable(axis), q = variable(producerDim);
    auto end = index(loop.getUpperBound(), {});
    auto bound = p.add_constant(diagonal ? 0 : 1).scale(width);
    if (end.is_null() || !box.is_subset(end.eq_set(bound)).is_true())
      return false;

    // The original diagonal gives the address and mask of the final store.
    // With no separate diagonal, specialize the original loop to q == p.
    remappedIV = loop.getInductionVar();
    oldIV = reverse ? isl::aff::zero_on_domain(space) : p.scale(width);
    auto owner = writes(diagonal ? diagonal : update, base);
    if (owner.is_null() || !exactMask ||
        !owner.project_out(isl::dim::in, producerDim, 1)
             .is_injective()
             .is_true())
      return false;

    auto first = p.add_constant(diagonal ? 1 : 0);
    box = box.intersect(first.le_set(q));
    remappedAxis = axis;
    oldIV = (reverse ? q.sub(first) : p)
                .scale(width)
                .add(variable(subtileDim).scale(loops.front().step));
    budget = 128;
    auto moved = writes(update, base);
    // Both masks must be exact. An overapproximation here could lose
    // contributions, or allow an out-of-bounds load of a partial sum.
    return exactMask && !moved.is_null() &&
           moved.is_equal(owner.intersect_domain(box)).is_true();
  }
};

static std::optional<SmallVector<LoopAxis>>
getLoopAxes(isl::ctx ctx, Operation *op, Block *entry, ArrayRef<int64_t> grid,
            const DenseMap<Value, int64_t> &constants, bool allowClipped,
            bool allowConditional = false) {
  SmallVector<LoopAxis> loops;
  for (Block *block = op->getBlock(); block != entry;) {
    // Ignoring a guard on the sole incoming edge is safe for conflict
    // checks. It cannot establish full write coverage.
    if (allowConditional && block->getSinglePredecessor() == entry)
      break;
    if (allowConditional && isa<scf::IfOp>(block->getParentOp())) {
      block = block->getParentOp()->getBlock();
      continue;
    }
    auto loop = dyn_cast<scf::ForOp>(block->getParentOp());
    if (!loop || loop.getUnsignedCmp())
      return std::nullopt;
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto ub = getConstantIntValue(loop.getUpperBound());
    if (!ub && !constants.empty())
      ub = TileAccess(ctx, grid, {}, {}, constants)
               .constantBound(loop.getUpperBound());
    arith::MinSIOp clipped;
    if (!ub && allowClipped) {
      clipped = loop.getUpperBound().getDefiningOp<arith::MinSIOp>();
      if (!clipped)
        return std::nullopt;
      ub = getConstantIntValue(clipped.getRhs());
      if (!ub)
        ub = getConstantIntValue(clipped.getLhs());
    }
    auto step = getConstantIntValue(loop.getStep());
    if (!lb || !ub || !step || *lb < 0 || *ub <= *lb || *ub > INT32_MAX ||
        *step <= 0 || *step > INT32_MAX)
      return std::nullopt;
    int64_t count = llvm::divideCeilSigned(*ub - *lb, *step);
    Value iv = loop.getInductionVar();
    if (!iv.getType().isInteger(64) &&
        ((!iv.getType().isInteger(32) && !iv.getType().isIndex()) ||
         *lb + count * *step > INT32_MAX))
      return std::nullopt;
    loops.push_back(
        {iv, *lb, *step, count, clipped, loop.getUpperBound(), *ub});
    block = loop->getBlock();
  }
  return loops;
}

template <typename Op>
static isl::map getWrites(isl::ctx ctx, Op op, BlockArgument base,
                          ArrayRef<int64_t> grid,
                          const DenseMap<Value, int64_t> &constants,
                          bool allowConditional = false,
                          bool requireExact = false, bool useGuards = false) {
  // A scalar row reduction has the same program and loop coordinates
  // as a tile, but no lane dimensions.
  ArrayRef<int64_t> shape;
  if (auto type = dyn_cast<RankedTensorType>(op.getPtr().getType())) {
    if (!type.hasStaticShape() || type.getEncoding())
      return {};
    shape = type.getShape();
  } else if (!isa<tt::PointerType>(op.getPtr().getType())) {
    return {};
  }
  auto loops = getLoopAxes(ctx, op, base.getOwner(), grid, constants,
                           /*allowClipped=*/true, allowConditional);
  if (!loops)
    return {};
  return TileAccess(ctx, grid, *loops, shape, constants)
      .writes(op, base, requireExact, useGuards);
}
static bool getLaunchConstants(BlockArgument base, ArrayRef<int64_t> grid,
                               ArrayRef<int64_t> gradientConstants,
                               DenseMap<Value, int64_t> &constants) {
  if (grid.size() != 3 || gradientConstants.size() % 2 != 0 ||
      llvm::any_of(grid, [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
    return false;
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
  return true;
}
} // namespace

template <typename Op>
static std::optional<DenseSet<Operation *>> getRevisitedAccesses(
    ArrayRef<Op> updates, BlockArgument base, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants, ArrayRef<tt::StoreOp> unpaired = {},
    bool useGuards = false) {
  DenseMap<Value, int64_t> constants;
  if (!getLaunchConstants(base, grid, gradientConstants, constants))
    return std::nullopt;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  // Share one budget across all sites, including cross-loop conflicts.
  // The four dK sites in Gated DeltaNet exceed 100k ISL operations.
  isl_ctx_set_max_operations(ctx.get(), 200000);
  auto empty = [](const isl::map &conflicts) {
    return !conflicts.is_null() && conflicts.is_empty().is_true();
  };
  DenseSet<Operation *> revisited;
  SmallVector<isl::map> previous;
  for (auto op : updates) {
    // Each arm of scf.if executes at most once per enclosing iteration.
    // Ignoring the predicate overestimates conflicts, which is safe for
    // ownership. Only locally paired seed accesses opt into guard analysis.
    // Full-write queries must still reject conditional stores.
    auto writes =
        getWrites(ctx.get(), op, base, grid, constants,
                  /*allowConditional=*/true, /*requireExact=*/false, useGuards);
    if (writes.is_null() || !empty(enzyme::getAtomicSelfConflicts(writes)))
      return std::nullopt;
    for (auto [other, prior] : llvm::zip(updates, previous)) {
      auto conflicts = enzyme::getAtomicConflicts(writes, prior);
      if (empty(conflicts))
        continue;
      // A barrier between sibling loops orders their lanes, but cannot
      // order two programs or two updates in the same loop.
      auto a = dyn_cast<scf::ForOp>(op->getParentOp());
      auto b = dyn_cast<scf::ForOp>(other->getParentOp());
      if (conflicts.is_null() || !a || !b || a == b ||
          a->getBlock() != base.getOwner() || b->getBlock() != base.getOwner())
        return std::nullopt;
      auto local = conflicts;
      for (unsigned d = 0; d < grid.size(); ++d)
        local = local.equate(isl::dim::in, d, isl::dim::out, d);
      if (local.is_null() || !conflicts.is_subset(local).is_true())
        return std::nullopt;
      // The use list need not be in execution order.
      revisited.insert(a->isBeforeInBlock(b) ? other : op);
    }
    previous.push_back(std::move(writes));
  }
  // A constant output can leave a clear with no corresponding seed load.
  // Prove it misses every read, including lanes in other programs. These
  // disposable zero stores need not be disjoint from each other.
  for (auto clear : unpaired) {
    auto writes = getWrites(ctx.get(), clear, base, grid, constants,
                            /*allowConditional=*/true);
    if (writes.is_null())
      return std::nullopt;
    auto range = writes.range();
    if (range.is_null() || llvm::any_of(previous, [&](const isl::map &prior) {
          return !range.is_disjoint(prior.range()).is_true();
        }))
      return std::nullopt;
  }
  return revisited;
}

std::optional<DenseSet<Operation *>> mlir::enzyme::getTritonRevisitedUpdates(
    ArrayRef<tt::AtomicRMWOp> updates, BlockArgument base,
    ArrayRef<int64_t> grid, ArrayRef<int64_t> gradientConstants) {
  return getRevisitedAccesses(updates, base, grid, gradientConstants);
}

bool mlir::enzyme::areDisjointTritonLoads(ArrayRef<tt::LoadOp> loads,
                                          BlockArgument base,
                                          ArrayRef<int64_t> grid,
                                          ArrayRef<int64_t> gradientConstants,
                                          ArrayRef<tt::StoreOp> unpaired,
                                          bool useGuards) {
  auto sites = getRevisitedAccesses(loads, base, grid, gradientConstants,
                                    unpaired, useGuards);
  return sites && sites->empty();
}

bool mlir::enzyme::areDisjointTritonStores(
    ArrayRef<tt::StoreOp> stores, BlockArgument base, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants) {
  if (stores.size() == 1)
    return isInjectiveTritonStore(stores.front(), base, grid,
                                  gradientConstants);
  auto sites = getRevisitedAccesses(stores, base, grid, gradientConstants);
  return sites && sites->empty();
}

std::optional<mlir::enzyme::TritonSegmentShift>
mlir::enzyme::getTritonSegmentShift(tt::AtomicRMWOp owner,
                                    tt::AtomicRMWOp shifted, tt::LoadOp seed,
                                    tt::LoadOp factor,
                                    BlockArgument destination,
                                    BlockArgument source, BlockArgument weight,
                                    Value zeroMask, ArrayRef<int64_t> grid,
                                    ArrayRef<int64_t> gradientConstants) {
  auto type = dyn_cast<RankedTensorType>(owner.getVal().getType());
  DenseMap<Value, int64_t> constants;
  if (!type || type.getRank() != 1 || type.getEncoding() ||
      !type.hasStaticShape() || seed.getType() != type ||
      factor.getType() != type || shifted.getVal().getType() != type ||
      !shifted.getMask() || grid.size() != 3 || grid[1] != 1 || grid[2] != 1 ||
      type.getDimSize(0) <= 0 || !llvm::isPowerOf2_64(type.getDimSize(0)) ||
      grid[0] > INT32_MAX / type.getDimSize(0) ||
      !getLaunchConstants(destination, grid, gradientConstants, constants))
    return std::nullopt;
  int32_t width = type.getDimSize(0);

  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 200000);
  auto access = [&]() {
    return TileAccess(ctx.get(), grid, {}, type.getShape(), constants);
  };
  auto home = access().writes(owner, destination, true);
  auto other = access().writes(shifted, destination, true);
  auto reads = access().writes(seed, source, true);
  auto coeff = access().writes(factor, weight, true);
  if (home.is_null() || other.is_null() || reads.is_null() || coeff.is_null() ||
      !home.is_equal(reads).is_true() || !home.is_empty().is_false() ||
      !other.is_empty().is_false() ||
      (zeroMask && !access().excludes(zeroMask, other.domain())))
    return std::nullopt;
  // A padded or rounded-up grid is fine if the active domain is exactly
  // a dense prefix. Infer its length from the map and prove every lane.
  auto last = home.range().dim_max_val(0);
  if (!last.is_int().is_true() || !last.ge(0).is_true() ||
      !last.lt(INT32_MAX).is_true())
    return std::nullopt;
  int32_t active = 1 + last.get_num_si();
  auto flat = access().linear(width, active);
  if (flat.is_null() || !flat.is_equal(home).is_true())
    return std::nullopt;
  // Guess the segment layout from the first contributor and first hole.
  // Prove the complete map, including all boundaries, before using it.
  auto from = home.intersect_domain(other.domain()).range();
  auto missing = home.range().subtract(other.range());
  if (from.is_null() || missing.is_null() || !missing.is_empty().is_false())
    return std::nullopt;
  auto skip = from.dim_min_val(0), first = missing.dim_min_val(0);
  if (!skip.is_int().is_true() || !first.is_int().is_true() ||
      !skip.gt(0).is_true() || !first.gt(0).is_true())
    return std::nullopt;
  int64_t distance = skip.get_num_si(), period = distance + first.get_num_si();
  if (period > INT32_MAX)
    return std::nullopt;
  auto expected = access().linear(width, active, period, distance);
  if (expected.is_null() || !expected.is_equal(other).is_true())
    return std::nullopt;
  // Reusing the current lane's factor is valid only at the same address.
  auto pairs = getAtomicConflicts(home, other);
  auto equal = getAtomicConflicts(coeff, coeff);
  if (pairs.is_null() || equal.is_null() || !pairs.is_subset(equal).is_true())
    return std::nullopt;
  return TritonSegmentShift{static_cast<int32_t>(period),
                            static_cast<int32_t>(distance), active};
}

std::optional<mlir::enzyme::TritonShiftedLoad>
mlir::enzyme::getTritonShiftedLoad(tt::AtomicRMWOp owner,
                                   tt::AtomicRMWOp shifted, tt::LoadOp load,
                                   BlockArgument destination,
                                   BlockArgument source, ArrayRef<int64_t> grid,
                                   ArrayRef<int64_t> gradientConstants) {
  auto type = dyn_cast<RankedTensorType>(owner.getVal().getType());
  DenseMap<Value, int64_t> constants;
  auto loadType = dyn_cast<RankedTensorType>(load.getType());
  if (!type || !type.hasStaticShape() || type.getEncoding() || !loadType ||
      loadType.getEncoding() || loadType.getShape() != type.getShape() ||
      shifted.getVal().getType() != type || owner.getMask() || load.getMask() ||
      !getLaunchConstants(destination, grid, gradientConstants, constants))
    return std::nullopt;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  // A common batch base can include an unknown runtime stride. Compare
  // offsets relative to it, preserving the batch id as an extra coordinate.
  // This proves ownership within each batch only, so keep a final atomic.
  Value base = destination;
  std::optional<unsigned> batch;
  Value ptr = owner.getPtr();
  while (isa<RankedTensorType>(ptr.getType())) {
    auto *op = ptr.getDefiningOp();
    if (!op ||
        !isa<tt::SplatOp, tt::AddPtrOp, tt::BroadcastOp, tt::ExpandDimsOp>(op))
      return std::nullopt;
    ptr = op->getOperand(0);
  }
  if (auto add = ptr.getDefiningOp<tt::AddPtrOp>();
      add && add.getPtr() == destination) {
    auto scalar = [](Value v) {
      if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
        return ext.getIn();
      return v;
    };
    if (auto mul = add.getOffset().getDefiningOp<arith::MulIOp>())
      for (unsigned i : {0u, 1u}) {
        auto pid =
            scalar(mul->getOperand(i)).getDefiningOp<tt::GetProgramIdOp>();
        auto stride = dyn_cast<BlockArgument>(scalar(mul->getOperand(1 - i)));
        if (pid && stride && stride.getOwner() == destination.getOwner() &&
            !constants.count(stride)) {
          batch = static_cast<unsigned>(pid.getAxis());
          base = add;
        }
      }
  }
  auto access = [&](auto op, Value root) {
    auto map = TileAccess(ctx.get(), grid, {}, type.getShape(), constants)
                   .writes(op, root, /*requireExact=*/true);
    if (!map.is_null() && batch && root == base)
      map = map.add_dims(isl::dim::out, 1)
                .equate(isl::dim::in, *batch, isl::dim::out, 1);
    return map;
  };
  auto home = access(owner, base);
  auto other = access(shifted, base);
  auto reads = access(load, source);
  if (home.is_null() || other.is_null() || reads.is_null() ||
      !home.is_injective().is_true() || !other.is_injective().is_true() ||
      !other.range().is_subset(home.range()).is_true())
    return std::nullopt;

  // Join on the gradient address to get owner -> contributor. The source
  // need not have the layout of the destination, but the displacement
  // between the two source addresses must be constant.
  auto pairs = getAtomicConflicts(home, other);
  auto offsets = reads.reverse().apply_range(pairs).apply_range(reads).deltas();
  if (offsets.is_null())
    return std::nullopt;
  auto offset = offsets.dim_min_val(0);
  if (!offset.is_int().is_true() ||
      !offset.eq(offsets.dim_max_val(0)).is_true() ||
      !offset.ge(INT32_MIN).is_true() || !offset.le(INT32_MAX).is_true())
    return std::nullopt;

  // Grid bounds can exceed the runtime launch. Only accept contributors
  // in this program or the next one on a single axis. Then truncating the
  // grid only discards incoming contributions at the new last program.
  auto deltas = pairs.deltas();
  if (deltas.is_null())
    return std::nullopt;
  std::optional<unsigned> axis;
  for (unsigned i = 0; i < grid.size(); ++i) {
    if (!deltas.dim_min_val(i).eq(0).is_true())
      return std::nullopt;
    auto max = deltas.dim_max_val(i);
    if (max.eq(0).is_true())
      continue;
    if (axis || !max.eq(1).is_true())
      return std::nullopt;
    axis = i;
  }
  if (!axis)
    return std::nullopt;
  // Each destination has at most one contributor. Every lane of an
  // earlier program needs one, and the last program needs exactly the
  // same local prefix. Check sets for equality, including any holes.
  auto local = pairs.equate(isl::dim::in, *axis, isl::dim::out, *axis).domain();
  auto all = home.domain();
  auto earlier = all.upper_bound_val(isl::dim::set, *axis, grid[*axis] - 2);
  if (!pairs.domain().is_equal(local.unite(earlier)).is_true())
    return std::nullopt;
  for (unsigned lane = 0; lane < type.getRank(); ++lane) {
    unsigned dim = grid.size() + lane;
    auto last = local.dim_max_val(dim);
    if (!llvm::isPowerOf2_64(type.getDimSize(lane)) ||
        type.getDimSize(lane) > INT32_MAX || !last.is_int().is_true() ||
        !last.lt(type.getDimSize(lane) - 1).is_true())
      continue;
    if (!all.upper_bound_val(isl::dim::set, dim, last)
             .is_equal(local)
             .is_true())
      continue;
    // A factor broadcast on this axis may vary on every other axis.
    if (shifted.getVal() != load.getResult())
      for (unsigned i = grid.size(); i < grid.size() + type.getRank(); ++i)
        if (i != dim && (!deltas.dim_min_val(i).eq(0).is_true() ||
                         !deltas.dim_max_val(i).eq(0).is_true()))
          return std::nullopt;
    return TritonShiftedLoad{
        *axis, lane, static_cast<int32_t>(last.get_num_si() + 1),
        static_cast<int32_t>(offset.get_num_si()), batch.has_value()};
  }
  return std::nullopt;
}

static void
inspectRankOneIndex(Value value, BlockArgument base, ArrayRef<int64_t> grid,
                    ArrayRef<int64_t> gradientConstants,
                    llvm::function_ref<void(TileAccess &, int64_t)> inspect) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  DenseMap<Value, int64_t> constants;
  if (!type || type.getRank() != 1 || type.getEncoding() ||
      type.getDimSize(0) <= 1 || !llvm::isPowerOf2_64(type.getDimSize(0)) ||
      !value.getDefiningOp() ||
      !getLaunchConstants(base, grid, gradientConstants, constants))
    return;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  auto loops =
      getLoopAxes(ctx.get(), value.getDefiningOp(), base.getOwner(), grid,
                  constants, /*allowClipped=*/false, /*allowConditional=*/true);
  if (!loops)
    return;
  TileAccess access(ctx.get(), grid, *loops, type.getShape(), constants);
  inspect(access, type.getDimSize(0));
}

int64_t
mlir::enzyme::getTritonUniformWidth(Value value, BlockArgument base,
                                    ArrayRef<int64_t> grid,
                                    ArrayRef<int64_t> gradientConstants) {
  int64_t group = 1;
  inspectRankOneIndex(value, base, grid, gradientConstants,
                      [&](TileAccess &access, int64_t width) {
                        group = access.uniformWidth(value, width);
                      });
  return group;
}

SmallVector<int64_t>
mlir::enzyme::getTritonIndexLeaders(Value value, BlockArgument base,
                                    ArrayRef<int64_t> grid,
                                    ArrayRef<int64_t> gradientConstants) {
  SmallVector<int64_t> lanes;
  inspectRankOneIndex(value, base, grid, gradientConstants,
                      [&](TileAccess &access, int64_t width) {
                        lanes = access.indexLeaders(value, width);
                      });
  return lanes;
}

SmallVector<std::pair<Value, bool>>
mlir::enzyme::getTritonConstantMasks(tt::FuncOp fn, ArrayRef<int64_t> grid,
                                     ArrayRef<int64_t> gradientConstants) {
  DenseMap<Value, int64_t> constants;
  if (!fn.getNumArguments() ||
      !getLaunchConstants(fn.getArgument(0), grid, gradientConstants,
                          constants))
    return {};
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return {};
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  SmallVector<std::pair<Value, bool>> masks;
  fn.walk([&](arith::CmpIOp cmp) {
    ArrayRef<int64_t> shape;
    if (auto type = dyn_cast<RankedTensorType>(cmp.getType())) {
      if (!type.hasStaticShape() || type.getEncoding() ||
          llvm::is_contained(type.getShape(), 0))
        return;
      shape = type.getShape();
    } else if (!cmp.getType().isInteger(1)) {
      return;
    }
    // Avoid constructing a piecewise domain for every comparison.
    // Reserve that proof for ownership and full-write queries.
    auto loops = getLoopAxes(ctx.get(), cmp, &fn.getBody().front(), grid,
                             constants, /*allowClipped=*/false);
    if (!loops)
      return;
    TileAccess access(ctx.get(), grid, *loops, shape, constants);
    if (auto value = access.constantMask(cmp))
      masks.emplace_back(cmp.getResult(), *value);
  });
  return masks;
}

std::optional<int64_t> mlir::enzyme::getTritonLoopBound(
    tt::FuncOp fn, Value bound, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants) {
  DenseMap<Value, int64_t> constants;
  if (!fn.getNumArguments() ||
      !getLaunchConstants(fn.getArgument(0), grid, gradientConstants, constants))
    return std::nullopt;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                       isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  return TileAccess(ctx.get(), grid, {}, {}, constants).constantBound(bound);
}

template <typename Op>
static bool isInjective(Op op, BlockArgument base, ArrayRef<int64_t> grid,
                        ArrayRef<int64_t> gradientConstants, bool local) {
  DenseMap<Value, int64_t> constants;
  if (!getLaunchConstants(base, grid, gradientConstants, constants))
    return false;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return false;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  auto access = getWrites(ctx.get(), op, base, grid, constants,
                          /*allowConditional=*/local);
  if (access.is_null())
    return false;
  if (!local)
    return access.is_injective().is_true();
  // Keep the actual grid. An index or the trip count can depend on the
  // program ID even when checking only conflicts within a CTA.
  auto conflicts = enzyme::getAtomicSelfConflicts(access);
  for (unsigned d = 0; d < grid.size() && !conflicts.is_null(); ++d)
    conflicts = conflicts.equate(isl::dim::in, d, isl::dim::out, d);
  return !conflicts.is_null() && conflicts.is_empty().is_true();
}

bool mlir::enzyme::isInjectiveTritonStore(tt::StoreOp store, BlockArgument base,
                                          ArrayRef<int64_t> grid,
                                          ArrayRef<int64_t> gradientConstants) {
  return isInjective(store, base, grid, gradientConstants, /*local=*/false);
}

bool mlir::enzyme::isLocallyInjectiveTritonUpdate(
    tt::AtomicRMWOp update, BlockArgument base, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants) {
  return isInjective(update, base, grid, gradientConstants, /*local=*/true);
}

std::optional<int64_t> mlir::enzyme::getTritonWrittenElements(
    ArrayRef<tt::StoreOp> stores, BlockArgument base, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants) {
  DenseMap<Value, int64_t> constants;
  if (stores.empty() ||
      !getLaunchConstants(base, grid, gradientConstants, constants))
    return std::nullopt;
  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 100000);
  isl::set written;
  for (auto store : stores) {
    // Unlike injectivity, coverage needs the exact set of active lanes.
    auto access = getWrites(ctx.get(), store, base, grid, constants,
                            /*allowConditional=*/false, /*requireExact=*/true);
    if (access.is_null())
      return std::nullopt;
    auto range = access.range();
    written = written.is_null() ? range : written.unite(range);
    if (written.is_null())
      return std::nullopt;
  }
  auto last = written.dim_max_val(0);
  if (!last.is_int().is_true() || !last.is_nonneg().is_true())
    return std::nullopt;
  auto dense = isl::set::universe(written.get_space())
                   .lower_bound_si(isl::dim::set, 0, 0)
                   .upper_bound_val(isl::dim::set, 0, last);
  if (!written.is_equal(dense).is_true())
    return std::nullopt;
  return last.get_num_si() + 1;
}

std::optional<mlir::enzyme::TritonReductionSchedule>
mlir::enzyme::getTritonReductionSchedule(tt::AtomicRMWOp update,
                                         tt::AtomicRMWOp diagonal,
                                         BlockArgument base,
                                         ArrayRef<int64_t> grid,
                                         ArrayRef<int64_t> gradientConstants) {
  DenseMap<Value, int64_t> constants;
  auto type = dyn_cast<RankedTensorType>(update.getVal().getType());
  if (!type || !type.hasStaticShape() || type.getEncoding() ||
      !getLaunchConstants(base, grid, gradientConstants, constants))
    return std::nullopt;
  auto validLoop = [&](scf::ForOp loop) {
    return loop && loop->getBlock() == base.getOwner() &&
           !loop.getUnsignedCmp() &&
           (loop.getInductionVar().getType().isInteger(32) ||
            loop.getInductionVar().getType().isInteger(64)) &&
           getConstantIntValue(loop.getLowerBound()) == 0;
  };
  auto loop = dyn_cast<scf::ForOp>(update->getParentOp());
  if (!validLoop(loop))
    return std::nullopt;
  auto step = getConstantIntValue(loop.getStep());
  if (!step || *step <= 0 || *step > INT32_MAX)
    return std::nullopt;
  int64_t width = *step;
  Value subtile;
  if (diagonal) {
    if (diagonal.getVal().getType() != type)
      return std::nullopt;
    // Canonicalization folds a one-trip diagonal into the entry block.
    // It owns exactly one subtile. Prove the same mask and address
    // equality as for a loop, with a singleton subtile dimension.
    if (diagonal->getBlock() == base.getOwner()) {
      if (!diagonal->isBeforeInBlock(loop))
        return std::nullopt;
    } else {
      auto diag = dyn_cast<scf::ForOp>(diagonal->getParentOp());
      if (!validLoop(diag) || diag == loop || !diag->isBeforeInBlock(loop) ||
          getConstantIntValue(diag.getStep()) != step)
        return std::nullopt;
      width = getConstantIntValue(diag.getUpperBound()).value_or(0);
      if (width <= 0 || width % *step)
        return std::nullopt;
      subtile = diag.getInductionVar();
    }
  }

  std::unique_ptr<isl_ctx, decltype(&isl_ctx_free)> ctx(isl_ctx_alloc(),
                                                        isl_ctx_free);
  if (!ctx)
    return std::nullopt;
  isl_options_set_on_error(ctx.get(), ISL_ON_ERROR_CONTINUE);
  isl_ctx_set_max_operations(ctx.get(), 300000);
  for (unsigned axis = 0; axis < 3; ++axis) {
    if (grid[axis] <= 1 || width > INT32_MAX / grid[axis])
      continue;
    LoopAxis axes[] = {{subtile, 0, *step, width / *step},
                       {Value(), 0, 1, grid[axis]}};
    for (bool reverse : {false, true}) {
      TritonReductionSchedule schedule{axis, width, reverse};
      TileAccess access(ctx.get(), grid, axes, type.getShape(), constants);
      if (access.matches(update, diagonal, base, schedule))
        return schedule;
    }
  }
  return std::nullopt;
}
#endif
