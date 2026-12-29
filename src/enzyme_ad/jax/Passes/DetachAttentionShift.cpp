//===- DetachAttentionShift.cpp - Online attention derivatives ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonReductionUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

using namespace mlir;
namespace {
namespace tt = mlir::triton;
using namespace mlir::enzyme::triton_detail;

// Recover a row vector broadcast over the columns of a tile.
static Value rows(Value tile) {
  unsigned axis;
  Value value = unbroadcast(tile, axis, /*exclusive=*/true);
  return value && axis == 1 ? value : Value();
}

struct State {
  Value peak, mass, numerator;
};

// Follow a tile recurrence through enclosing loops without making any
// assumptions about the trip counts, visited blocks or their order.
// Each loop must carry the same three values from entry to exit, although
// it can permute the slots and carry other state. None of the three may
// escape between loops, including into the while condition.
static std::optional<State> matchLoops(scf::YieldOp yield, State in, State out,
                                       bool guarded) {
  bool inner = true;
  while (yield) {
    Operation *loop = yield->getParentOp();
    ValueRange args, init;
    auto w = dyn_cast<scf::WhileOp>(loop);
    if (auto f = dyn_cast<scf::ForOp>(loop)) {
      args = f.getRegionIterArgs();
      init = f.getInitArgs();
    } else if (w && yield->getBlock() == w.getAfterBody()) {
      args = w.getAfterArguments();
      init = w.getInits();
    } else {
      return std::nullopt;
    }

    auto trace = [&](Value &arg, Value &next, bool innerPeak = false) {
      auto it = llvm::find(args, arg);
      if (it == args.end())
        return false;
      unsigned index = it - args.begin();
      if (index >= init.size() || index >= yield.getNumOperands() ||
          yield.getOperand(index) != next ||
          (!innerPeak && (!arg.hasOneUse() || !next.hasOneUse())))
        return false;
      if (w) {
        Value before = w.getBeforeArguments()[index];
        if (w.getConditionOp().getArgs()[index] != before ||
            !before.hasOneUse())
          return false;
      }
      arg = init[index];
      next = loop->getResult(index);
      return true;
    };
    // The innermost peak also feeds the two shifts checked at the dot.
    if (!trace(in.peak, out.peak, inner) || !trace(in.mass, out.mass) ||
        !trace(in.numerator, out.numerator))
      return std::nullopt;
    inner = false;

    // With a finite first tile, exp(-inf - m) zeroes an initial unit
    // mass as well. Guarded recurrences may see entirely empty tiles.
    if (matchPattern(in.peak, m_NegInfFloat()) &&
        (matchPattern(in.mass, m_PosZeroFloat()) ||
         (!guarded && matchPattern(in.mass, m_OneFloat()))) &&
        matchPattern(in.numerator, m_PosZeroFloat()))
      return out;

    yield = dyn_cast<scf::YieldOp>(loop->getBlock()->getTerminator());
  }
  return std::nullopt;
}

// A masked query can substitute a constant denominator on lanes that
// are never stored. Check the store itself. Sharing the denominator
// predicate with a score load is not enough to hide the quotient or LSE.
static bool storedOnRows(Value value, Value active) {
  if (!value.hasOneUse())
    return false;
  auto store = dyn_cast<tt::StoreOp>(*value.getUsers().begin());
  if (!store || store.getValue() != value || !store.getMask())
    return false;
  auto covers = [&](Value mask) {
    if (mask == active)
      return true;
    unsigned axis;
    return unbroadcast(mask, axis, /*exclusive=*/false) == active && axis == 1;
  };
  Value mask = store.getMask();
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return covers(mask) || covers(both.getLhs()) || covers(both.getRhs());
  return covers(mask);
}

// Accept numerator / mass or numerator * (1 / mass), and optionally
// peak + log(mass). Both expressions are invariant to the same shift.
static bool matchOutputs(State s, bool base2) {
  arith::AddFOp lse;
  if (!s.numerator.hasOneUse())
    return false;
  Operation *user = *s.numerator.getUsers().begin();
  Value scale;
  if (auto div = dyn_cast<arith::DivFOp>(user)) {
    if (div.getLhs() != s.numerator || div.getRoundingmode())
      return false;
    scale = div.getRhs();
  } else if (auto mul = dyn_cast<arith::MulFOp>(user)) {
    if (mul.getRoundingmode())
      return false;
    scale = mul.getOperand(mul.getLhs() == s.numerator ? 1 : 0);
  } else {
    return false;
  }

  Value mass = rows(scale);
  if (!mass)
    return false;
  Operation *normalize =
      scale.getDefiningOp<tt::BroadcastOp>().getSrc().getDefiningOp();
  if (isa<arith::MulFOp>(user)) {
    auto inv = mass.getDefiningOp<arith::DivFOp>();
    if (!inv || !inv->hasOneUse() || inv.getRoundingmode() ||
        !matchPattern(inv.getLhs(), m_OneFloat()))
      return false;
    normalize = inv;
    mass = inv.getRhs();
  }

  Value active;
  if (mass != s.mass) {
    auto safe = mass.getDefiningOp<arith::SelectOp>();
    if (!safe)
      return false;
    if (safe.getTrueValue() == s.mass) {
      active = safe.getCondition();
      if (!s.mass.hasOneUse() ||
          !matchPattern(safe.getFalseValue(), m_OneFloat()) ||
          !storedOnRows(user->getResult(0), active))
        return false;
    } else {
      // Empty sparse rows can substitute 1 for a zero denominator.
      auto cmp = safe.getCondition().getDefiningOp<arith::CmpFOp>();
      if (safe.getFalseValue() != s.mass ||
          !matchPattern(safe.getTrueValue(), m_OneFloat()) || !cmp ||
          cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
          cmp.getLhs() != s.mass ||
          !matchPattern(cmp.getRhs(), m_PosZeroFloat()))
        return false;
      for (Operation *op : s.mass.getUsers())
        if (op != safe && op != cmp && !primalStore(op, s.mass))
          return false;
    }
  }
  for (Operation *op : mass.getUsers()) {
    if (op == normalize || primalStore(op, mass))
      continue;
    if (lse || !op->hasOneUse() ||
        !(base2 ? isa<math::Log2Op>(op) : isa<math::LogOp>(op)))
      return false;
    lse = dyn_cast<arith::AddFOp>(*op->user_begin());
    if (!lse || lse.getRoundingmode() ||
        (active && !storedOnRows(lse, active)) ||
        (lse.getLhs() != s.peak && lse.getRhs() != s.peak))
      return false;
  }
  return lse ? s.peak.hasOneUse() : s.peak.use_empty();
}

// A loop shorter than one tile has no peak recurrence between tiles.
// On FP32 dots shrinking the tape can make a much larger tile fit a
// shared-memory limit, increasing masked work and spills. Leave these
// short loops to the original schedule.
static bool partialTile(scf::YieldOp yield) {
  auto loop = dyn_cast<scf::ForOp>(yield->getParentOp());
  if (!loop || loop.getUnsignedCmp() ||
      getConstantIntValue(loop.getLowerBound()) != 0)
    return false;
  auto step = getConstantIntValue(loop.getStep());
  if (!step || *step <= 0)
    return false;
  auto small = [&](Value bound) {
    auto n = getConstantIntValue(bound);
    return n && *n < *step;
  };
  Value upper = loop.getUpperBound();
  if (auto cap = upper.getDefiningOp<arith::MinSIOp>())
    return small(cap.getLhs()) || small(cap.getRhs());
  return small(upper);
}

// With p = exp(scores - m) and a = exp(old_m - m), the tile update is
//   L = a * old_L + sum(p),   A = a * old_A + p @ V.
// Every shift rescales A and L equally, so its derivative cancels in A/L
// and in m + log(L). The same proof holds for base two. Rounding the
// probability in or before the dot makes this a fast-math rewrite.
struct DetachAttentionShift : OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::DotOp dot,
                                PatternRewriter &b) const override {
    auto type = dot.getType();
    auto accum = dot.getC().getDefiningOp<arith::MulFOp>();
    if (type.getRank() != 2 || type.getEncoding() || !type.hasStaticShape() ||
        !type.getElementType().isF32() || !dot->hasOneUse() || !accum ||
        !accum->hasOneUse() || accum.getRoundingmode())
      return failure();
    Value weights = dot.getA();
    auto elem = dot.getA().getType().getElementType();
    if (elem.isF16() || elem.isBF16()) {
      auto narrow = weights.getDefiningOp<arith::TruncFOp>();
      if (!narrow || !narrow->hasOneUse() || narrow.getRoundingmode())
        return failure();
      weights = narrow.getIn();
    } else if (!elem.isF32() ||
               (dot.getInputPrecision() != tt::InputPrecision::IEEE &&
                dot.getInputPrecision() != tt::InputPrecision::TF32x3)) {
      return failure();
    }
    auto yield = dyn_cast<scf::YieldOp>(*dot->user_begin());
    Operation *exp = weights.getDefiningOp();
    if (!yield || (elem.isF32() && partialTile(yield)) ||
        !isa_and_nonnull<math::ExpOp, math::Exp2Op>(exp) ||
        !llvm::hasNItems(weights.getUses(), 2) ||
        !getElementTypeOrSelf(weights.getType()).isF32())
      return failure();
    auto center = exp->getOperand(0).getDefiningOp<arith::SubFOp>();
    if (!center || !center->hasOneUse() || center.getRoundingmode())
      return failure();
    Value shift = rows(center.getRhs());
    if (!shift)
      return failure();

    // A fully masked tile must leave m = -inf in the loop state but use
    // zero for centering and rescaling to avoid subtracting two infinities.
    Value peak = shift;
    if (auto safe = shift.getDefiningOp<arith::SelectOp>()) {
      peak = safe.getFalseValue();
      auto cmp = safe.getCondition().getDefiningOp<arith::CmpFOp>();
      if (!cmp || !cmp->hasOneUse() || !llvm::hasNItems(shift.getUses(), 2) ||
          cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
          cmp.getLhs() != peak ||
          !matchPattern(cmp.getRhs(), m_NegInfFloat()) ||
          !matchPattern(safe.getTrueValue(), m_PosZeroFloat()))
        return failure();
    }
    auto merge = peak.getDefiningOp<arith::MaxNumFOp>();
    // The new peak feeds the two shift paths (or their guard) and the
    // yield. The old peak feeds only the merge and the rescale.
    if (!merge || !llvm::hasNItems(peak.getUses(), 3))
      return failure();
    unsigned m = isa<BlockArgument>(merge.getLhs()) ? 0 : 1;
    Value prev = merge.getOperand(m);
    if (!reduces<arith::MaxNumFOp>(
            merge.getOperand(1 - m).getDefiningOp<tt::ReduceOp>(),
            center.getLhs(), 1))
      return failure();

    tt::ReduceOp sum;
    for (Operation *op : weights.getUsers())
      if (auto reduce = dyn_cast<tt::ReduceOp>(op))
        sum = reduce;
    if (!reduces<arith::AddFOp>(sum, weights, 1) || !sum->hasOneUse() ||
        cast<arith::AddFOp>(sum.getRegion().front().front()).getRoundingmode())
      return failure();
    auto add = dyn_cast<arith::AddFOp>(*sum->user_begin());
    if (!add || add.getRoundingmode())
      return failure();
    auto carry = add.getOperand(add.getLhs() == sum->getResult(0) ? 1 : 0)
                     .getDefiningOp<arith::MulFOp>();
    if (!carry || !carry->hasOneUse() || carry.getRoundingmode())
      return failure();
    unsigned l = isa<BlockArgument>(carry.getLhs()) ? 0 : 1;
    Value alpha = carry.getOperand(1 - l);
    auto *rescale = alpha.getDefiningOp();
    if (!rescale || rescale->getName() != exp->getName() ||
        !llvm::hasNItems(alpha.getUses(), 2))
      return failure();
    auto diff = rescale->getOperand(0).getDefiningOp<arith::SubFOp>();
    if (!diff || !diff->hasOneUse() || diff.getRoundingmode() ||
        diff.getLhs() != prev || diff.getRhs() != shift ||
        !llvm::hasNItems(prev.getUses(), 2))
      return failure();
    unsigned a = isa<BlockArgument>(accum.getLhs()) ? 0 : 1;
    if (rows(accum.getOperand(1 - a)) != alpha)
      return failure();

    auto final =
        matchLoops(yield, {prev, carry.getOperand(l), accum.getOperand(a)},
                   {peak, add, dot}, peak != shift);
    if (!final || !matchOutputs(*final, isa<math::Exp2Op>(exp)))
      return failure();

    // Detach at the source. Stopping only the two shifted arguments can
    // leave a dead maximum tangent carried around scf.while.
    b.setInsertionPointAfter(merge);
    auto detached = enzyme::IgnoreDerivativesOp::create(b, merge.getLoc(),
                                                        peak.getType(), peak);
    b.replaceAllUsesExcept(peak, detached.getResult(), detached);
    return success();
  }
};
} // namespace

void mlir::enzyme::addDetachAttentionShift(RewritePatternSet &patterns) {
  patterns.add<DetachAttentionShift>(patterns.getContext());
}
#endif
