//===- TensorCoreReduce.cpp - Mixed-precision TTIR reductions -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace {
namespace tt = mlir::triton;

static Value promotedFrom(Value value, Type elem) {
  auto ext = value.getDefiningOp<arith::ExtFOp>();
  if (ext && getElementTypeOrSelf(ext.getIn().getType()) == elem)
    return ext.getIn();
  return {};
}

// Follow one iter_arg to its own yield. Its only use must be the update,
// so neither scale nor either dot input can depend on this accumulator.
// Other iter_args (e.g. the running softmax statistics) may be used freely.
struct Reduction {
  arith::AddFOp add;
  arith::MulFOp alpha, beta, gate;
  arith::AddFOp sum;
  tt::DotOp first, second;
  bool betaLeft = false, gateLeft = false;

  bool match(scf::ForOp loop, unsigned index) {
    Value acc = loop.getRegionIterArg(index);
    auto type = dyn_cast<RankedTensorType>(acc.getType());
    if (!type ||
        (!type.getElementType().isF16() && !type.getElementType().isBF16()) ||
        !acc.hasOneUse())
      return false;
    alpha = dyn_cast<arith::MulFOp>(*acc.getUsers().begin());
    if (alpha) {
      if (!alpha->hasOneUse() || alpha.getRoundingmode())
        return false;
      acc = alpha;
    }
    add = dyn_cast<arith::AddFOp>(*acc.getUsers().begin());
    if (!add || !add->hasOneUse() || add.getRoundingmode() ||
        loop.getBody()->getTerminator()->getOperand(index) != add)
      return false;

    Value term = add.getLhs() == acc ? add.getRhs() : add.getLhs();
    beta = term.getDefiningOp<arith::MulFOp>();
    Type elem = type.getElementType();
    if (!beta)
      return matchTerm(term, loop, elem);
    if (!beta->hasOneUse() || beta.getRoundingmode())
      return false;
    betaLeft = matchTerm(beta.getLhs(), loop, elem);
    return betaLeft || matchTerm(beta.getRhs(), loop, elem);
  }

  // Match a dot or a pair of dots, optionally multiplied by an FP32
  // gate before the outer scale. Do not distribute or reassociate sums.
  bool matchTerm(Value value, scf::ForOp loop, Type elem) {
    auto trunc = value.getDefiningOp<arith::TruncFOp>();
    gate =
        trunc ? trunc.getIn().getDefiningOp<arith::MulFOp>() : arith::MulFOp();
    if (!gate)
      return matchSum(value, loop, elem, /*shared=*/false);
    if (trunc.getRoundingmode() || gate.getRoundingmode() ||
        !gate->hasOneUse() || !getElementTypeOrSelf(gate.getType()).isF32())
      return false;
    auto matchInput = [&](Value input) {
      if (Value low = promotedFrom(input, elem))
        return matchSum(low, loop, elem, /*shared=*/true);
      sum = {};
      first = input.getDefiningOp<tt::DotOp>();
      return matchDot(first, loop.getBody(), elem, !trunc->hasOneUse());
    };
    gateLeft = matchInput(gate.getLhs());
    return gateLeft || matchInput(gate.getRhs());
  }

  bool matchSum(Value value, scf::ForOp loop, Type elem, bool shared) {
    sum = value.getDefiningOp<arith::AddFOp>();
    auto matchInput = [&](Value input, tt::DotOp &dot) {
      auto trunc = input.getDefiningOp<arith::TruncFOp>();
      if (!trunc || trunc.getRoundingmode())
        return false;
      dot = trunc.getIn().getDefiningOp<tt::DotOp>();
      return matchDot(dot, loop.getBody(), elem,
                      shared || sum || !trunc->hasOneUse());
    };
    if (!sum)
      return matchInput(value, first);
    return !sum.getRoundingmode() && matchInput(sum.getLhs(), first) &&
           matchInput(sum.getRhs(), second) && first != second;
  }

  static bool matchDot(tt::DotOp dot, Block *block, Type elem, bool shared) {
    if (!dot || dot->getBlock() != block || !dot->hasOneUse() ||
        dot.getInputPrecision() != tt::InputPrecision::IEEE ||
        dot.getMaxNumImpreciseAcc() != 0 ||
        !matchPattern(dot.getC(), m_PosZeroFloat()))
      return false;
    for (Value operand : dot->getOperands()) {
      auto type = cast<RankedTensorType>(operand.getType());
      if (type.getRank() != 2 || !type.getElementType().isF32() ||
          type.getEncoding() || !type.hasStaticShape() ||
          type.getDimSize(0) < 16 || type.getDimSize(1) < 16)
        return false;
    }
    Value lhs = promotedFrom(dot.getA(), elem);
    Value rhs = promotedFrom(dot.getB(), elem);
    if ((!lhs && dot.getA().getDefiningOp<arith::ExtFOp>()) ||
        (!rhs && dot.getB().getDefiningOp<arith::ExtFOp>()))
      return false;
    // A shared truncation (e.g. dV and dBeta) keeps its other uses. Only
    // change a genuinely FP32 input when the reduction owns the result.
    return (lhs && rhs) || ((lhs || rhs) && !shared);
  }

  static void narrowInputs(PatternRewriter &rewriter, tt::DotOp dot,
                           Type elem) {
    rewriter.setInsertionPoint(dot);
    auto narrow = [&](TypedValue<RankedTensorType> input) -> Value {
      if (Value src = promotedFrom(input, elem))
        return src;
      return arith::TruncFOp::create(rewriter, dot.getLoc(),
                                     input.getType().clone(elem), input);
    };
    Value a = narrow(dot.getA()), b = narrow(dot.getB());
    rewriter.modifyOpInPlace(dot, [&] {
      dot.getAMutable().set(a);
      dot.getBMutable().set(b);
    });
  }

  void widen(PatternRewriter &rewriter, Value acc) {
    Type elem = getElementTypeOrSelf(add.getType());
    narrowInputs(rewriter, first, elem);
    if (sum)
      narrowInputs(rewriter, second, elem);

    // Rebuild only the reduction path. In particular, dV, dK and dg can
    // still consume the original truncated values on other paths.
    rewriter.setInsertionPoint(add);
    auto scale = [&](arith::MulFOp mul, bool left, Value wide) -> Value {
      if (!mul)
        return wide;
      Value factor = left ? mul.getRhs() : mul.getLhs();
      if (factor.getType() != wide.getType())
        factor = arith::ExtFOp::create(rewriter, mul.getLoc(), wide.getType(),
                                       factor);
      return arith::MulFOp::create(rewriter, mul.getLoc(), left ? wide : factor,
                                   left ? factor : wide, mul.getFastmath());
    };
    bool left = add.getLhs() == (alpha ? alpha.getResult() : acc);
    Value x = scale(alpha, alpha && alpha.getLhs() == acc, acc);
    Value y = first;
    if (sum)
      y = arith::AddFOp::create(rewriter, sum.getLoc(), y, second,
                                sum.getFastmath());
    y = scale(gate, gateLeft, y);
    y = scale(beta, betaLeft, y);
    rewriter.replaceOpWithNewOp<arith::AddFOp>(add, left ? x : y, left ? y : x,
                                               add.getFastmath());
    if (alpha)
      rewriter.eraseOp(alpha);
    if (beta)
      rewriter.eraseOp(beta);
  }
};

// Lift trunc(dot) + seed to the dot's result type, preserving operand order.
static Value widenDotSum(PatternRewriter &rewriter, arith::AddFOp add,
                         arith::TruncFOp trunc) {
  rewriter.setInsertionPoint(add);
  Value dot = trunc.getIn();
  bool left = add.getLhs() == trunc;
  Value seed = left ? add.getRhs() : add.getLhs();
  Value wide =
      arith::ExtFOp::create(rewriter, add.getLoc(), dot.getType(), seed);
  return arith::AddFOp::create(rewriter, add.getLoc(), left ? dot : wide,
                               left ? wide : dot, add.getFastmath());
}

static bool isGradientPointer(Value ptr, ArrayRef<int64_t> gradients) {
  auto arg = dyn_cast<BlockArgument>(enzyme::triton_detail::pointerRoot(ptr));
  return arg && isa<tt::FuncOp>(arg.getOwner()->getParentOp()) &&
         llvm::is_contained(gradients, arg.getArgNumber());
}

static bool isGradientAdd(tt::AtomicRMWOp op, ArrayRef<int64_t> gradients) {
  return op.getAtomicRmwOp() == tt::RMWOp::FADD &&
         op.getSem() == tt::MemSemantic::RELAXED &&
         op.getScope() == tt::MemSyncScope::GPU && op->use_empty() &&
         isGradientPointer(op.getPtr(), gradients);
}

static bool isGradientAdd(tt::DescriptorReduceOp op,
                          ArrayRef<int64_t> gradients) {
  auto desc = op.getDesc().getDefiningOp<tt::MakeTensorDescOp>();
  return op.getKind() == tt::DescriptorReduceKind::ADD && desc &&
         isGradientPointer(desc.getBase(), gradients);
}

// Run before removing single-writer atomics. Pointer and descriptor
// updates can both add a narrow contribution or one or two rounded
// contributions promoted back to FP32 for the final accumulation.
struct GradientDot {
  ArrayRef<int64_t> gradients;

  static Value carriedInput(tt::DotOp dot) {
    for (Value v : {dot.getA(), dot.getB()}) {
      auto arg = dyn_cast<BlockArgument>(v);
      if (arg && isa<scf::ForOp>(arg.getOwner()->getParentOp()))
        return v;
    }
    return {};
  }

  // In a recurrent pullback the scaled contribution can first be added
  // to the incoming seed. The sum can also feed the next pair of dots.
  bool feedsGradient(arith::MulFOp mul, Type elem) const {
    if (!mul->hasOneUse())
      return false;
    Value value = mul;
    if (auto add = dyn_cast<arith::AddFOp>(*mul->getUsers().begin())) {
      Value seed = add.getLhs() == value ? add.getRhs() : add.getLhs();
      if (add.getRoundingmode() || !promotedFrom(seed, elem))
        return false;
      value = add;
    }
    for (Operation *user : value.getUsers()) {
      auto low = dyn_cast<arith::TruncFOp>(user);
      if (!low || !low->hasOneUse() || low.getRoundingmode() ||
          getElementTypeOrSelf(low.getType()) != elem)
        continue;
      auto atomic = dyn_cast<tt::AtomicRMWOp>(*low->getUsers().begin());
      if (atomic && isGradientAdd(atomic, gradients))
        return true;
    }
    return false;
  }

  // Match the other product of the same pullback. The common adjoint
  // appears on opposite sides of the two dots.
  static arith::TruncFOp partnerResult(Operation *user, tt::DotOp first,
                                       Value shared, Type elem) {
    auto dot = dyn_cast<tt::DotOp>(user);
    if (!dot || (dot.getA() == shared) == (first.getA() == shared) ||
        !Reduction::matchDot(dot, first->getBlock(), elem, /*shared=*/false))
      return {};
    auto trunc = dyn_cast<arith::TruncFOp>(*dot->getUsers().begin());
    if (!trunc || !trunc->hasOneUse() || trunc.getRoundingmode() ||
        getElementTypeOrSelf(trunc.getType()) != elem)
      return {};
    return trunc;
  }

  // A scan can use the same FP32 state in two gradient products:
  //   dK += state @ V.T
  //   dV += scale * (K.T @ state)
  // Match both before changing either. Other uses of the state stay FP32.
  bool narrowScaledPartner(PatternRewriter &rewriter, tt::DotOp first,
                           Value state, Type elem) const {
    for (Operation *user : state.getUsers()) {
      auto trunc = partnerResult(user, first, state, elem);
      if (!trunc)
        continue;
      auto dot = trunc.getIn().getDefiningOp<tt::DotOp>();
      auto ext = dyn_cast<arith::ExtFOp>(*trunc->getUsers().begin());
      if (!ext || ext.getType() != dot.getType())
        continue;

      // The gate pullback can also use this product. Only bypass its
      // intermediate rounding when all users are FP32 scales.
      bool feedsUpdate = false;
      for (Operation *use : ext->getUsers()) {
        auto mul = dyn_cast<arith::MulFOp>(use);
        if (!mul || mul.getRoundingmode())
          return false;
        feedsUpdate |= feedsGradient(mul, elem);
      }
      if (!feedsUpdate)
        continue;
      Reduction::narrowInputs(rewriter, dot, elem);
      rewriter.replaceAllUsesWith(ext.getResult(), dot.getResult());
      return true;
    }
    return false;
  }

  // The other pair in a recurrent pullback has an intermediate adjoint:
  //   dW += grad @ H.T
  //   state' = scale * state + (W.T @ grad + seed)
  // Widen the inner sum only when it feeds the same FP32 loop carry.
  static void narrowCarryPartner(PatternRewriter &rewriter, tt::DotOp first,
                                 Type elem) {
    auto loop = dyn_cast<scf::ForOp>(first->getParentOp());
    if (!loop)
      return;
    Value grad = promotedFrom(first.getA(), elem) ? first.getB() : first.getA();
    if (promotedFrom(grad, elem))
      return;

    for (Operation *user : grad.getUsers()) {
      auto trunc = partnerResult(user, first, grad, elem);
      if (!trunc)
        continue;
      auto sum = dyn_cast<arith::AddFOp>(*trunc->getUsers().begin());
      if (!sum || !sum->hasOneUse() || sum.getRoundingmode())
        continue;
      auto ext = dyn_cast<arith::ExtFOp>(*sum->getUsers().begin());
      if (!ext || !ext->hasOneUse() || ext.getType() != trunc.getIn().getType())
        continue;
      auto next = dyn_cast<arith::AddFOp>(*ext->getUsers().begin());
      if (!next || !next->hasOneUse() || next.getRoundingmode())
        continue;
      OpOperand &use = *next->getUses().begin();
      if (use.getOwner() != loop.getBody()->getTerminator())
        continue;
      Value state = loop.getRegionIterArg(use.getOperandNumber());
      Value scaled = next.getLhs() == ext ? next.getRhs() : next.getLhs();
      auto mul = scaled.getDefiningOp<arith::MulFOp>();
      if (!mul || (mul.getLhs() != state && mul.getRhs() != state))
        continue;

      auto dot = trunc.getIn().getDefiningOp<tt::DotOp>();
      Reduction::narrowInputs(rewriter, dot, elem);
      rewriter.replaceAllUsesWith(ext.getResult(),
                                  widenDotSum(rewriter, sum, trunc));
      return;
    }
  }

  static tt::DotOp roundedDot(Value term, Block *block, Type elem) {
    auto trunc = term.getDefiningOp<arith::TruncFOp>();
    if (!trunc || !trunc->hasOneUse() || trunc.getRoundingmode())
      return {};
    auto dot = trunc.getIn().getDefiningOp<tt::DotOp>();
    if (!Reduction::matchDot(dot, block, elem, /*shared=*/false))
      return {};
    return dot;
  }

  // A scale can surround one contribution or the whole gradient:
  //   trunc(scale * ext(trunc(dot))) + trunc(dot)
  //   trunc(scale * ext(trunc(dot) + trunc(dot)))
  // Keep the multiply in place. Only its single-use input loses a round trip.
  template <typename Producer> static arith::ExtFOp scaledInput(Value value) {
    auto trunc = value.getDefiningOp<arith::TruncFOp>();
    if (!trunc || trunc.getRoundingmode() || !trunc->hasOneUse())
      return {};
    auto mul = trunc.getIn().getDefiningOp<arith::MulFOp>();
    if (!mul || mul.getRoundingmode() || !mul->hasOneUse() ||
        !getElementTypeOrSelf(mul.getType()).isF32())
      return {};
    for (Value operand : mul.getOperands()) {
      auto ext = operand.getDefiningOp<arith::ExtFOp>();
      if (ext && ext->hasOneUse() && ext.getIn().getType() == value.getType() &&
          ext.getIn().getDefiningOp<Producer>())
        return ext;
    }
    return {};
  }

  // Paired contributions to a low-precision gradient are a local reduction.
  // Keep the FP32 state for its other uses. Round the sum once at the atomic.
  static LogicalResult narrowPair(PatternRewriter &rewriter, Operation *op,
                                  arith::AddFOp sum, arith::ExtFOp scale,
                                  Type elem) {
    if (!sum->hasOneUse() || sum.getRoundingmode() ||
        !arith::bitEnumContainsAll(sum.getFastmath(),
                                   arith::FastMathFlags::reassoc))
      return failure();
    tt::DotOp dots[2];
    arith::ExtFOp inner[2];
    for (unsigned i = 0; i != 2; ++i) {
      Value value = sum->getOperand(i);
      inner[i] = scaledInput<arith::TruncFOp>(value);
      if (inner[i])
        value = inner[i].getIn();
      dots[i] = roundedDot(value, op->getBlock(), elem);
      if (!dots[i])
        return failure();
    }
    Value inputs[2];
    for (unsigned i = 0; i != 2; ++i) {
      Reduction::narrowInputs(rewriter, dots[i], elem);
      inputs[i] = dots[i];
      if (inner[i]) {
        inputs[i] = sum->getOperand(i).getDefiningOp<arith::TruncFOp>().getIn();
        rewriter.replaceAllUsesWith(inner[i].getResult(), dots[i].getResult());
      }
    }
    rewriter.setInsertionPoint(sum);
    Value wide = arith::AddFOp::create(rewriter, sum.getLoc(), inputs[0],
                                       inputs[1], sum.getFastmath());
    if (scale)
      rewriter.replaceAllUsesWith(scale.getResult(), wide);
    else
      rewriter.replaceAllUsesWith(
          sum.getResult(),
          arith::TruncFOp::create(rewriter, sum.getLoc(), sum.getType(), wide)
              .getResult());
    return success();
  }

  LogicalResult rewrite(Operation *op, PatternRewriter &rewriter) const {
    Value term = op->getOperand(1);
    auto ext = term.getDefiningOp<arith::ExtFOp>();
    if (ext) {
      if (!ext->hasOneUse() || !getElementTypeOrSelf(ext.getType()).isF32())
        return failure();
      term = ext.getIn();
    }
    Type elem = getElementTypeOrSelf(term.getType());
    if ((!elem.isF16() && !elem.isBF16()) || !term.hasOneUse())
      return failure();

    // The adjoint of a transposed weight applies the inverse transpose
    // between the rounded product and the descriptor update.
    auto trans = term.getDefiningOp<tt::TransOp>();
    if (trans) {
      term = trans.getSrc();
      if (!term.hasOneUse())
        return failure();
    }
    auto sum = term.getDefiningOp<arith::AddFOp>();
    if (!ext) {
      auto scale = scaledInput<arith::AddFOp>(term);
      if (scale)
        sum = scale.getIn().getDefiningOp<arith::AddFOp>();
      if (sum)
        return narrowPair(rewriter, op, sum, scale, elem);
    }
    auto first = roundedDot(sum ? sum.getLhs() : term, op->getBlock(), elem);
    if (!first)
      return failure();
    tt::DotOp second;
    if (sum) {
      second = roundedDot(sum.getRhs(), op->getBlock(), elem);
      if (!second || sum.getRoundingmode() || carriedInput(first) ||
          carriedInput(second))
        return failure();
    } else if (Value state = carriedInput(first)) {
      if (!narrowScaledPartner(rewriter, first, state, elem))
        return failure();
    } else if (ext) {
      narrowCarryPartner(rewriter, first, elem);
    }

    Reduction::narrowInputs(rewriter, first, elem);
    // A half-precision destination still needs its final rounding.
    if (!ext)
      return success();
    Value wide = first;
    if (sum) {
      Reduction::narrowInputs(rewriter, second, elem);
      rewriter.setInsertionPoint(op);
      wide = arith::AddFOp::create(rewriter, sum.getLoc(), first, second,
                                   sum.getFastmath());
    }
    if (trans) {
      rewriter.setInsertionPoint(op);
      wide =
          tt::TransOp::create(rewriter, trans.getLoc(), wide, trans.getOrder());
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, wide); });
    return success();
  }
};

template <typename Op> struct NarrowAtomicDot : OpRewritePattern<Op> {
  NarrowAtomicDot(MLIRContext *ctx, ArrayRef<int64_t> gradients)
      : OpRewritePattern<Op>(ctx), match{gradients} {}

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    if (!isGradientAdd(op, match.gradients))
      return failure();
    return match.rewrite(op, rewriter);
  }

private:
  GradientDot match;
};

// Rotary pullbacks split and rejoin a reshaped tile. A bias gradient can
// also reduce the tile to a vector. Do not conflate independent reductions.
static bool forwardsLoopGradient(Operation *op) {
  if (auto reduce = dyn_cast<tt::ReduceOp>(op))
    return isa_and_nonnull<arith::AddFOp>(reduce.getSingleCombiner());
  return isa<tt::ReshapeOp, tt::SplitOp, tt::JoinOp, tt::ExpandDimsOp>(op);
}

// Canonicalization can inline the diagonal tile before the reduction.
// Follow same-block producers of an additive initializer. For an atomic
// reduction a nested loop may also capture the scaled tile directly.
static bool feedsReduction(Value start, ArrayRef<int64_t> gradients,
                           bool followLoop = false) {
  llvm::SmallSetVector<Value, 8> worklist;
  worklist.insert(start);
  for (unsigned i = 0; i < worklist.size(); ++i) {
    for (auto &use : worklist[i].getUses()) {
      Operation *user = use.getOwner();
      if (!gradients.empty()) {
        if (auto atomic = dyn_cast<tt::AtomicRMWOp>(user);
            atomic && atomic.getVal() == use.get() &&
            isGradientAdd(atomic, gradients))
          return true;
        if (followLoop) {
          if (auto desc = dyn_cast<tt::DescriptorReduceOp>(user);
              desc && desc.getSrc() == use.get() &&
              isGradientAdd(desc, gradients))
            return true;
          // A product can feed a gradient on the next iteration. Follow
          // only the corresponding iter_arg, even for multi-state scans.
          if (isa<scf::YieldOp>(user))
            if (auto loop = dyn_cast<scf::ForOp>(user->getParentOp()))
              worklist.insert(loop.getRegionIterArg(use.getOperandNumber()));
        }
      } else if (user->getBlock() != start.getParentBlock()) {
        continue;
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        if (use.getOperandNumber() < loop.getNumControlOperands())
          continue;
        unsigned idx = use.getOperandNumber() - loop.getNumControlOperands();
        Value acc = loop.getRegionIterArg(idx);
        Value next = loop.getBody()->getTerminator()->getOperand(idx);
        if (auto add = next.getDefiningOp<arith::AddFOp>();
            add && (acc == add.getLhs() || acc == add.getRhs()))
          return true;
      }
      if (isa_and_nonnull<arith::ArithDialect>(user->getDialect()) ||
          isa<tt::DotOp, tt::TransOp>(user) ||
          (followLoop && forwardsLoopGradient(user))) {
        worklist.insert(user->result_begin(), user->result_end());
      }
    }
  }
  return false;
}

// A recurrent pullback can use the same FP32 state as a multiplicand
// (dH @ W.T and V.T @ dH) and as the accumulator of another dot. Match
// each rounded product independently. Only change its A and B operands,
// leaving the carry, its update and any other readers in FP32.
struct NarrowGradientDotInputs : OpRewritePattern<tt::DotOp> {
  NarrowGradientDotInputs(MLIRContext *ctx, ArrayRef<int64_t> gradients,
                          bool carried, bool paired, bool negated)
      : OpRewritePattern(ctx), gradients(gradients), carried(carried),
        paired(paired), negated(negated) {}

  // Enzyme emits both -ext(x) and 0 - ext(x). Narrow the result of the
  // original sign operation so that the two forms retain their zero signs.
  static bool negatedPromotion(Value input, Type elem) {
    if (auto neg = input.getDefiningOp<arith::NegFOp>())
      return static_cast<bool>(promotedFrom(neg.getOperand(), elem));
    auto sub = input.getDefiningOp<arith::SubFOp>();
    return sub && !sub.getRoundingmode() &&
           matchPattern(sub.getLhs(), m_AnyZeroFloat()) &&
           promotedFrom(sub.getRhs(), elem);
  }

  // The adjoint may be computed in the loop (e.g. dout * gate) instead
  // of arriving as an iter_arg. matchDot guarantees a matching promotion
  // on at least one side. Leave loads, captures and the independently
  // selectable negated promotions alone.
  static bool loopInput(tt::DotOp dot, Type elem) {
    if (GradientDot::carriedInput(dot))
      return true;
    if (!isa<scf::ForOp>(dot->getParentOp()))
      return false;
    Value input = promotedFrom(dot.getA(), elem) ? dot.getB() : dot.getA();
    Operation *def = input.getDefiningOp();
    return def && def->getBlock() == dot->getBlock() && def->getNumOperands() &&
           isPure(def) && !isa<arith::ExtFOp>(def) &&
           !negatedPromotion(input, elem);
  }

  // A causal mask can separate a rounded score product from the scale
  // feeding a gradient. Recover both original half tiles. Keep the product
  // rounding and the mask in place, including the inactive zero lanes.
  static bool maskedProduct(tt::DotOp dot, arith::TruncFOp trunc, Type elem) {
    auto ext = dyn_cast<arith::ExtFOp>(*trunc->getUsers().begin());
    if (!ext || !ext->hasOneUse() || ext.getType() != dot.getType() ||
        ext.getFastmath() != arith::FastMathFlags::fast)
      return false;
    auto select = dyn_cast<arith::SelectOp>(*ext->getUsers().begin());
    return select && select.getTrueValue() == ext &&
           matchPattern(select.getFalseValue(), m_PosZeroFloat()) &&
           promotedFrom(dot.getA(), elem) && promotedFrom(dot.getB(), elem);
  }

  // A masked product rule can fan out again through a second scale,
  // with one row sum accumulated across tiles. Check every path to a
  // gradient, including the final use of a loop-carried sum. Do not
  // change a value observed by a store, predicate or other computation.
  bool onlyGradientSums(Value start, Type elem) const {
    auto fast = [](auto op) {
      return op && !op.getRoundingmode() && op.getLhs() != op.getRhs() &&
             op.getFastmath() == arith::FastMathFlags::fast;
    };
    llvm::SmallSetVector<Value, 8> worklist;
    worklist.insert(start);
    for (unsigned i = 0; i < worklist.size(); ++i) {
      Value value = worklist[i];
      if (value.use_empty() || worklist.size() > 32)
        return false;
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        // A half input of a pointwise scale has a final storage cast.
        // Widening a gradient buffer temporarily adds an extension until
        // dropGradientRoundTrips runs. Accept either form at the sink.
        Value update = value;
        if (auto trunc = dyn_cast<arith::TruncFOp>(user)) {
          if (trunc.getRoundingmode() || !trunc->hasOneUse() ||
              getElementTypeOrSelf(trunc.getType()) != elem ||
              trunc.getFastmath() != arith::FastMathFlags::fast)
            return false;
          update = trunc;
          if (auto ext = dyn_cast<arith::ExtFOp>(*update.user_begin())) {
            if (!ext->hasOneUse() || ext.getType() != value.getType())
              return false;
            update = ext;
          }
          user = *update.user_begin();
          if (!isa<tt::AtomicRMWOp>(user))
            return false;
        }
        if (auto atomic = dyn_cast<tt::AtomicRMWOp>(user)) {
          if (atomic.getVal() != update || !isGradientAdd(atomic, gradients))
            return false;
          continue;
        }
        if (isa<scf::YieldOp>(user)) {
          auto loop = dyn_cast<scf::ForOp>(user->getParentOp());
          auto add = value.getDefiningOp<arith::AddFOp>();
          if (!loop || !add || !value.hasOneUse())
            return false;
          unsigned idx = use.getOperandNumber();
          Value acc = loop.getRegionIterArg(idx);
          if (!acc.hasOneUse() || (acc != add.getLhs() && acc != add.getRhs()))
            return false;
          worklist.insert(loop.getResult(idx));
          continue;
        }
        if (auto reduce = dyn_cast<tt::ReduceOp>(user)) {
          if (reduce.getNumResults() != 1)
            return false;
          auto add =
              dyn_cast_or_null<arith::AddFOp>(reduce.getSingleCombiner());
          if (!add || add.getRoundingmode() ||
              reduce.getRegion().front().getOperations().size() != 2)
            return false;
        } else if (auto select = dyn_cast<arith::SelectOp>(user)) {
          Value other = select.getTrueValue() == value ? select.getFalseValue()
                                                       : select.getTrueValue();
          if (!matchPattern(other, m_PosZeroFloat()))
            return false;
        } else if (!isa<tt::ExpandDimsOp>(user) &&
                   !fast(dyn_cast<arith::MulFOp>(user)) &&
                   !fast(dyn_cast<arith::AddFOp>(user)) &&
                   !fast(dyn_cast<arith::SubFOp>(user))) {
          return false;
        }
        worklist.insert(user->getResult(0));
      }
    }
    return true;
  }

  // For A @ (B * scale), the two pullbacks can use the same rounded
  // seed. Only follow the fast product rule when both multiplications
  // feed gradients, possibly through a row reduction. In particular an
  // ordinary FP32 operand of an isolated dot is not a seed.
  bool pairedSeed(tt::DotOp dot, arith::TruncFOp trunc, Type elem) const {
    auto ext = dyn_cast<arith::ExtFOp>(*trunc->getUsers().begin());
    if (gradients.empty() || !ext || ext.getType() != dot.getType() ||
        ext.getFastmath() != arith::FastMathFlags::fast)
      return false;
    Value product = ext;
    if (ext->hasOneUse()) {
      auto mask = dyn_cast<arith::SelectOp>(*ext->getUsers().begin());
      if (!mask || mask.getTrueValue() != ext ||
          !matchPattern(mask.getFalseValue(), m_PosZeroFloat()))
        return false;
      product = mask;
    }
    if (!product.hasNUses(2) ||
        !llvm::all_of(product.getUsers(),
                      [](Operation *op) { return isa<arith::MulFOp>(op); }) ||
        !onlyGradientSums(product, elem))
      return false;
    bool left = static_cast<bool>(promotedFrom(dot.getA(), elem));
    if (left == static_cast<bool>(promotedFrom(dot.getB(), elem)))
      return false;
    Value seed = left ? dot.getB() : dot.getA();
    for (Operation *user : seed.getUsers()) {
      auto low = dyn_cast<arith::TruncFOp>(user);
      if (!low || low.getRoundingmode() ||
          getElementTypeOrSelf(low.getType()) != elem)
        continue;
      // The partner is unchanged. It may still have a dead result cast
      // from narrowing its atomic update in the preceding walk.
      for (Operation *use : low->getUsers())
        if (auto partner = dyn_cast<tt::DotOp>(use);
            partner && partner->getBlock() == dot->getBlock() &&
            (left ? partner.getA() : partner.getB()) == low &&
            matchPattern(partner.getC(), m_PosZeroFloat()) &&
            partner.getInputPrecision() == tt::InputPrecision::IEEE &&
            partner.getMaxNumImpreciseAcc() == 0 &&
            feedsReduction(partner, gradients))
          return true;
    }
    return false;
  }

  LogicalResult matchAndRewrite(tt::DotOp dot,
                                PatternRewriter &rewriter) const override {
    if (!dot->hasOneUse())
      return failure();
    auto trunc = dyn_cast<arith::TruncFOp>(*dot->getUsers().begin());
    if (!trunc || !trunc->hasOneUse() || trunc.getRoundingmode())
      return failure();
    Type elem = getElementTypeOrSelf(trunc.getType());
    if ((!elem.isF16() && !elem.isBF16()) ||
        !Reduction::matchDot(dot, dot->getBlock(), elem, /*shared=*/false))
      return failure();
    bool hasNegation = negated && (negatedPromotion(dot.getA(), elem) ||
                                   negatedPromotion(dot.getB(), elem));
    // Leave ext(trunc(dot)) + state to NarrowIntermediateDot. Changing
    // its inputs here would hide the match and round the FP32 update.
    if (hasNegation && isa<scf::ForOp>(dot->getParentOp()))
      if (auto ext = dyn_cast<arith::ExtFOp>(*trunc->getUsers().begin());
          ext && ext->hasOneUse() && ext.getType() == dot.getType() &&
          isa<arith::AddFOp>(*ext->getUsers().begin()))
        return failure();
    if (paired && pairedSeed(dot, trunc, elem)) {
      Reduction::narrowInputs(rewriter, dot, elem);
      // Apply both scales to the FP32 accumulator, as for the other
      // matched intermediate products. Keep all other seed uses intact.
      rewriter.replaceOp(*trunc->getUsers().begin(), dot.getResult());
      return success();
    }
    bool followLoop = hasNegation || (carried && loopInput(dot, elem));
    if ((!followLoop && !maskedProduct(dot, trunc, elem)) ||
        !feedsReduction(trunc, gradients, followLoop))
      return failure();

    Reduction::narrowInputs(rewriter, dot, elem);
    return success();
  }

private:
  ArrayRef<int64_t> gradients;
  bool carried, paired, negated;
};

// In the pullback of a low-precision dot, Enzyme also promotes operands
// of intermediate products. For example dO @ V.T is rounded to V's type
// and extended again for the FP32 addition of dZ. A split reduction has
// the same shape around the initial contribution from the diagonal tile.
struct NarrowIntermediateDot : OpRewritePattern<arith::ExtFOp> {
  NarrowIntermediateDot(MLIRContext *ctx, StringRef function,
                        PatternBenefit benefit,
                        ArrayRef<int64_t> gradients = {})
      : OpRewritePattern(ctx, benefit), function(function),
        gradients(gradients) {}

  LogicalResult matchAndRewrite(arith::ExtFOp ext,
                                PatternRewriter &rewriter) const override {
    auto fn = ext->getParentOfType<tt::FuncOp>();
    Type elem = getElementTypeOrSelf(ext.getIn().getType());
    if (!fn || fn.getName() != function || !ext->hasOneUse() ||
        !isa<scf::ForOp, tt::FuncOp>(ext->getParentOp()) ||
        (!elem.isF16() && !elem.isBF16()))
      return failure();

    Operation *user = *ext->getUsers().begin();
    Value term = ext.getIn();
    auto add = term.getDefiningOp<arith::AddFOp>();
    // For a scaled intermediate such as (dO @ V.T) * scale, require
    // both inputs to be promoted, and a path to a gradient atomic add.
    bool scaled = !gradients.empty();
    if (scaled) {
      auto mul = dyn_cast<arith::MulFOp>(user);
      if (!mul || mul.getRoundingmode())
        return failure();
    } else if (add) {
      if (!isa<scf::ForOp>(user) || !add->hasOneUse() || add.getRoundingmode())
        return failure();
      auto initial = [](Value v) {
        return matchPattern(v, m_PosZeroFloat()) ||
               v.getDefiningOp<tt::LoadOp>();
      };
      if (initial(add.getLhs()))
        term = add.getRhs();
      else if (initial(add.getRhs()))
        term = add.getLhs();
      else
        return failure();
    } else if (!isa<arith::AddFOp, scf::ForOp>(user)) {
      return failure();
    }
    auto trunc = term.getDefiningOp<arith::TruncFOp>();
    if (!trunc || !trunc->hasOneUse() || trunc.getRoundingmode() ||
        trunc.getIn().getType() != ext.getType())
      return failure();
    auto dot = trunc.getIn().getDefiningOp<tt::DotOp>();
    if (!Reduction::matchDot(dot, ext->getBlock(), elem, /*shared=*/scaled) ||
        ((scaled || isa<tt::FuncOp>(ext->getParentOp()) ||
          isa<scf::ForOp>(user)) &&
         !feedsReduction(ext, gradients)))
      return failure();

    Reduction::narrowInputs(rewriter, dot, elem);
    // Keep the result in FP32 for the next arithmetic operation.
    // This bypasses only the single-use casts matched above. A prefilled
    // gradient must still contribute once, even for an empty inner loop.
    if (!add) {
      rewriter.replaceOp(ext, dot.getResult());
      return success();
    }
    rewriter.replaceOp(ext, widenDotSum(rewriter, add, trunc));
    return success();
  }

private:
  std::string function;
  ArrayRef<int64_t> gradients;
};

// A broadcast pullback can finish a loop reduction by summing its lanes.
// Round once after that sum. Keep custom combiners and other users intact.
static void widenFinalSum(PatternRewriter &rewriter, tt::ReduceOp reduce,
                          Value wide) {
  auto add = dyn_cast_or_null<arith::AddFOp>(reduce.getSingleCombiner());
  if (!add || add.getRoundingmode() ||
      reduce.getRegion().front().getOperations().size() != 2)
    return;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(reduce);
  Location loc = reduce.getLoc();
  Type elem = rewriter.getF32Type();
  auto sum =
      tt::ReduceOp::create(rewriter, loc, ValueRange{wide}, reduce.getAxis());
  sum->setAttrs(reduce->getAttrs());
  Block *body =
      rewriter.createBlock(&sum.getRegion(), {}, {elem, elem}, {loc, loc});
  Value total =
      arith::AddFOp::create(rewriter, add.getLoc(), body->getArgument(0),
                            body->getArgument(1), add.getFastmath());
  tt::ReduceReturnOp::create(rewriter, loc, ValueRange{total});
  rewriter.setInsertionPoint(reduce);
  rewriter.replaceOpWithNewOp<arith::TruncFOp>(
      reduce, reduce->getResult(0).getType(), sum->getResult(0));
}

// Change only complete low-precision reduction chains. Widening the carry
// changes rounding, and narrowing an FP32 cotangent can underflow or overflow.
struct TensorCoreReduce : OpRewritePattern<scf::ForOp> {
  TensorCoreReduce(MLIRContext *ctx, StringRef function, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    auto fn = loop->getParentOfType<tt::FuncOp>();
    if (!fn || fn.getName() != function)
      return failure();

    for (unsigned i = 0; i < loop.getNumResults(); ++i) {
      Reduction update;
      if (!update.match(loop, i))
        continue;
      // Rewrite a chain from the end. Widening the next loop introduces
      // an extf on this result, which we can bypass just like a final
      // FP32 rescale. Never fold an arbitrary extf(truncf(x)).
      Value result = loop.getResult(i);
      if (result.hasOneUse()) {
        OpOperand &use = *result.getUses().begin();
        if (auto next = dyn_cast<scf::ForOp>(use.getOwner())) {
          unsigned index =
              use.getOperandNumber() - next.getNumControlOperands();
          if (Reduction().match(next, index))
            continue;
        }
      }

      SmallVector<Value> init(loop.getInitArgs());
      Type wide =
          cast<RankedTensorType>(result.getType()).clone(rewriter.getF32Type());
      init[i] = arith::ExtFOp::create(rewriter, loop.getLoc(), wide, init[i]);
      auto replacement =
          scf::ForOp::create(rewriter, loop.getLoc(), loop.getLowerBound(),
                             loop.getUpperBound(), loop.getStep(), init);
      replacement->setAttrs(loop->getAttrs());
      rewriter.mergeBlocks(loop.getBody(), replacement.getBody(),
                           replacement.getBody()->getArguments());
      update.widen(rewriter, replacement.getRegionIterArg(i));

      rewriter.setInsertionPoint(loop);
      SmallVector<Value> results(replacement.getResults());
      if (result.hasOneUse()) {
        Operation *user = *result.getUsers().begin();
        if (auto reduce = dyn_cast<tt::ReduceOp>(user))
          widenFinalSum(rewriter, reduce, results[i]);
        else if (auto ext = dyn_cast<arith::ExtFOp>(user);
                 ext && ext.getType() == wide)
          rewriter.replaceOp(ext, results[i]);
      }
      results[i] = arith::TruncFOp::create(rewriter, loop.getLoc(),
                                           result.getType(), results[i]);
      rewriter.replaceOp(loop, results);
      return success();
    }
    return failure();
  }

private:
  std::string function;
};
} // namespace

void mlir::enzyme::narrowTritonAtomicDots(tt::FuncOp fn,
                                          ArrayRef<int64_t> gradientArgs,
                                          bool narrowCarriedDotInputs,
                                          bool narrowPairedDotInputs,
                                          bool narrowNegatedDotInputs) {
  // Match the complete reduction before simplifying a scaled intermediate
  // can remove the casts that identify one of the two contributions.
  RewritePatternSet atomics(fn.getContext());
  atomics.add<NarrowAtomicDot<tt::AtomicRMWOp>,
              NarrowAtomicDot<tt::DescriptorReduceOp>>(fn.getContext(),
                                                       gradientArgs);
  walkAndApplyPatterns(fn, std::move(atomics));
  RewritePatternSet intermediates(fn.getContext());
  intermediates.add<NarrowIntermediateDot>(fn.getContext(), fn.getName(),
                                           PatternBenefit(1), gradientArgs);
  intermediates.add<NarrowGradientDotInputs>(
      fn.getContext(), gradientArgs, narrowCarriedDotInputs,
      narrowPairedDotInputs, narrowNegatedDotInputs);
  walkAndApplyPatterns(fn, std::move(intermediates));
}

void mlir::enzyme::addTensorCoreReduce(RewritePatternSet &patterns,
                                       StringRef function,
                                       PatternBenefit benefit) {
  patterns.add<TensorCoreReduce, NarrowIntermediateDot>(patterns.getContext(),
                                                        function, benefit);
}
#endif
