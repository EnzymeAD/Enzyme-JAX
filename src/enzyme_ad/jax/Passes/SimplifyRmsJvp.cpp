//===- SimplifyRmsJvp.cpp - Widened RMS normalization JVPs ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "src/enzyme_ad/jax/Implementations/TritonReductionUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include <cstdint>
#include <optional>

using namespace mlir;
namespace {
namespace tt = mlir::triton;
using namespace mlir::enzyme::triton_detail;

static bool widened(Value value) {
  auto ext = value.getDefiningOp<arith::ExtFOp>();
  return ext && getElementTypeOrSelf(ext.getIn().getType()).isF32();
}

static Value sumInput(Value result) {
  auto op = result.getDefiningOp<tt::ReduceOp>();
  if (!op || !result.hasOneUse() || op.getNumOperands() != 1)
    return {};
  Value input = op.getOperand(0);
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type || !type.hasStaticShape() || type.getRank() != 1 ||
      type.getEncoding() || !type.getElementType().isF64() ||
      !reduces<arith::AddFOp>(op, input, 0) ||
      cast<arith::AddFOp>(op.getRegion().front().front()).getRoundingmode())
    return {};
  return input;
}

struct Products {
  Value square, cross;
};

// Enzyme emits the product rule before CSE. Accept either two identical
// products or one product used twice, in either operand order.
static std::optional<Products> matchProducts(Value primal, Value tangent) {
  Value p = sumInput(primal), d = sumInput(tangent);
  if (!p || !d || p.getType() != d.getType())
    return {};
  auto square = p.getDefiningOp<arith::MulFOp>();
  auto twice = d.getDefiningOp<arith::AddFOp>();
  if (!square || !twice || square.getRoundingmode() ||
      twice.getRoundingmode() || square.getLhs() != square.getRhs() ||
      !widened(square.getLhs()))
    return {};
  Value x = square.getLhs();
  auto product = [&](Value term) -> Value {
    auto mul = term.getDefiningOp<arith::MulFOp>();
    if (!mul || mul.getRoundingmode())
      return {};
    if (mul.getLhs() == x)
      return mul.getRhs();
    return mul.getRhs() == x ? mul.getLhs() : Value();
  };
  Value dx = product(twice.getLhs());
  if (!dx || !widened(dx) || product(twice.getRhs()) != dx)
    return {};
  return Products{p, twice.getLhs()};
}

// A row can also be processed as two same-shaped tiles. Add corresponding
// lanes before reducing so each sum only needs one cross-lane reduction.
static std::optional<Products> rowProducts(OpBuilder &b, Location loc,
                                           Value primal, Value tangent) {
  if (auto row = matchProducts(primal, tangent))
    return row;
  auto p = primal.getDefiningOp<arith::AddFOp>();
  auto d = tangent.getDefiningOp<arith::AddFOp>();
  if (!p || !d || !primal.hasOneUse() || !tangent.hasOneUse() ||
      p.getRoundingmode() || d.getRoundingmode())
    return {};
  auto left = matchProducts(p.getLhs(), d.getLhs());
  auto right = matchProducts(p.getRhs(), d.getRhs());
  if (!left || !right || left->square.getType() != right->square.getType())
    return {};
  return Products{arith::AddFOp::create(b, loc, left->square, right->square),
                  arith::AddFOp::create(b, loc, left->cross, right->cross)};
}

// Reduce the two independent quantities together so they share the
// cross-warp synchronization. Each has its own FP64 accumulator.
static tt::ReduceOp sumProducts(OpBuilder &b, Location loc, Products p) {
  auto op = tt::ReduceOp::create(b, loc, ValueRange{p.square, p.cross}, 0);
  auto *block = new Block();
  op.getRegion().push_back(block);
  for (unsigned i = 0; i < 4; ++i)
    block->addArgument(b.getF64Type(), loc);
  OpBuilder body = OpBuilder::atBlockBegin(block);
  auto add = [&](unsigned i) {
    return arith::AddFOp::create(body, loc, block->getArgument(i),
                                 block->getArgument(i + 2));
  };
  tt::ReduceReturnOp::create(body, loc, ValueRange{add(0), add(1)});
  return op;
}

// Only share a reciprocal of an integer width. An arbitrary FP64 divisor
// could underflow or overflow when inverted separately.
static bool isWidth(Value width) {
  if (isa_and_nonnull<arith::SIToFPOp, arith::UIToFPOp>(width.getDefiningOp()))
    return width.getDefiningOp()->getOperand(0).getType().isInteger(32);
  FloatAttr attr;
  if (!matchPattern(width, m_Constant(&attr)))
    return false;
  double n = attr.getValueAsDouble();
  return n >= 1 && n <= UINT32_MAX && n == static_cast<uint32_t>(n);
}

// If every use of dr is x*dr alongside a computed x*r, replace the
// former by (x*r)*(dr/r). This saves the last scalar multiplication
// and lets x die after normalization. Keep dr intact when it escapes.
static bool reuseNormalized(PatternRewriter &b, arith::MulFOp dr, Value z) {
  if (!dr->hasOneUse())
    return false;
  auto tile = dyn_cast<tt::SplatOp>(*dr->user_begin());
  if (!tile || tile->use_empty())
    return false;
  SmallVector<std::pair<arith::MulFOp, arith::MulFOp>, 2> uses;
  for (Operation *user : tile->getUsers()) {
    auto term = dyn_cast<arith::MulFOp>(user);
    if (!term || term.getLhs() != tile || term.getRoundingmode() ||
        term.getFastmath() != arith::FastMathFlags::fast ||
        !widened(term.getRhs()))
      return false;
    Value x = term.getRhs();
    arith::MulFOp normalized;
    for (Operation *candidate : x.getUsers()) {
      auto mul = dyn_cast<arith::MulFOp>(candidate);
      if (!mul || mul.getLhs() != x || mul.getRoundingmode() ||
          mul->getBlock() != term->getBlock())
        continue;
      auto scale = mul.getRhs().getDefiningOp<tt::SplatOp>();
      if (!scale || scale->getBlock() != term->getBlock() ||
          !scale->isBeforeInBlock(term))
        continue;
      auto root = scale.getSrc().getDefiningOp<math::RsqrtOp>();
      if (root && root.getOperand() == z) {
        normalized = mul;
        break;
      }
    }
    if (!normalized)
      return false;
    uses.emplace_back(term, normalized);
  }
  for (auto [term, normalized] : uses) {
    // Both x and the scale dominate the old tangent term.
    if (term->isBeforeInBlock(normalized))
      b.moveOpBefore(normalized, term);
    b.modifyOpInPlace(term, [&] { term.getRhsMutable().set(normalized); });
  }
  return true;
}

// For z = sum(x*x)/n + eps and r = rsqrt(z), the generated tangent is
//   (sum(dx*x + x*dx)/n) * (-r/(2*z)).
// The factors of two cancel. Use 1/z = r*r and the same reciprocal
// width as the primal. The option permits changes to rounding.
struct SimplifyRmsJvp : OpRewritePattern<arith::MulFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulFOp mul,
                                PatternRewriter &b) const override {
    if (!mul.getType().isF64() || mul.getRoundingmode() ||
        mul.getFastmath() != arith::FastMathFlags::fast)
      return failure();
    auto tangent = mul.getLhs().getDefiningOp<arith::DivFOp>();
    auto slope = mul.getRhs().getDefiningOp<arith::DivFOp>();
    if (!tangent || !slope || tangent.getRoundingmode() ||
        slope.getRoundingmode() || !tangent->hasOneUse() || !slope->hasOneUse())
      return failure();
    auto neg = slope.getLhs().getDefiningOp<arith::NegFOp>();
    auto twice = slope.getRhs().getDefiningOp<arith::MulFOp>();
    FloatAttr factor;
    if (!neg || !twice || !twice->hasOneUse() || twice.getRoundingmode() ||
        !matchPattern(twice.getRhs(), m_Constant(&factor)) ||
        factor.getValueAsDouble() != 2.)
      return failure();
    auto root = neg.getOperand().getDefiningOp<math::RsqrtOp>();
    if (!root || root.getOperand() != twice.getLhs())
      return failure();
    Value z = root.getOperand();
    auto shift = z.getDefiningOp<arith::AddFOp>();
    if (!shift || shift.getRoundingmode())
      return failure();
    auto mean = shift.getLhs().getDefiningOp<arith::DivFOp>();
    if (!mean || mean.getRoundingmode() || !mean->hasOneUse() ||
        mean.getRhs() != tangent.getRhs() || !isWidth(mean.getRhs()) ||
        tangent->getBlock() != mean->getBlock() ||
        !tangent->isBeforeInBlock(mean))
      return failure();
    // Do not change the rounding of a separately observed variance.
    for (Operation *user : z.getUsers())
      if (user != twice && !isa<math::RsqrtOp>(user))
        return failure();

    // Both sets of products dominate the mean, even if the intervening
    // operations originally separated the two reductions.
    Location loc = mul.getLoc();
    b.setInsertionPoint(mean);
    auto products = rowProducts(b, loc, mean.getLhs(), tangent.getLhs());
    if (!products)
      return failure();
    auto sums = sumProducts(b, loc, *products);
    Value one = arith::ConstantOp::create(b, loc, b.getF64FloatAttr(1.0));
    Value inv = arith::DivFOp::create(b, loc, one, mean.getRhs());
    Value d = arith::MulFOp::create(b, loc, sums->getResult(1), inv);
    b.replaceOpWithNewOp<arith::MulFOp>(mean, sums->getResult(0), inv);

    b.setInsertionPoint(mul);
    // Materialize the same rsqrt as the primal for CSE. Scale the tangent
    // first to avoid overflow or underflow from forming r^3 in isolation.
    Value r = math::RsqrtOp::create(b, loc, z);
    d = arith::MulFOp::create(b, loc, d, r);
    d = arith::MulFOp::create(b, loc, d, r);
    if (reuseNormalized(b, mul, z)) {
      b.replaceOpWithNewOp<arith::NegFOp>(mul, d);
    } else {
      Value minusR = arith::NegFOp::create(b, loc, r);
      b.replaceOpWithNewOp<arith::MulFOp>(mul, d, minusR);
    }
    return success();
  }
};
} // namespace

void mlir::enzyme::addSimplifyRmsJvp(RewritePatternSet &patterns) {
  patterns.add<SimplifyRmsJvp>(patterns.getContext());
}
#endif
