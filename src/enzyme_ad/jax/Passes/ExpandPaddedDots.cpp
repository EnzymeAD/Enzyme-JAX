//===- ExpandPaddedDots.cpp - Short TTIR contractions ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;
namespace {
namespace tt = mlir::triton;

// Recover the part of a tile that is invariant along one axis.
static Value unbroadcast(Value tile, unsigned axis) {
  auto op = tile.getDefiningOp<tt::BroadcastOp>();
  if (!op)
    return {};
  auto src = op.getSrc().getType();
  auto dst = op.getType();
  if (src.getDimSize(axis) != 1 ||
      src.getDimSize(1 - axis) != dst.getDimSize(1 - axis))
    return {};
  return op.getSrc();
}

struct PaddedLoad {
  tt::LoadOp load;
  Value base, mask;
  unsigned width = 0;

  // Match load(base + k, outer_mask & (k < width), 0), with unit
  // contraction stride. A row or column mask can be absent.
  bool match(Value operand, unsigned k) {
    load = operand.getDefiningOp<tt::LoadOp>();
    if (!load || !load->hasOneUse() || load.getIsVolatile() ||
        !load.getMask() || !load.getOther() ||
        !matchPattern(load.getOther(), m_PosZeroFloat()))
      return false;
    auto ptr = load.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!ptr)
      return false;
    base = unbroadcast(ptr.getPtr(), k);
    Value index = unbroadcast(ptr.getOffset(), 1 - k);
    if (!base || !index)
      return false;
    auto expanded = index.getDefiningOp<tt::ExpandDimsOp>();
    if (!expanded || expanded.getAxis() != 1 - k)
      return false;
    auto range = expanded.getSrc().getDefiningOp<tt::MakeRangeOp>();
    if (!range || range.getStart() != 0)
      return false;

    Value active = load.getMask();
    if (auto both = active.getDefiningOp<arith::AndIOp>()) {
      mask = unbroadcast(both.getLhs(), k);
      active = both.getRhs();
      if (!mask) {
        mask = unbroadcast(both.getRhs(), k);
        active = both.getLhs();
      }
      if (!mask)
        return false;
    }
    // Accept both (k < width)[None, :] and k[None, :] < width.
    Value test = unbroadcast(active, 1 - k);
    if (!test)
      return false;
    if (auto expand = test.getDefiningOp<tt::ExpandDimsOp>()) {
      if (expand.getAxis() != 1 - k)
        return false;
      test = expand.getSrc();
      index = range;
    }
    auto cmp = test.getDefiningOp<arith::CmpIOp>();
    APInt bound;
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != index ||
        !matchPattern(cmp.getRhs(), m_ConstantInt(&bound)))
      return false;
    // Bound expansion and require at least three quarters of the K
    // dimension to be padding.
    width = bound.getZExtValue();
    return width && width <= 4 && 4 * width <= range.getEnd();
  }

  Value read(PatternRewriter &b, unsigned i) {
    // Keep the original memory ordering, including for a loop-invariant
    // operand or a store between the two loads.
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(load);
    Location loc = load.getLoc();
    auto type = cast<RankedTensorType>(base.getType());
    Value ptr = base;
    if (i) {
      Value offset = arith::ConstantOp::create(
          b, loc,
          DenseElementsAttr::get(type.clone(b.getI32Type()),
                                 b.getI32IntegerAttr(i)));
      ptr = tt::AddPtrOp::create(b, loc, type, base, offset);
    }
    Value zero;
    if (mask)
      zero = arith::ConstantOp::create(
          b, loc, b.getZeroAttr(type.clone(b.getF32Type())));
    return tt::LoadOp::create(b, loc, ptr, mask, zero,
                              load.getCachePolicyAttr(), false);
  }
};

// Expanding before forward AD lets the primal and tangent share the narrow
// loads. Otherwise the product rule creates three full padded dots.
struct ExpandPaddedDot : OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::DotOp dot,
                                PatternRewriter &b) const override {
    if (dot.getInputPrecision() != tt::InputPrecision::IEEE ||
        dot.getMaxNumImpreciseAcc() != 0)
      return failure();
    for (Value operand : dot->getOperands()) {
      auto type = dyn_cast<RankedTensorType>(operand.getType());
      if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
          type.getEncoding() || !type.getElementType().isF32())
        return failure();
    }
    PaddedLoad lhs, rhs;
    if (!lhs.match(dot.getA(), 1) || !rhs.match(dot.getB(), 0) ||
        lhs.width != rhs.width)
      return failure();

    Location loc = dot.getLoc();
    Value acc = dot.getC();
    for (unsigned i = 0; i < lhs.width; ++i) {
      Value x = tt::BroadcastOp::create(b, loc, dot.getType(), lhs.read(b, i));
      Value y = tt::BroadcastOp::create(b, loc, dot.getType(), rhs.read(b, i));
      Value product = arith::MulFOp::create(b, loc, x, y);
      acc = arith::AddFOp::create(b, loc, acc, product);
    }
    b.replaceOp(dot, acc);
    b.eraseOp(lhs.load);
    b.eraseOp(rhs.load);
    return success();
  }
};
} // namespace

void mlir::enzyme::addExpandPaddedDots(RewritePatternSet &patterns) {
  patterns.add<ExpandPaddedDot>(patterns.getContext());
}
#endif
