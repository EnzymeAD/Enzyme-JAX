//===- PackTritonColumnSums.cpp - Tile moments before AD ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

using namespace mlir;
namespace {
namespace tt = mlir::triton;

// Packing a sequential sum changes its order. Only the fast reverse
// pipeline opts in, and only for FP32 values widened before summing.
// In particular no finite FP32 value, difference or squared difference
// can overflow the wider accumulator over these trip counts.
struct Sweep {
  scf::ForOp loop;
  int64_t rows, width;
  SmallVector<Value, 2> terms;
};

static bool isWideInput(Value value, scf::ForOp loop) {
  auto ext = value.getDefiningOp<arith::ExtFOp>();
  if (!ext || ext->getBlock() != loop.getBody())
    return false;
  auto load = ext.getIn().getDefiningOp<tt::LoadOp>();
  return load && load->getBlock() == loop.getBody() &&
         cast<RankedTensorType>(load.getType()).getElementType().isF32();
}

// Match a mean of the corresponding first pass. A shift-stabilized
// mean with a zero origin can keep a select between mean + 0 and mean.
static bool isMean(Value center, Value total, int64_t rows) {
  if (auto select = center.getDefiningOp<arith::SelectOp>()) {
    auto sum = select.getTrueValue().getDefiningOp<arith::AddFOp>();
    center = select.getFalseValue();
    if (!sum || sum.getLhs() != center ||
        !matchPattern(sum.getRhs(), m_PosZeroFloat()))
      return false;
  }
  auto div = center.getDefiningOp<arith::DivFOp>();
  APFloat count(0.0);
  return div && div.getLhs() == total &&
         matchPattern(div.getRhs(), m_ConstantFloat(&count)) &&
         count.isExactlyValue(double(rows));
}

static std::optional<Sweep> match(scf::ForOp loop, scf::ForOp sums = {}) {
  auto n = getConstantIntValue(loop.getUpperBound());
  if ((sums && sums.getNumResults() != loop.getNumResults()) || !n || *n < 8 ||
      *n > 64 || !loop->getAttrs().empty() ||
      !loop.getInductionVar().getType().isInteger(32) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      !loop.getNumRegionIterArgs() || loop.getNumRegionIterArgs() > 2)
    return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
  if (!type || type.getRank() != 1 || type.getEncoding() ||
      !type.getElementType().isF64() || !type.hasStaticShape() ||
      type.getNumElements() > 512 / int64_t(llvm::PowerOf2Ceil(*n)))
    return std::nullopt;

  Sweep sweep{loop, *n, type.getNumElements(), {}};
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  for (auto [init, iter, out] : llvm::zip_equal(
           loop.getInitArgs(), loop.getRegionIterArgs(), yield.getOperands())) {
    auto add = out.getDefiningOp<arith::AddFOp>();
    if (init.getType() != type || !matchPattern(init, m_PosZeroFloat()) ||
        !iter.hasOneUse() || !add || add.getRoundingmode() ||
        add.getLhs() != iter || !out.hasOneUse())
      return std::nullopt;
    auto val = add.getRhs();
    sweep.terms.push_back(val);
    if (auto mask = val.getDefiningOp<arith::SelectOp>()) {
      if (!matchPattern(mask.getFalseValue(), m_PosZeroFloat()))
        return std::nullopt;
      val = mask.getTrueValue();
    }
    if (sums) {
      auto mul = val.getDefiningOp<arith::MulFOp>();
      if (!mul || mul.getLhs() != mul.getRhs())
        return std::nullopt;
      auto sub = mul.getLhs().getDefiningOp<arith::SubFOp>();
      if (!sub || !loop.isDefinedOutsideOfLoop(sub.getRhs()) ||
          !isMean(sub.getRhs(), sums.getResult(sweep.terms.size() - 1),
                  sweep.rows))
        return std::nullopt;
      val = sub.getLhs();
    }
    if (!isWideInput(val, loop))
      return std::nullopt;
  }
  // Only elementwise address and value expressions. Do not replicate
  // stores, volatile accesses, loop-carried indices or nested regions.
  unsigned loads = 0;
  auto validType = [&](Type t) {
    if (auto tile = dyn_cast<RankedTensorType>(t))
      return !tile.getEncoding() && tile.getShape() == type.getShape();
    return t.isIntOrFloat();
  };
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile() || (load.getMask() && !load.getOther()))
        return std::nullopt;
      ++loads;
    } else if (!isa<arith::AddIOp, arith::MulIOp, arith::ExtSIOp, arith::ExtFOp,
                    arith::SelectOp, arith::AddFOp, arith::SubFOp,
                    arith::MulFOp, tt::SplatOp, tt::AddPtrOp>(op))
      return std::nullopt;
    if (op.getNumResults() != 1 || !validType(op.getResult(0).getType()) ||
        !llvm::all_of(op.getOperandTypes(), validType))
      return std::nullopt;
  }
  if (loads != sweep.terms.size())
    return std::nullopt;
  return sweep;
}

static void pack(Sweep &s) {
  auto loop = s.loop;
  IRRewriter b(loop);
  Location loc = loop.getLoc();
  int64_t padded = llvm::PowerOf2Ceil(s.rows);
  auto tile = [&](Type elem) {
    return RankedTensorType::get({padded, s.width}, elem);
  };
  auto indices = RankedTensorType::get({padded}, b.getI32Type());
  Value id = tt::MakeRangeOp::create(b, loc, indices, 0, padded);
  Value valid;
  if (padded != s.rows) {
    auto constant = [&](int64_t n) -> Value {
      auto attr = SplatElementsAttr::get(indices, b.getI32IntegerAttr(n));
      return arith::ConstantOp::create(b, loc, attr);
    };
    valid = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, id,
                                  constant(s.rows));
    // Duplicate row zero for padding, including its original load mask.
    // Never evaluate a pointer or value on an extra induction variable.
    id = arith::SelectOp::create(b, loc, valid, id, constant(0));
    valid = tt::ExpandDimsOp::create(b, loc, valid, 1);
    valid = tt::BroadcastOp::create(b, loc, tile(b.getI1Type()), valid);
  }
  id = tt::ExpandDimsOp::create(b, loc, id, 1);
  id = tt::BroadcastOp::create(b, loc, tile(b.getI32Type()), id);
  IRMapping map;
  map.map(loop.getInductionVar(), id);
  auto widen = [&](Value v) {
    if (auto known = map.lookupOrNull(v))
      return known;
    Value result;
    if (auto t = dyn_cast<RankedTensorType>(v.getType())) {
      Value row = tt::ExpandDimsOp::create(b, loc, v, 0);
      result = tt::BroadcastOp::create(b, loc, tile(t.getElementType()), row);
    } else
      result = tt::SplatOp::create(b, loc, tile(v.getType()), v);
    map.map(v, result);
    return result;
  };
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto add = dyn_cast<arith::AddFOp>(op))
      if (llvm::is_contained(loop.getRegionIterArgs(), add.getLhs()))
        continue;
    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      map.map(splat.getResult(), widen(splat.getSrc()));
      continue;
    }
    for (auto operand : op.getOperands())
      widen(operand);
    auto clone = b.clone(op, map);
    auto result = clone->getResult(0);
    result.setType(tile(getElementTypeOrSelf(result.getType())));
  }
  SmallVector<Value> sums;
  for (Value term : s.terms) {
    Value values = widen(term);
    if (valid) {
      Value zero =
          arith::ConstantOp::create(b, loc, b.getZeroAttr(values.getType()));
      values = arith::SelectOp::create(b, loc, valid, values, zero);
    }
    auto sum = tt::ReduceOp::create(b, loc, ValueRange{values}, 0);
    sums.push_back(sum->getResult(0));
    OpBuilder::InsertionGuard guard(b);
    Type f = b.getF64Type();
    auto body = b.createBlock(&sum.getRegion(), {}, {f, f}, {loc, loc});
    Value total = arith::AddFOp::create(b, loc, body->getArgument(0),
                                        body->getArgument(1));
    tt::ReduceReturnOp::create(b, loc, ValueRange{total});
  }
  b.replaceOp(loop, sums);
}
} // namespace

void mlir::enzyme::packTritonColumnSums(tt::FuncOp fn) {
  if (!fn.getBody().hasOneBlock())
    return;
  auto loops = llvm::to_vector(fn.getBody().front().getOps<scf::ForOp>());
  if (loops.size() != 2)
    return;
  auto sums = match(loops[0]);
  auto squares = match(loops[1], loops[0]);
  if (!sums || !squares || sums->rows != squares->rows ||
      sums->width != squares->width)
    return;
  pack(*sums);
  pack(*squares);
}
#endif
