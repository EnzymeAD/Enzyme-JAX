//===- TritonReductionUtils.h - TTIR reduction builders ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_IMPLEMENTATIONS_TRITONREDUCTIONUTILS_H
#define ENZYME_JAX_IMPLEMENTATIONS_TRITONREDUCTIONUTILS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::enzyme::triton_detail {

template <class Combiner>
inline bool reduces(triton::ReduceOp reduce, Value input, unsigned axis) {
  if (!reduce || reduce.getNumOperands() != 1 ||
      reduce.getOperand(0) != input || reduce.getAxis() != axis ||
      reduce.getNumResults() != 1)
    return false;
  Block &block = reduce.getRegion().front();
  auto combine = dyn_cast<Combiner>(block.front());
  return block.getOperations().size() == 2 && combine &&
         combine.getLhs() == block.getArgument(0) &&
         combine.getRhs() == block.getArgument(1) &&
         block.getTerminator()->getOperand(0) == combine.getResult();
}

// A reduced scalar uses splat. A tensor reduction restores the reduced
// dimension with expand_dims and broadcasts it back onto that same axis.
inline Value unbroadcast(Value value, unsigned &axis, bool exclusive) {
  if (exclusive && !value.hasOneUse())
    return {};
  if (auto splat = value.getDefiningOp<triton::SplatOp>()) {
    axis = 0;
    return splat.getSrc();
  }
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast)
    return {};
  auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
  if (!expand || (exclusive && !expand->hasOneUse()))
    return {};
  axis = expand.getAxis();
  return expand.getSrc();
}

inline Value sum(OpBuilder &b, Location loc, Value value, unsigned axis) {
  auto reduce = triton::ReduceOp::create(b, loc, ValueRange{value}, axis);
  auto *block = new Block();
  reduce.getRegion().push_back(block);
  auto elem = cast<RankedTensorType>(value.getType()).getElementType();
  block->addArguments({elem, elem}, {loc, loc});
  OpBuilder body = OpBuilder::atBlockBegin(block);
  Value result = arith::AddFOp::create(body, loc, block->getArgument(0),
                                       block->getArgument(1));
  triton::ReduceReturnOp::create(body, loc, ValueRange{result});
  return reduce->getResult(0);
}

inline Value expandReduction(OpBuilder &b, Location loc, Value value,
                             RankedTensorType target, unsigned axis) {
  if (!isa<RankedTensorType>(value.getType()))
    return triton::SplatOp::create(b, loc, target, value);
  value = triton::ExpandDimsOp::create(b, loc, value, axis);
  return triton::BroadcastOp::create(b, loc, target, value);
}

} // namespace mlir::enzyme::triton_detail

#endif
