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
