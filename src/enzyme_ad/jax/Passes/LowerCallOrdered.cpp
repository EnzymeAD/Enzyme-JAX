//===- LowerCallOrdered.cpp - Thread tokens through call_ordered ----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Passes/JITCallOrdering.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERCALLORDEREDPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;

namespace {
struct LowerCallOrderedPass
    : public enzyme::impl::LowerCallOrderedPassBase<LowerCallOrderedPass> {
  void runOnOperation() override {
    SmallVector<enzymexla::CallOrderedOp> orderedOps;
    getOperation()->walk(
        [&](enzymexla::CallOrderedOp op) { orderedOps.push_back(op); });
    if (failed(lowerCallOrderedOps(orderedOps)))
      signalPassFailure();
  }
};
} // namespace
