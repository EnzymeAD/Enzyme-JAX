//===- EnzymeTritonOpt.cpp - Optimize TTIR around AD ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#endif

namespace mlir::enzyme {
#define GEN_PASS_DEF_ENZYMETRITONOPTPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {
#if ENZYME_JAX_ENABLE_TRITON
namespace tt = mlir::triton;

// The pullback of a broadcast followed by the pullback of expand_dims
// often sums a row, expands it again and sums the new singleton axis.
// Only the first sum combines any values. Preserve the original row even
// for signed zeros, and leave multi-result and custom reducers alone.
struct FoldExpandedSum : OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();
    auto expand = op.getOperand(0).getDefiningOp<tt::ExpandDimsOp>();
    if (!expand || expand.getAxis() != op.getAxis() ||
        expand.getSrc().getType() != op->getResult(0).getType())
      return failure();
    Block &block = op.getRegion().front();
    if (block.getOperations().size() != 2 ||
        !isa<arith::AddFOp, arith::AddIOp>(block.front()) ||
        block.front().getOperand(0) != block.getArgument(0) ||
        block.front().getOperand(1) != block.getArgument(1) ||
        block.getTerminator()->getOperand(0) != block.front().getResult(0))
      return failure();
    rewriter.replaceOp(op, expand.getSrc());
    return success();
  }
};
#endif

struct EnzymeTritonOptPass final
    : enzyme::impl::EnzymeTritonOptPassBase<EnzymeTritonOptPass> {
  void runOnOperation() override {
#if ENZYME_JAX_ENABLE_TRITON
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldExpandedSum>(&getContext());
    walkAndApplyPatterns(getOperation(), std::move(patterns));
#else
    getOperation().emitError("Triton is disabled in this build");
    signalPassFailure();
#endif
  }
};
} // namespace
