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
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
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

using Options = enzyme::EnzymeTritonOptPassOptions;

// Register the selected patterns together so a rewrite can expose matches
// for any other pattern, irrespective of their registration order.
static LogicalResult populateTritonPatterns(RewritePatternSet &patterns,
                                            tt::FuncOp fn,
                                            const Options &options) {
  MLIRContext *ctx = patterns.getContext();
  if (options.foldExpandedSum)
    patterns.add<FoldExpandedSum>(ctx);

  return success();
}
#endif

static LogicalResult
optimize(ModuleOp module, const enzyme::EnzymeTritonOptPassOptions &options) {
#if ENZYME_JAX_ENABLE_TRITON
  if (options.max_iterations == 0 || options.max_iterations < -1)
    return module.emitError("max_iterations must be positive or -1");

  GreedyRewriteConfig config;
  config.setMaxIterations(options.max_iterations);
  config.setUseTopDownTraversal(options.top_down);
  config.enableFolding();
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);

  // Keep folding and dead-code elimination inside TTIR. In particular, a
  // surrounding module may contain StableHLO and unrelated functions.
  auto run = [&](tt::FuncOp fn) -> LogicalResult {
    RewritePatternSet patterns(module.getContext());
    if (failed(populateTritonPatterns(patterns, fn, options)))
      return failure();
    if (failed(applyPatternsGreedily(fn, std::move(patterns), config)))
      return fn.emitError("enzyme-triton-opt did not converge");
    return success();
  };

  if (!options.function.empty()) {
    auto fn = module.lookupSymbol<tt::FuncOp>(options.function);
    if (!fn || fn.isExternal())
      return module.emitError("expected a defined tt.func named '")
             << options.function << "'";
    return run(fn);
  }

  WalkResult result = module.walk([&](tt::FuncOp fn) {
    if (!fn.isExternal() && failed(run(fn)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
#else
  return module.emitError("Triton is disabled in this build");
#endif
}

struct EnzymeTritonOptPass final
    : enzyme::impl::EnzymeTritonOptPassBase<EnzymeTritonOptPass> {
  using Base::Base;

  void runOnOperation() override {
    enzyme::EnzymeTritonOptPassOptions options;
    options.max_iterations = max_iterations;
    options.top_down = top_down;
    options.foldExpandedSum = foldExpandedSum;
    options.function = function;

    if (failed(optimize(getOperation(), options)))
      signalPassFailure();
  }
};
} // namespace
