//===- LegalizeStableHLOToSCF.cpp - StableHLO control flow to SCF ---------===//
//
// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Derived from IREE's LegalizeControlFlow.cpp and modified by the Enzyme-JAX
// authors. Original source:
// https://github.com/iree-org/iree/blob/9716751b9be18bf5fe1795566957a2b02397234d/compiler/plugins/input/StableHLO/Conversion/LegalizeControlFlow.cpp
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that lowers StableHLO control flow ops to the
// SCF dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <optional>

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LEGALIZESTABLEHLOTOSCFPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

// Move the single block of the StableHLO region `hlo` into the SCF region
// `scf`, replacing any block `scf` already holds, and turn its
// `stablehlo.return` into an `scf.yield`.
static void inlineStableHLORegionIntoSCFRegion(PatternRewriter &rewriter,
                                               Region &hlo, Region &scf) {
  if (!scf.empty())
    rewriter.eraseBlock(&scf.back());
  rewriter.inlineRegionBefore(hlo, scf, scf.end());
  Operation *terminator = scf.back().getTerminator();
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(terminator);
  rewriter.replaceOpWithNewOp<scf::YieldOp>(terminator,
                                            terminator->getOperands());
}

namespace {
// Loop-invariant bounds of a `stablehlo.while` that is a counted loop. All
// values are rank-0 tensors.
struct CountedLoopBounds {
  Value lowerBound;
  Value upperBound;
  Value step;
  // Position of the induction variable among the loop-carried values.
  unsigned inductionVarIndex;
};
} // namespace

// Match a `stablehlo.while` whose condition is exactly
// `stablehlo.compare LT, %iv, %ub` and whose body advances `%iv` with
// `stablehlo.add %iv, %step`, where `%iv` is a signless integer wider than i1
// and `%ub` and `%step` are defined outside the loop.
static std::optional<CountedLoopBounds>
matchCountedLoop(stablehlo::WhileOp op) {
  Block &cond = op.getCond().front();
  Block &body = op.getBody().front();
  if (cond.getOperations().size() != 2)
    return std::nullopt;

  auto getArgNumber = [](Value value, Block &block) -> std::optional<unsigned> {
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg || arg.getOwner() != &block)
      return std::nullopt;
    return arg.getArgNumber();
  };

  // A value used in the loop but defined outside its blocks is loop-invariant.
  auto compare = dyn_cast<stablehlo::CompareOp>(cond.front());
  if (!compare || cond.getTerminator()->getOperand(0) != compare.getResult() ||
      compare.getComparisonDirection() != stablehlo::ComparisonDirection::LT ||
      compare.getRhs().getParentBlock() == &cond)
    return std::nullopt;

  // On i1, `stablehlo.add` is a logical or and `stablehlo.compare` is unsigned,
  // neither of which matches `scf.for`.
  Type elementType = getElementTypeOrSelf(compare.getLhs().getType());
  if (!elementType.isSignlessIntOrIndex() || elementType.isInteger(1))
    return std::nullopt;

  std::optional<unsigned> inductionVarIndex =
      getArgNumber(compare.getLhs(), cond);
  if (!inductionVarIndex)
    return std::nullopt;

  auto add = dyn_cast_if_present<stablehlo::AddOp>(
      body.getTerminator()->getOperand(*inductionVarIndex).getDefiningOp());
  if (!add || getArgNumber(add.getLhs(), body) != inductionVarIndex ||
      add.getRhs().getParentBlock() == &body)
    return std::nullopt;

  return CountedLoopBounds{op->getOperand(*inductionVarIndex), compare.getRhs(),
                           add.getRhs(), *inductionVarIndex};
}

namespace {
// Lower `stablehlo.while` to `scf.for` when it is a counted loop and to
// `scf.while` otherwise.
struct WhileOpLowering final : OpConversionPattern<stablehlo::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(stablehlo::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    if (std::optional<CountedLoopBounds> bounds = matchCountedLoop(op)) {
      Value lowerBound = tensor::ExtractOp::create(
          rewriter, loc, bounds->lowerBound, ValueRange());
      Value upperBound = tensor::ExtractOp::create(
          rewriter, loc, bounds->upperBound, ValueRange());
      Value step =
          tensor::ExtractOp::create(rewriter, loc, bounds->step, ValueRange());
      auto forOp = scf::ForOp::create(rewriter, loc, lowerBound, upperBound,
                                      step, adaptor.getOperands());

      // The loop-carried induction variable equals the `scf.for` one on every
      // iteration; feed the body the latter so its uses depend on the loop's
      // own induction variable.
      Block *forBody = forOp.getBody();
      rewriter.setInsertionPointToStart(forBody);
      SmallVector<Value> bodyArgs(forOp.getRegionIterArgs());
      unsigned index = bounds->inductionVarIndex;
      bodyArgs[index] = tensor::FromElementsOp::create(
          rewriter, loc, bodyArgs[index].getType(), forOp.getInductionVar());

      Block &body = op.getBody().front();
      Operation *terminator = body.getTerminator();
      rewriter.mergeBlocks(&body, forBody, bodyArgs);
      rewriter.setInsertionPoint(terminator);
      rewriter.replaceOpWithNewOp<scf::YieldOp>(terminator,
                                                terminator->getOperands());
      rewriter.replaceOp(op, forOp.getResults());
      return success();
    }

    auto whileOp = scf::WhileOp::create(rewriter, loc, op.getResultTypes(),
                                        adaptor.getOperands());

    rewriter.inlineRegionBefore(op.getCond(), whileOp.getBefore(),
                                whileOp.getBefore().end());
    Operation *condReturn = whileOp.getBefore().front().getTerminator();
    rewriter.setInsertionPoint(condReturn);
    Value pred = tensor::ExtractOp::create(
        rewriter, loc, condReturn->getOperand(0), ValueRange());
    rewriter.replaceOpWithNewOp<scf::ConditionOp>(condReturn, pred,
                                                  whileOp.getBeforeArguments());

    inlineStableHLORegionIntoSCFRegion(rewriter, op.getBody(),
                                       whileOp.getAfter());
    rewriter.replaceOp(op, whileOp.getResults());
    return success();
  }
};

// Lower `stablehlo.if` to `scf.if`.
struct IfOpLowering final : OpConversionPattern<stablehlo::IfOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(stablehlo::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value pred = tensor::ExtractOp::create(rewriter, op.getLoc(),
                                           adaptor.getPred(), ValueRange());
    auto ifOp = scf::IfOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                                  pred, /*withElseRegion=*/true);
    inlineStableHLORegionIntoSCFRegion(rewriter, op.getTrueBranch(),
                                       ifOp.getThenRegion());
    inlineStableHLORegionIntoSCFRegion(rewriter, op.getFalseBranch(),
                                       ifOp.getElseRegion());
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

// Lower `stablehlo.case` to a chain of nested `scf.if`, each testing the index
// against one branch number. The last branch is the innermost `else`, so it
// also runs for out-of-range indices.
struct CaseOpLowering final : OpConversionPattern<stablehlo::CaseOp> {
  using OpConversionPattern::OpConversionPattern;

  // Build the `scf.if` that runs branch `branchIndex` of `op` when `index`
  // equals it, and the branches after it otherwise.
  scf::IfOp lowerBranchesFrom(unsigned branchIndex, stablehlo::CaseOp op,
                              Value index,
                              ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto indexType = cast<ShapedType>(index.getType());
    Value branchIndexValue = stablehlo::ConstantOp::create(
        rewriter, loc, indexType,
        DenseElementsAttr::get(
            indexType,
            {cast<Attribute>(rewriter.getI32IntegerAttr(branchIndex))}));
    Value isBranch =
        stablehlo::CompareOp::create(rewriter, loc, index, branchIndexValue,
                                     stablehlo::ComparisonDirection::EQ);
    Value pred =
        tensor::ExtractOp::create(rewriter, loc, isBranch, ValueRange());
    auto ifOp = scf::IfOp::create(rewriter, loc, op.getResultTypes(), pred,
                                  /*withElseRegion=*/true);

    MutableArrayRef<Region> branches = op.getBranches();
    inlineStableHLORegionIntoSCFRegion(rewriter, branches[branchIndex],
                                       ifOp.getThenRegion());
    if (branchIndex + 2 == branches.size()) {
      inlineStableHLORegionIntoSCFRegion(rewriter, branches.back(),
                                         ifOp.getElseRegion());
      return ifOp;
    }

    // Without results, the else block already holds an `scf.yield`; start
    // from an empty block so the nested `scf.if` goes before the terminator.
    OpBuilder::InsertionGuard guard(rewriter);
    Region &elseRegion = ifOp.getElseRegion();
    rewriter.eraseBlock(&elseRegion.front());
    rewriter.createBlock(&elseRegion);
    scf::IfOp innerIf = lowerBranchesFrom(branchIndex + 1, op, index, rewriter);
    scf::YieldOp::create(rewriter, loc, innerIf.getResults());
    return ifOp;
  }

  LogicalResult
  matchAndRewrite(stablehlo::CaseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // A case with a single branch always takes it.
    if (op.getBranches().size() == 1) {
      Block &block = op.getBranches().front().front();
      Operation *terminator = block.getTerminator();
      SmallVector<Value> results(terminator->getOperands());
      rewriter.eraseOp(terminator);
      rewriter.inlineBlockBefore(&block, op);
      rewriter.replaceOp(op, results);
      return success();
    }

    scf::IfOp ifOp = lowerBranchesFrom(0, op, adaptor.getIndex(), rewriter);
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

struct LegalizeStableHLOToSCFPass final
    : enzyme::impl::LegalizeStableHLOToSCFPassBase<LegalizeStableHLOToSCFPass> {
  using LegalizeStableHLOToSCFPassBase::LegalizeStableHLOToSCFPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<WhileOpLowering, IfOpLowering, CaseOpLowering>(context);

    ConversionTarget target(*context);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target
        .addIllegalOp<stablehlo::WhileOp, stablehlo::IfOp, stablehlo::CaseOp>();

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
