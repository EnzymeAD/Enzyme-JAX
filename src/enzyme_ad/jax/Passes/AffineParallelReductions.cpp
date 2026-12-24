//===- AffineParallelReductions.cpp - Raise accumulations to reductions ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that raises the atomic accumulations of an
// affine.parallel loop into reductions of that loop.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "llvm/Support/DebugLog.h"

#define DEBUG_TYPE "affine-parallel-reductions"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_AFFINEPARALLELREDUCTIONSPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;

namespace {

/// Returns true if affine.parallel can reduce with `kind`: its lowering has an
/// identity value and a combining operation for it.
static bool isSupportedReductionKind(arith::AtomicRMWKind kind) {
  switch (kind) {
  case arith::AtomicRMWKind::addf:
  case arith::AtomicRMWKind::addi:
  case arith::AtomicRMWKind::mulf:
  case arith::AtomicRMWKind::muli:
  case arith::AtomicRMWKind::maximumf:
  case arith::AtomicRMWKind::minimumf:
  case arith::AtomicRMWKind::maxnumf:
  case arith::AtomicRMWKind::minnumf:
  case arith::AtomicRMWKind::maxs:
  case arith::AtomicRMWKind::mins:
  case arith::AtomicRMWKind::maxu:
  case arith::AtomicRMWKind::minu:
  case arith::AtomicRMWKind::andi:
  case arith::AtomicRMWKind::ori:
    return true;
  default:
    return false;
  }
}

/// Returns true if `ordering` orders no memory access other than the atomic
/// one, so that the accumulation can move past the other accesses of the loop.
static bool isRelaxedOrdering(enzyme::Ordering ordering) {
  return ordering == enzyme::Ordering::not_atomic ||
         ordering == enzyme::Ordering::unordered ||
         ordering == enzyme::Ordering::monotonic;
}

struct RaiseAtomicsToParallelReductions
    : public OpRewritePattern<affine::AffineParallelOp> {
  using OpRewritePattern<affine::AffineParallelOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(affine::AffineParallelOp parallelOp,
                                PatternRewriter &rewriter) const override {
    SmallVector<enzyme::AffineAtomicRMWOp> candidates;
    parallelOp->walk(
        [&](enzyme::AffineAtomicRMWOp op) { candidates.push_back(op); });

    if (candidates.empty())
      return failure();

    // Raise the accumulations that can be, leaving the others in the loop.
    SmallVector<enzyme::AffineAtomicRMWOp> accumulations;
    for (auto op : candidates) {
      auto memref = op.getMemref();
      if (!isa<BlockArgument>(memref)) {
        LDBG() << "memref is not a block argument: " << *op;
        continue;
      }

      // TODO: Handle accumulations into memrefs of higher rank.
      if (cast<MemRefType>(memref.getType()).getRank() != 0) {
        LDBG() << "memref is not 0-d: " << *op;
        continue;
      }

      // TODO: Accumulate into a value carried by the nested loops, or selected
      // by the conditionals, that enclose an op deeper in the body.
      if (op->getParentOp() != parallelOp) {
        LDBG() << "not in the body of the parallel loop: " << *op;
        continue;
      }

      // The value the memref held before the accumulation is known only once
      // the loop is done.
      if (!op.getResult().use_empty()) {
        LDBG() << "result is used: " << *op;
        continue;
      }

      // The accumulation after the loop must not use an index of the loop.
      if (!op.getIndices().empty()) {
        LDBG() << "has indices: " << *op;
        continue;
      }

      if (!isSupportedReductionKind(op.getKind()) ||
          !isRelaxedOrdering(op.getOrdering())) {
        LDBG() << "unsupported kind or ordering: " << *op;
        continue;
      }

      accumulations.push_back(op);
    }

    // The memref must hold its value before the loop until the loop is done:
    // no op of the loop but the accumulations raised may access it. Dropping
    // the accumulations into such a memref leaves those into the others valid.
    // TODO: The memref could alias another block argument the loop accesses.
    SmallPtrSet<Operation *, 8> raised;
    for (enzyme::AffineAtomicRMWOp op : accumulations)
      raised.insert(op);
    SmallPtrSet<Value, 8> accessedMemrefs;
    for (enzyme::AffineAtomicRMWOp op : accumulations) {
      Value memref = op.getMemref();
      for (Operation *user : memref.getUsers()) {
        if (parallelOp->isProperAncestor(user) && !raised.contains(user)) {
          LDBG() << "memref is accessed in the loop by " << *user;
          accessedMemrefs.insert(memref);
          break;
        }
      }
    }
    llvm::erase_if(accumulations, [&](enzyme::AffineAtomicRMWOp op) {
      return accessedMemrefs.contains(op.getMemref());
    });

    if (accumulations.empty())
      return failure();

    // Add a reduction to the loop for each accumulation, keeping the
    // reductions it has.
    SmallVector<Type> resultTypes(parallelOp.getResultTypes());
    SmallVector<Attribute> reductions(parallelOp.getReductions().getValue());
    for (enzyme::AffineAtomicRMWOp op : accumulations) {
      resultTypes.push_back(op.getValue().getType());
      reductions.push_back(
          arith::AtomicRMWKindAttr::get(getContext(), op.getKind()));
    }

    rewriter.setInsertionPoint(parallelOp);
    auto newParallelOp = affine::AffineParallelOp::create(
        rewriter, parallelOp.getLoc(), resultTypes,
        rewriter.getArrayAttr(reductions), parallelOp.getLowerBoundsMapAttr(),
        parallelOp.getLowerBoundsGroupsAttr(),
        parallelOp.getUpperBoundsMapAttr(),
        parallelOp.getUpperBoundsGroupsAttr(), parallelOp.getStepsAttr(),
        parallelOp.getMapOperands());
    rewriter.inlineRegionBefore(parallelOp.getRegion(),
                                newParallelOp.getRegion(),
                                newParallelOp.getRegion().begin());

    // Each iteration yields the value it accumulated in place of the atomic.
    Operation *yield = newParallelOp.getBody()->getTerminator();
    SmallVector<Value> yielded;
    for (enzyme::AffineAtomicRMWOp op : accumulations)
      yielded.push_back(op.getValue());
    rewriter.modifyOpInPlace(yield, [&] {
      yield->insertOperands(yield->getNumOperands(), yielded);
    });

    // Accumulate the reduced values once after the loop. The atomic stays, as
    // the loop may run in parallel with other accumulations into the memref.
    unsigned numResults = parallelOp.getNumResults();
    rewriter.setInsertionPointAfter(newParallelOp);
    for (auto [op, reduced] :
         llvm::zip_equal(accumulations,
                         newParallelOp.getResults().drop_front(numResults))) {
      enzyme::AffineAtomicRMWOp::create(
          rewriter, op.getLoc(), op.getValue().getType(), op.getKind(),
          op.getOrdering(), reduced, op.getMemref(), op.getIndices(),
          op.getMap(), op.getAlignmentAttr(), op.getFastmath(),
          op.getIgnoreDenormalMode());
      rewriter.eraseOp(op);
    }

    rewriter.replaceOp(parallelOp,
                       newParallelOp.getResults().take_front(numResults));
    return success();
  }
};

struct AffineParallelReductionsPass
    : public enzyme::impl::AffineParallelReductionsPassBase<
          AffineParallelReductionsPass> {
  using AffineParallelReductionsPassBase::AffineParallelReductionsPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RaiseAtomicsToParallelReductions>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
