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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/MathExtras.h"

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

/// Returns true if `op` only accumulates, once per iteration of `parallelOp`,
/// into memory the loop does not compute, so that the loop can reduce the
/// accumulated values.
static bool isLoopAccumulation(enzyme::AffineAtomicRMWOp op,
                               affine::AffineParallelOp parallelOp) {
  if (!isa<BlockArgument>(op.getMemref())) {
    LDBG() << "memref is not a block argument: " << *op;
    return false;
  }

  // TODO: Accumulate into a value carried by the nested loops, or selected
  // by the conditionals, that enclose an op deeper in the body.
  if (op->getParentOp() != parallelOp) {
    LDBG() << "not in the body of the parallel loop: " << *op;
    return false;
  }

  // The value the memref held before the accumulation is known only once
  // the loop is done.
  if (!op.getResult().use_empty()) {
    LDBG() << "result is used: " << *op;
    return false;
  }

  // affine.parallel only reduces integers and floats.
  if (!op.getValue().getType().isIntOrFloat()) {
    LDBG() << "unsupported type: " << *op;
    return false;
  }

  if (!isSupportedReductionKind(op.getKind()) ||
      !isRelaxedOrdering(op.getOrdering())) {
    LDBG() << "unsupported kind or ordering: " << *op;
    return false;
  }
  return true;
}

/// Drops from `accumulations` those into a memref that another op of
/// `parallelOp` accesses. Such a memref must hold its value before the loop
/// until the loop is done. Dropping the accumulations into it leaves those into
/// the others valid.
/// TODO: The memref could alias another block argument the loop accesses.
static void
dropAccessedInLoop(affine::AffineParallelOp parallelOp,
                   SmallVectorImpl<enzyme::AffineAtomicRMWOp> &accumulations) {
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
      // Accumulations into memrefs of higher rank take one loop per address,
      // see SplitPartialReductions.
      if (cast<MemRefType>(op.getMemref().getType()).getRank() != 0) {
        LDBG() << "memref is not 0-d: " << *op;
        continue;
      }

      // The accumulation after the loop must not use an index of the loop.
      if (!op.getIndices().empty()) {
        LDBG() << "has indices: " << *op;
        continue;
      }

      // Keep the accumulations of an inner loop together: with the results of
      // both loops, neither could run on the threads of a GPU block.
      if (auto inner = op.getValue().getDefiningOp<affine::AffineParallelOp>();
          inner && llvm::any_of(inner->getUsers(), [](Operation *user) {
            auto rmw = dyn_cast<enzyme::AffineAtomicRMWOp>(user);
            return rmw && !rmw.getIndices().empty();
          })) {
        LDBG() << "inner loop reduces for indexed accumulations: " << *op;
        continue;
      }

      if (isLoopAccumulation(op, parallelOp))
        accumulations.push_back(op);
    }

    dropAccessedInLoop(parallelOp, accumulations);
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

/// Reduces the accumulations whose address does not depend on some dimensions
/// of a parallel loop in an inner loop over these dimensions:
///
/// affine.parallel (%i, %j) {
///   A(%i, %j)
///   enzyme.affine_atomic_rmw addf %v, %m[%i + 1]
/// }
/// ->
/// affine.parallel (%i) {
///   %r = affine.parallel (%j) reduce ("addf") {
///     A(%i, %j)
///     affine.yield %v
///   }
///   enzyme.affine_atomic_rmw addf %r, %m[%i + 1]
/// }
struct SplitPartialReductions
    : public OpRewritePattern<affine::AffineParallelOp> {
  using OpRewritePattern<affine::AffineParallelOp>::OpRewritePattern;

  /// The size of an inner loop that is worth leaving accumulations out of it.
  /// It fills a warp of a GPU.
  static constexpr uint64_t MIN_INNER_ITERATIONS = 32;

  /// An accumulation, and the dimensions of the loop its address depends on.
  struct Accumulation {
    enzyme::AffineAtomicRMWOp op;
    AffineMap map;
    SmallVector<Value> indices;
    llvm::SmallBitVector dims;
  };

  static std::optional<Accumulation>
  getAccumulation(enzyme::AffineAtomicRMWOp op,
                  affine::AffineParallelOp parallelOp) {
    Accumulation result{op, op.getMap(), SmallVector<Value>(op.getIndices()),
                        llvm::SmallBitVector(parallelOp.getNumDims())};
    affine::fullyComposeAffineMapAndOperands(&result.map, &result.indices);
    affine::canonicalizeMapAndOperands(&result.map, &result.indices);
    for (Value index : result.indices) {
      auto arg = dyn_cast<BlockArgument>(index);
      if (arg && arg.getOwner() == parallelOp.getBody())
        result.dims.set(arg.getArgNumber());
      else if (!parallelOp.isDefinedOutsideOfLoop(index))
        return std::nullopt;
    }
    return result;
  }

  /// If the inner loop over the dimensions that no accumulation depends on
  /// would be small, keeps the accumulations into the fewest addresses, for
  /// which iterations contend the most, that leave a larger one.
  static void
  selectAccumulations(affine::AffineParallelOp parallelOp,
                      SmallVectorImpl<Accumulation> &accumulations) {
    std::optional<SmallVector<int64_t, 8>> ranges =
        parallelOp.getConstantRanges();
    if (!ranges)
      return;
    // Counts the iterations over the dimensions `dims` has set to `value`.
    auto countIterations = [&](const llvm::SmallBitVector &dims, bool value) {
      uint64_t count = 1;
      for (auto [dim, range, step] :
           llvm::enumerate(*ranges, parallelOp.getSteps()))
        if (dims[dim] == value)
          count = llvm::SaturatingMultiply<uint64_t>(
              count, llvm::divideCeil(std::max<int64_t>(range, 0), step));
      return count;
    };

    SmallVector<Accumulation> sorted = llvm::to_vector(accumulations);
    llvm::stable_sort(
        sorted, [&](const Accumulation &a, const Accumulation &b) {
          return countIterations(a.dims, true) < countIterations(b.dims, true);
        });
    llvm::SmallBitVector outerDims(parallelOp.getNumDims());
    SmallPtrSet<Operation *, 8> selected;
    for (Accumulation &accumulation : sorted) {
      llvm::SmallBitVector dims = outerDims;
      dims |= accumulation.dims;
      if (countIterations(dims, false) < MIN_INNER_ITERATIONS)
        continue;
      outerDims = dims;
      selected.insert(accumulation.op);
    }
    if (!selected.empty())
      llvm::erase_if(accumulations, [&](Accumulation &accumulation) {
        return !selected.contains(accumulation.op);
      });
  }

  LogicalResult matchAndRewrite(affine::AffineParallelOp parallelOp,
                                PatternRewriter &rewriter) const override {
    if (parallelOp->getParentOfType<affine::AffineParallelOp>())
      return failure();
    if (!parallelOp->use_empty()) {
      LDBG() << "loop has reductions";
      return failure();
    }
    // The threads a barrier synchronizes are those of one loop, and an inner
    // parallel loop may already be the block of a GPU kernel.
    if (parallelOp.getBody()
            ->walk([](Operation *op) {
              return isa<enzymexla::BarrierOp, affine::AffineParallelOp,
                         scf::ParallelOp>(op)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return failure();

    // An accumulation indexed by all dimensions has nothing to reduce, and one
    // indexed by none does not need an inner loop.
    unsigned numDims = parallelOp.getNumDims();
    llvm::SmallBitVector outerDims(numDims);
    SmallVector<enzyme::AffineAtomicRMWOp> candidates;
    for (auto op : parallelOp.getBody()->getOps<enzyme::AffineAtomicRMWOp>()) {
      if (!isLoopAccumulation(op, parallelOp))
        continue;
      std::optional<Accumulation> accumulation =
          getAccumulation(op, parallelOp);
      if (!accumulation || accumulation->dims.all())
        continue;
      candidates.push_back(op);
    }
    dropAccessedInLoop(parallelOp, candidates);

    SmallVector<Accumulation> accumulations;
    for (enzyme::AffineAtomicRMWOp op : candidates)
      accumulations.push_back(*getAccumulation(op, parallelOp));
    selectAccumulations(parallelOp, accumulations);
    for (const Accumulation &accumulation : accumulations)
      outerDims |= accumulation.dims;
    if (outerDims.none() || outerDims.all())
      return failure();

    auto createLoop = [&](bool outer, TypeRange resultTypes,
                          ArrayRef<arith::AtomicRMWKind> kinds) {
      SmallVector<AffineMap> lowerBounds, upperBounds;
      SmallVector<int64_t> steps;
      for (unsigned dim = 0; dim < numDims; ++dim) {
        if (outerDims[dim] != outer)
          continue;
        lowerBounds.push_back(parallelOp.getLowerBoundMap(dim));
        upperBounds.push_back(parallelOp.getUpperBoundMap(dim));
        steps.push_back(parallelOp.getSteps()[dim]);
      }
      return affine::AffineParallelOp::create(
          rewriter, parallelOp.getLoc(), resultTypes, kinds, lowerBounds,
          parallelOp.getLowerBoundsOperands(), upperBounds,
          parallelOp.getUpperBoundsOperands(), steps);
    };

    rewriter.setInsertionPoint(parallelOp);
    auto outerLoop = createLoop(/*outer=*/true, {}, {});
    rewriter.setInsertionPointToStart(outerLoop.getBody());
    SmallVector<Type> resultTypes;
    SmallVector<arith::AtomicRMWKind> kinds;
    for (Accumulation &accumulation : accumulations) {
      resultTypes.push_back(accumulation.op.getValue().getType());
      kinds.push_back(accumulation.op.getKind());
    }
    auto innerLoop = createLoop(/*outer=*/false, resultTypes, kinds);

    SmallVector<Value> ivs;
    unsigned nextOuter = 0, nextInner = 0;
    for (unsigned dim = 0; dim < numDims; ++dim)
      ivs.push_back(outerDims[dim] ? outerLoop.getIVs()[nextOuter++]
                                   : innerLoop.getIVs()[nextInner++]);

    // Accumulate the reduced values once per iteration of the outer loop.
    IRMapping mapping;
    mapping.map(parallelOp.getIVs(), ivs);
    rewriter.setInsertionPointAfter(innerLoop);
    SmallVector<Value> yielded;
    for (auto [accumulation, reduced] :
         llvm::zip_equal(accumulations, innerLoop.getResults())) {
      enzyme::AffineAtomicRMWOp op = accumulation.op;
      SmallVector<Value> indices =
          llvm::map_to_vector(accumulation.indices, [&](Value index) {
            return mapping.lookupOrDefault(index);
          });
      enzyme::AffineAtomicRMWOp::create(
          rewriter, op.getLoc(), op.getValue().getType(), op.getKind(),
          op.getOrdering(), reduced, op.getMemref(), indices, accumulation.map,
          op.getAlignmentAttr(), op.getFastmath(), op.getIgnoreDenormalMode());
      yielded.push_back(op.getValue());
    }

    // The reductions of the loop have no uses: only the new ones are yielded.
    Block *body = innerLoop.getBody();
    rewriter.setInsertionPoint(parallelOp.getBody()->getTerminator());
    rewriter.replaceOpWithNewOp<affine::AffineYieldOp>(
        parallelOp.getBody()->getTerminator(), yielded);
    for (Accumulation &accumulation : accumulations)
      rewriter.eraseOp(accumulation.op);
    if (!body->empty())
      rewriter.eraseOp(body->getTerminator());
    rewriter.inlineBlockBefore(parallelOp.getBody(), body, body->end(), ivs);
    rewriter.eraseOp(parallelOp);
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
    // Once a loop reduces, it is no longer split.
    patterns.add<SplitPartialReductions>(&getContext(), /*benefit=*/2);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
