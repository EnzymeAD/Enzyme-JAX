#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_SINKKERNELBOUNDARYVALUESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Walks `value`'s producer chain within `producer`'s body, deciding whether
// it can be moved into `consumer`'s body without adding any new cross-kernel
// dependency. The caller moves a chain only when nothing but `consumer` reads
// it (see `isPrivateToConsumer`), so no work is duplicated.
//
// - A leaf that is one of `producer`'s own block arguments corresponds to an
//   external value (producer's operand at that index). If consumer already
//   takes that value as an operand, it is reused. Otherwise the value can be
//   appended to consumer's operands, but only when it is not another
//   kernel's result: a function-level value (an argument cast, a constant)
//   is available everywhere and adds no scheduling edge, whereas a kernel
//   result would make consumer wait on a kernel it never depended on.
// - A leaf whose defining op sits outside producer's body needs no such
//   check. A DistributedKernelOp body need not be isolated from above (the
//   same reason buildKernelBodyModule re-closes over implicit captures when
//   building a kernel's standalone module), so anything defined in an enclosing
//   scope already dominates, and is visible to, every sibling kernel including
//   consumer.
//
// `chain` collects the ops to clone in dependency order (each op's operands
// already visited before the op itself), for replaying with a single
// IRMapping. `leafMap` collects the producer-body-block-argument to
// consumer-body-block-argument substitutions the clone needs; a leaf whose
// external value consumer does not yet take is recorded in `leafMap` with a
// null value and in `newOperands` (external value -> producer block args it
// feeds) for the caller to append once the whole chain is accepted.
static bool
collectSinkableChain(DistributedKernelOp producer, DistributedKernelOp consumer,
                     Value value, llvm::SetVector<Operation *> &chain,
                     DenseMap<Value, Value> &leafMap,
                     llvm::MapVector<Value, SmallVector<Value>> &newOperands) {
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (blockArg.getOwner() != &producer.getBody().front())
      return true; // Not producer's own block arg: an outer-scope value.
    if (leafMap.count(blockArg))
      return true;
    Value external = producer.getArguments()[blockArg.getArgNumber()];
    ValueRange consumerArgs = consumer.getArguments();
    auto it = llvm::find(consumerArgs, external);
    if (it == consumerArgs.end()) {
      if (external.getDefiningOp<DistributedKernelOp>())
        return false;
      leafMap[blockArg] = Value();
      newOperands[external].push_back(blockArg);
      return true;
    }
    size_t consumerIdx = std::distance(consumerArgs.begin(), it);
    leafMap[blockArg] = consumer.getBody().front().getArgument(consumerIdx);
    return true;
  }

  Operation *def = value.getDefiningOp();
  if (def->getParentRegion() != &producer.getBody())
    return true; // Already outside producer's body, so already shared.
  if (chain.contains(def))
    return true;
  if (def->getNumRegions() != 0)
    return false;
  bool isConstant = def->hasTrait<OpTrait::ConstantLike>();
  if (!isConstant) {
    if (!isMemoryEffectFree(def))
      return false;
    for (Value operand : def->getOperands())
      if (!collectSinkableChain(producer, consumer, operand, chain, leafMap,
                                newOperands))
        return false;
  }
  chain.insert(def);
  return true;
}

// True if sinking `chain` relocates its work instead of duplicating it: every
// op in it is read only by other chain ops or by a `producer` yield slot whose
// result only `consumer` reads. `chain` is the union of all chains going from
// `producer` to `consumer`, so privacy is judged over the union and chains
// sharing a subexpression qualify.
static bool isPrivateToConsumer(DistributedKernelOp producer,
                                DistributedKernelOp consumer,
                                const llvm::SetVector<Operation *> &chain) {
  for (Operation *op : chain)
    for (OpOperand &use : op->getUses()) {
      Operation *user = use.getOwner();
      if (chain.contains(user))
        continue;
      if (!isa<DistributedYieldOp>(user) || user->getParentOp() != producer)
        return false;
      Value result = producer.getResult(use.getOperandNumber());
      if (!llvm::all_of(result.getUsers(),
                        [&](Operation *reader) { return reader == consumer; }))
        return false;
    }
  return true;
}

// For every producer kernel whose results `kernel` reads, moves the yielded
// values' producer chains into `kernel`'s own body (see collectSinkableChain),
// so the values no longer cross the kernel boundary as ordinary operands.
//
// Chains from one producer are judged together (see `isPrivateToConsumer`): a
// chain sinks only into its single consumer. If anything else reads it, it
// stays, since copying would compute (and a sum-of-costs search would price)
// the same work twice.
//
// The operand list and the producer's results are left untouched. The block
// argument loses its last use, and the dead-result/dead-operand
// canonicalizations plus EraseDeadKernel clean up the now-unused pair.
struct SinkKernelBoundaryValues : public OpRewritePattern<DistributedKernelOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DistributedKernelOp kernel,
                                PatternRewriter &rewriter) const override {
    Block &body = kernel.getBody().front();
    // Sinking appends operands, which invalidates a live view of the list.
    SmallVector<Value> originalOperands(kernel.getArguments());
    llvm::MapVector<DistributedKernelOp, SmallVector<size_t>> byProducer;
    for (auto [idx, operand] : llvm::enumerate(originalOperands)) {
      auto producer = operand.getDefiningOp<DistributedKernelOp>();
      if (producer && producer != kernel && !body.getArgument(idx).use_empty())
        byProducer[producer].push_back(idx);
    }

    bool sunkAny = false;
    for (auto &[producer, indices] : byProducer) {
      auto yieldOp =
          cast<DistributedYieldOp>(producer.getBody().front().getTerminator());
      auto yieldedAt = [&](size_t idx) {
        return yieldOp.getReturns()[cast<OpResult>(originalOperands[idx])
                                        .getResultNumber()];
      };

      // The union of the chains that can individually be sunk. A scratch
      // attempt keeps a failed chain's partial results out of the union.
      llvm::SetVector<Operation *> chain;
      DenseMap<Value, Value> leafMap;
      llvm::MapVector<Value, SmallVector<Value>> newOperands;
      SmallVector<size_t> sinkable;
      for (size_t idx : indices) {
        llvm::SetVector<Operation *> scratchChain;
        DenseMap<Value, Value> scratchLeaves;
        llvm::MapVector<Value, SmallVector<Value>> scratchOperands;
        if (!collectSinkableChain(producer, kernel, yieldedAt(idx),
                                  scratchChain, scratchLeaves, scratchOperands))
          continue;
        collectSinkableChain(producer, kernel, yieldedAt(idx), chain, leafMap,
                             newOperands);
        sinkable.push_back(idx);
      }
      if (sinkable.empty() || !isPrivateToConsumer(producer, kernel, chain))
        continue;

      if (!newOperands.empty()) {
        MLIRContext *ctx = rewriter.getContext();
        SmallVector<IndexedTensorShardingAttr> shardings(
            kernel.getArgumentShardings().getShardings());
        rewriter.modifyOpInPlace(kernel, [&] {
          for (auto &[external, producerArgs] : newOperands) {
            kernel.getArgumentsMutable().append(external);
            shardings.push_back(
                buildEmptyShardingForType(ctx, external.getType()));
            BlockArgument arg =
                body.addArgument(external.getType(), kernel.getLoc());
            for (Value producerArg : producerArgs)
              leafMap[producerArg] = arg;
          }
          kernel.setArgumentShardingsAttr(
              IndexedTensorShardingPerValueAttr::get(ctx, shardings));
        });
      }

      IRMapping mapping;
      for (auto &entry : leafMap)
        mapping.map(entry.first, entry.second);
      rewriter.setInsertionPointToStart(&body);
      for (Operation *op : chain)
        rewriter.clone(*op, mapping);
      for (size_t idx : sinkable)
        rewriter.replaceAllUsesWith(body.getArgument(idx),
                                    mapping.lookupOrDefault(yieldedAt(idx)));
      sunkAny = true;
    }
    return success(sunkAny);
  }
};

// Erases a kernel none of whose results are used and whose body has no memory
// effects, which is what remains of a producer once all its chains have been
// sunk into their consumer. The erase lives in this pass because the kernel
// canonicalization refuses to touch an all-dead kernel (the op declares no
// memory effects, so it is not known to be removable).
struct EraseDeadKernel : public OpRewritePattern<DistributedKernelOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DistributedKernelOp kernel,
                                PatternRewriter &rewriter) const override {
    if (kernel.getNumResults() == 0 ||
        !llvm::all_of(kernel.getResults(),
                      [](Value result) { return result.use_empty(); }))
      return failure();
    WalkResult effectful = kernel.getBody().walk([](Operation *op) {
      return isa<DistributedYieldOp>(op) || isMemoryEffectFree(op)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    });
    if (effectful.wasInterrupted())
      return failure();
    rewriter.eraseOp(kernel);
    return success();
  }
};

struct SinkKernelBoundaryValuesPass
    : public impl::SinkKernelBoundaryValuesPassBase<
          SinkKernelBoundaryValuesPass> {
  using SinkKernelBoundaryValuesPassBase::SinkKernelBoundaryValuesPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<SinkKernelBoundaryValues, EraseDeadKernel>(context);
    DistributedKernelOp::getCanonicalizationPatterns(patterns, context);
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    ModuleOp module = getOperation();
    if (failed(applyPatternsGreedily(module, std::move(patterns), config))) {
      mlir::emitError(module.getLoc())
          << "sink-kernel-boundary-values: greedy rewrite did not converge";
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
