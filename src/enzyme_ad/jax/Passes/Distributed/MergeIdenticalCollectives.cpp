// Merges identical distributed.Collective ops within a block; see the pass
// description in Passes.td.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CollectiveIdentity.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_MERGEIDENTICALCOLLECTIVESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The one distributed.Await of `collective`'s handle, which
// distributed-lower-collectives also expects.
DistributedAwait getAwait(DistributedCollectiveOp collective) {
  assert(collective->hasOneUse() && "a collective is awaited once");
  return cast<DistributedAwait>(*collective->user_begin());
}

// Replaces `later` by `earlier`, an identical collective before it in the same
// block. Their awaits merge into the first of the two, which then awaits
// `earlier`: being first in the block, it dominates every reader of the other.
// Changes nothing when the awaits are in different blocks.
//
// The search's rollout counts one of two identical edges and writes a chunk
// item (kChunkAttrName) only on that one's await, which need not be the
// await kept, so the item moves to the kept await. The order tag
// (kOrderAttrName) does not: the dropped await's place in the order is not the
// kept one's.
void mergeInto(DistributedCollectiveOp earlier, DistributedCollectiveOp later) {
  DistributedAwait earlierAwait = getAwait(earlier);
  DistributedAwait laterAwait = getAwait(later);
  if (earlierAwait->getBlock() != laterAwait->getBlock())
    return;
  DistributedAwait kept = earlierAwait, dropped = laterAwait;
  if (laterAwait->isBeforeInBlock(earlierAwait))
    std::swap(kept, dropped);
  if (Attribute item = dropped->getAttr(kChunkAttrName)) {
    assert(!kept->hasAttr(kChunkAttrName) &&
           "the rollout chunks one of two identical edges");
    kept->setAttr(kChunkAttrName, item);
  }
  kept.getAsyncHandleMutable().assign(earlier.getAsyncHandle());
  dropped.getValue().replaceAllUsesWith(kept.getValue());
  dropped.erase();
  later.erase();
}

struct MergeIdenticalCollectivesPass
    : public impl::MergeIdenticalCollectivesPassBase<
          MergeIdenticalCollectivesPass> {
  using MergeIdenticalCollectivesPassBase::MergeIdenticalCollectivesPassBase;

  void runOnOperation() override {
    CollectiveIdentity identity;
    // Post-order, so a block's nested ops are walked before it changes.
    getOperation()->walk([&](Block *block) {
      // Collected first: a merge erases an await, which may be the op after
      // the collective.
      SmallVector<DistributedCollectiveOp> collectives;
      for (auto collective : block->getOps<DistributedCollectiveOp>())
        if (isa<TensorType>(collective.getInputObject().getType()))
          collectives.push_back(collective);
      // The collectives kept so far, by hash. A collective that reads the
      // await of a merged one reads the kept await by the time it is met, so
      // chains of identical collectives merge in one pass.
      llvm::DenseMap<llvm::hash_code, SmallVector<DistributedCollectiveOp>>
          kept;
      for (DistributedCollectiveOp collective : collectives) {
        SmallVector<DistributedCollectiveOp> &candidates =
            kept[identity.hash(collective)];
        auto *found =
            llvm::find_if(candidates, [&](DistributedCollectiveOp candidate) {
              return identity.equal(candidate, collective);
            });
        if (found == candidates.end()) {
          candidates.push_back(collective);
          continue;
        }
        mergeInto(*found, collective);
      }
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
