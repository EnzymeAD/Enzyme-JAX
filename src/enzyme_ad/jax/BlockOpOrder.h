//===- BlockOpOrder.h - Incremental per-block operation order ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_AD_JAX_BLOCK_OP_ORDER_H
#define ENZYME_AD_JAX_BLOCK_OP_ORDER_H

#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"

#include <cstdint>
#include <optional>

namespace mlir {
class Block;
class Operation;

namespace enzyme {

/// Tracks per-block relative operation order incrementally across rewriter
/// mutations, avoiding repeated O(|block|) `Block::recomputeOpOrder` scans when
/// rewrites interleave insertions or moves with ordering queries.
///
/// Labels are assigned lazily on the first query for a block and maintained via
/// sparse 64-bit integer tags with prefix-trie density rebalancing. Attach this
/// object as a `RewriterBase::Listener` (for example via
/// `GreedyRewriteConfig::setListener` or `IRRewriter::setListener`) so all IR
/// mutations through the rewriter keep the cached order up to date.
class BlockOpOrder : public RewriterBase::Listener {
public:
  /// Returns whether `a` strictly precedes `b` in their shared parent block.
  /// Both operations must belong to the same non-null block.
  bool isBeforeInBlock(Operation *a, Operation *b);

  /// Returns whether `a` properly dominates `b`, answering same-block (and
  /// nested-in-same-block) queries from the tracked block order and lazily
  /// constructing `domInfo` only for cross-block queries.
  bool properlyDominates(Operation *a, Operation *b,
                         std::optional<DominanceInfo> &domInfo,
                         bool enclosingOpOk = true);

  /// Returns whether `a` dominates `b`, answering same-block queries from the
  /// tracked block order and falling back to `domInfo` across blocks.
  bool dominates(Operation *a, Operation *b,
                 std::optional<DominanceInfo> &domInfo);

  /// Drops cached order labels for `block`. The next query rebuilds it lazily.
  void invalidate(Block *block) { orders.erase(block); }

  /// Drops cached order labels for all blocks.
  void clear() { orders.clear(); }

  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override;
  void notifyOperationErased(Operation *op) override;
  void notifyBlockInserted(Block *block, Region *previous,
                           Region::iterator previousIt) override;
  void notifyBlockErased(Block *block) override;

private:
  void rebuildBlock(Block *block);
  bool rebalance(DenseMap<Operation *, uint64_t> &map, Operation *op,
                 uint64_t anchorLabel);

  DenseMap<Block *, DenseMap<Operation *, uint64_t>> orders;
};

/// Active `BlockOpOrder` on this thread for cached pattern sets that do not
/// capture a per-run `BlockOpOrder *`.
inline thread_local BlockOpOrder *activeBlockOrder = nullptr;

/// Returns `explicitOrder` when non-null, otherwise the thread's active order.
inline BlockOpOrder *effectiveBlockOrder(BlockOpOrder *explicitOrder) {
  return explicitOrder ? explicitOrder : activeBlockOrder;
}

/// Sets `activeBlockOrder` for its lifetime.
class ActiveBlockOpOrderScope {
public:
  explicit ActiveBlockOpOrderScope(BlockOpOrder *order)
      : previous(activeBlockOrder) {
    activeBlockOrder = order;
  }
  ~ActiveBlockOpOrderScope() { activeBlockOrder = previous; }
  ActiveBlockOpOrderScope(const ActiveBlockOpOrderScope &) = delete;
  ActiveBlockOpOrderScope &operator=(const ActiveBlockOpOrderScope &) = delete;

private:
  BlockOpOrder *previous;
};

} // namespace enzyme
} // namespace mlir

#endif // ENZYME_AD_JAX_BLOCK_OP_ORDER_H
