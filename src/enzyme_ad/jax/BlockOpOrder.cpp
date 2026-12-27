//===- BlockOpOrder.cpp - Incremental per-block operation order -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/BlockOpOrder.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionKindInterface.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <iterator>
#include <limits>

using namespace mlir;
using namespace mlir::enzyme;

static constexpr uint64_t kInitialStride = 1ULL << 32;
static constexpr uint64_t kMaxLabel = std::numeric_limits<uint64_t>::max();

/// Returns the maximum element count permitted in an aligned 2^level label
/// interval before rebalancing expands to the next level: floor(2^(level/2)).
/// With 64-bit labels this supports up to 2^32 operations per block in
/// O(log N) amortized relabelings per insertion.
static uint64_t maxCountForLevel(unsigned level) {
  uint64_t base = 1ULL << (level / 2);
  if (level % 2 == 0)
    return base;
  // Approximate sqrt(2) as 181 / 128 = 1.4140625 without floating point.
  return (base * 181ULL) >> 7;
}

/// Mirrors `DominanceInfoBase::hasSSADominance` without constructing a
/// `DominanceInfo` instance.
static bool regionHasSSADominance(Region *region) {
  if (!region || !region->hasOneBlock())
    return true;
  if (Operation *parentOp = region->getParentOp()) {
    if (!parentOp->isRegistered())
      return false;
    if (auto regionKind = dyn_cast<RegionKindInterface>(parentOp))
      return regionKind.hasSSADominance(region->getRegionNumber());
  }
  return true;
}

void BlockOpOrder::rebuildBlock(Block *block) {
  DenseMap<Operation *, uint64_t> &map = orders[block];
  map.clear();
  uint64_t label = kInitialStride;
  for (Operation &op : *block) {
    map[&op] = label;
    if (label > kMaxLabel - kInitialStride) {
      uint64_t count = std::distance(block->begin(), block->end());
      uint64_t step = kMaxLabel / (count + 1);
      assert(step > 0 && "block exceeds 64-bit label capacity");
      uint64_t currentLabel = step;
      for (Operation &rebuiltOp : *block) {
        map[&rebuiltOp] = currentLabel;
        currentLabel += step;
      }
      return;
    }
    label += kInitialStride;
  }
}

bool BlockOpOrder::rebalance(DenseMap<Operation *, uint64_t> &map,
                             Operation *op, uint64_t anchorLabel) {
  Operation *first = op;
  uint64_t count = 1;
  Operation *left = op->getPrevNode();
  Operation *right = op->getNextNode();

  for (unsigned level = 1; level <= 64; ++level) {
    uint64_t rangeLow = 0;
    uint64_t rangeHigh = kMaxLabel;
    if (level < 64) {
      uint64_t mask = (1ULL << level) - 1;
      rangeLow = anchorLabel & ~mask;
      rangeHigh = rangeLow | mask;
    }

    while (left) {
      auto leftIt = map.find(left);
      if (leftIt == map.end())
        return false;
      if (leftIt->second < rangeLow)
        break;
      first = left;
      ++count;
      left = left->getPrevNode();
    }
    while (right) {
      auto rightIt = map.find(right);
      if (rightIt == map.end())
        return false;
      if (rightIt->second > rangeHigh)
        break;
      ++count;
      right = right->getNextNode();
    }

    if (count <= maxCountForLevel(level)) {
      uint64_t step =
          (level == 64) ? (kMaxLabel / count) : ((1ULL << level) / count);
      uint64_t offset = step / 2;
      Operation *current = first;
      for (uint64_t i = 0; i < count; ++i) {
        map[current] = rangeLow + offset + step * i;
        current = current->getNextNode();
      }
      return true;
    }
  }
  return false;
}

static bool isStablehloReduce(Operation *op) {
  return op && op->getName().getStringRef() == "stablehlo.reduce";
}

static bool isReduceSliceLeafOp(Operation *op) {
  StringRef name = op->getName().getStringRef();
  return name == "stablehlo.slice" || name == "stablehlo.reduce" ||
         name == "stablehlo.reshape";
}

void BlockOpOrder::invalidateReduceSliceCacheForOp(Operation *op) {
  if (reduceSliceCache.empty())
    return;

  bool wasCached = reduceSliceCache.erase(op);
  Operation *enclosingReduce =
      isStablehloReduce(op->getParentOp()) ? op->getParentOp() : nullptr;
  if (!wasCached && !enclosingReduce && !isReduceSliceLeafOp(op))
    return;

  SmallVector<std::pair<Operation *, unsigned>, 8> worklist;
  SmallPtrSet<Operation *, 16> seen;
  seen.insert(op);
  if (wasCached)
    worklist.push_back({op, 0});
  else if (isReduceSliceLeafOp(op))
    worklist.push_back({op, 1});
  if (enclosingReduce && seen.insert(enclosingReduce).second)
    worklist.push_back({enclosingReduce, 1});

  while (!worklist.empty()) {
    auto [cur, depth] = worklist.pop_back_val();
    for (Operation *user : cur->getUsers()) {
      if (reduceSliceCache.erase(user)) {
        if (seen.insert(user).second)
          worklist.push_back({user, 0});
      } else if (depth > 0 && depth < 3 && isReduceSliceLeafOp(user)) {
        if (seen.insert(user).second)
          worklist.push_back({user, depth + 1});
      }
    }
  }
}

void BlockOpOrder::notifyOperationInserted(Operation *op,
                                           OpBuilder::InsertPoint previous) {
  if (!reduceSliceCache.empty()) {
    if (Operation *parent = op->getParentOp(); isStablehloReduce(parent))
      invalidateReduceSliceCacheForOp(parent);
    if (previous.isSet()) {
      if (Operation *prevParent = previous.getBlock()->getParentOp();
          isStablehloReduce(prevParent))
        invalidateReduceSliceCacheForOp(prevParent);
    }
  }
  if (orders.empty())
    return;
  Block *block = op->getBlock();
  if (!block)
    return;
  if (previous.isSet() && previous.getBlock() != block) {
    if (auto oldIt = orders.find(previous.getBlock()); oldIt != orders.end())
      oldIt->second.erase(op);
  }
  auto blockIt = orders.find(block);
  if (blockIt == orders.end())
    return;

  DenseMap<Operation *, uint64_t> &map = blockIt->second;
  Operation *prev = op->getPrevNode();
  Operation *next = op->getNextNode();

  if (!prev && !next) {
    map[op] = kInitialStride;
    return;
  }

  if (!prev) {
    auto nextIt = map.find(next);
    if (nextIt == map.end()) {
      orders.erase(blockIt);
      return;
    }
    uint64_t high = nextIt->second;
    if (high > 1) {
      map[op] = high / 2;
      return;
    }
    if (!rebalance(map, op, /*anchorLabel=*/0))
      orders.erase(blockIt);
    return;
  }

  auto prevIt = map.find(prev);
  if (prevIt == map.end()) {
    orders.erase(blockIt);
    return;
  }
  uint64_t low = prevIt->second;

  if (!next) {
    if (low <= kMaxLabel - kInitialStride) {
      map[op] = low + kInitialStride;
      return;
    }
    if (low < kMaxLabel) {
      map[op] = low + (kMaxLabel - low + 1) / 2;
      return;
    }
    if (!rebalance(map, op, kMaxLabel))
      orders.erase(blockIt);
    return;
  }

  auto nextIt = map.find(next);
  if (nextIt == map.end()) {
    orders.erase(blockIt);
    return;
  }
  uint64_t high = nextIt->second;
  if (high <= low) {
    orders.erase(blockIt);
    return;
  }
  if (high > low + 1) {
    map[op] = low + (high - low) / 2;
    return;
  }
  if (!rebalance(map, op, low))
    orders.erase(blockIt);
}

void BlockOpOrder::notifyOperationModified(Operation *op) {
  invalidateReduceSliceCacheForOp(op);
}

void BlockOpOrder::notifyOperationErased(Operation *op) {
  invalidateReduceSliceCacheForOp(op);
  if (orders.empty())
    return;
  if (Block *block = op->getBlock()) {
    if (auto blockIt = orders.find(block); blockIt != orders.end())
      blockIt->second.erase(op);
  }
}

void BlockOpOrder::notifyBlockInserted(Block *block, Region *previous,
                                       Region::iterator previousIt) {
  if (!reduceSliceCache.empty()) {
    if (Operation *parent = block->getParentOp(); isStablehloReduce(parent))
      invalidateReduceSliceCacheForOp(parent);
    if (previous) {
      if (Operation *prevParent = previous->getParentOp();
          isStablehloReduce(prevParent))
        invalidateReduceSliceCacheForOp(prevParent);
    }
  }
  // Freshly allocated blocks cannot reuse stale entries; blocks moved between
  // regions keep their internal operation order intact.
  if (!previous && !orders.empty())
    orders.erase(block);
}

void BlockOpOrder::notifyBlockErased(Block *block) {
  if (!reduceSliceCache.empty()) {
    if (Operation *parent = block->getParentOp(); isStablehloReduce(parent))
      invalidateReduceSliceCacheForOp(parent);
    for (Operation &op : *block)
      invalidateReduceSliceCacheForOp(&op);
  }
  if (!orders.empty())
    orders.erase(block);
}

bool BlockOpOrder::isBeforeInBlock(Operation *a, Operation *b) {
  assert(a && b && "expected non-null operations");
  Block *block = a->getBlock();
  assert(block && b->getBlock() == block &&
         "expected operations in the same non-null block");
  if (a == b)
    return false;

  auto blockIt = orders.find(block);
  if (blockIt == orders.end()) {
    rebuildBlock(block);
    blockIt = orders.find(block);
  }
  DenseMap<Operation *, uint64_t> &map = blockIt->second;
  auto aIt = map.find(a);
  auto bIt = map.find(b);
  if (aIt == map.end() || bIt == map.end()) {
    rebuildBlock(block);
    DenseMap<Operation *, uint64_t> &rebuilt = orders[block];
    return rebuilt.lookup(a) < rebuilt.lookup(b);
  }
  return aIt->second < bIt->second;
}

bool BlockOpOrder::properlyDominates(Operation *a, Operation *b,
                                     std::optional<DominanceInfo> &domInfo,
                                     bool enclosingOpOk) {
  assert(a && b && "expected non-null operations");
  Block *aBlock = a->getBlock();
  assert(aBlock && b->getBlock() && "expected operations with parent blocks");

  if (a == b)
    return !regionHasSSADominance(aBlock->getParent());

  if (Operation *ancestor = aBlock->findAncestorOpInBlock(*b)) {
    if (!regionHasSSADominance(aBlock->getParent()))
      return true;
    if (ancestor == a)
      return enclosingOpOk;
    return isBeforeInBlock(a, ancestor);
  }

  if (!domInfo)
    domInfo.emplace();
  return domInfo->properlyDominates(a, b, enclosingOpOk);
}

bool BlockOpOrder::dominates(Operation *a, Operation *b,
                             std::optional<DominanceInfo> &domInfo) {
  return a == b || properlyDominates(a, b, domInfo);
}
