

#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PARTIALORDER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PARTIALORDER_H

#include <cassert>

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/AnalysisManager.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::enzyme::distributed {

enum class Order { LessThan, Equal, GreaterThan, Incomparable };

/**
 * A build-then-query partial order: record the direct orderings with addOrder,
 * take the transitive closure once with close(), then compare. The orderings
 * must be acyclic.
 *
 * The closure is stored as N^2 bits for N keys, so compare is two lookups and
 * a bit test.
 */
template <typename KeyType> class PartialOrder {
private:
  llvm::DenseMap<KeyType, unsigned> index_of;
  // successors[i]: the indices of the keys directly greater than key i.
  llvm::SmallVector<llvm::SmallVector<unsigned, 2>> successors;
  // greater_than[i]: bit j is set when key j is greater than key i.
  llvm::SmallVector<llvm::BitVector> greater_than;
  bool closed = false;

  unsigned indexFor(const KeyType key);

public:
  /**
   * This can only be called after closing the partial order
   */
  Order compare(const KeyType lhs, const KeyType rhs) const;
  /**
   * Adding cycles is not allowed!
   */
  void addOrder(const KeyType lesser, const KeyType greater);
  void close();
};

template <typename KeyType>
Order PartialOrder<KeyType>::compare(const KeyType lhs,
                                     const KeyType rhs) const {
  assert(closed && "Partial order must be closed before comparing");
  if (lhs == rhs) {
    return Order::Equal;
  }
  auto lhsIt = index_of.find(lhs);
  auto rhsIt = index_of.find(rhs);
  if (lhsIt == index_of.end() || rhsIt == index_of.end()) {
    return Order::Incomparable;
  }
  if (greater_than[lhsIt->second].test(rhsIt->second)) {
    return Order::LessThan;
  }
  if (greater_than[rhsIt->second].test(lhsIt->second)) {
    return Order::GreaterThan;
  }
  return Order::Incomparable;
}

// A key's index is assigned when an ordering first names it.
template <typename KeyType>
unsigned PartialOrder<KeyType>::indexFor(const KeyType key) {
  auto [it, inserted] = index_of.try_emplace(key, successors.size());
  if (inserted) {
    successors.emplace_back();
  }
  return it->second;
}

template <typename KeyType>
void PartialOrder<KeyType>::addOrder(const KeyType lesser,
                                     const KeyType greater) {
  assert(!closed && "Cannot add order after closing the partial order");
  unsigned lesserIndex = indexFor(lesser);
  unsigned greaterIndex = indexFor(greater);
  successors[lesserIndex].push_back(greaterIndex);
}

template <typename KeyType> void PartialOrder<KeyType>::close() {
  assert(!closed && "Cannot close an already closed partial order");
  closed = true;

  // Order the keys so that every key comes before its successors (Kahn's
  // algorithm), then fill the rows back to front: a key's row is the union of
  // its successors' rows and the successors themselves, all complete by then.
  unsigned keyCount = successors.size();
  llvm::SmallVector<unsigned> predecessorCount(keyCount, 0);
  for (const auto &keySuccessors : successors) {
    for (unsigned successor : keySuccessors) {
      ++predecessorCount[successor];
    }
  }
  llvm::SmallVector<unsigned> topologicalOrder;
  topologicalOrder.reserve(keyCount);
  for (unsigned key = 0; key < keyCount; ++key) {
    if (predecessorCount[key] == 0) {
      topologicalOrder.push_back(key);
    }
  }
  for (size_t next = 0; next < topologicalOrder.size(); ++next) {
    for (unsigned successor : successors[topologicalOrder[next]]) {
      if (--predecessorCount[successor] == 0) {
        topologicalOrder.push_back(successor);
      }
    }
  }
  assert(topologicalOrder.size() == keyCount &&
         "Cycle detected in partial order");

  greater_than.assign(keyCount, llvm::BitVector(keyCount));
  for (unsigned key : llvm::reverse(topologicalOrder)) {
    for (unsigned successor : successors[key]) {
      greater_than[key].set(successor);
      greater_than[key] |= greater_than[successor];
    }
  }
  successors.clear();
}

/**
 * Gives a partial order for a single block, where dependency is defined solely
 * by SSA use-def chains. A use from a nested op counts as a use by the op of
 * the block that holds it.
 */
class SSABlockPartialOrderAnalysis {
public:
  SSABlockPartialOrderAnalysis(mlir::Block *block) : block(block) {
    if (!block) {
      valid = false;
      return;
    }
    buildPartialOrder();
  }
  SSABlockPartialOrderAnalysis(Operation *op) {
    if (!op || op->getNumRegions() == 0 || !op->getRegion(0).hasOneBlock()) {
      valid = false;
      return;
    }
    block = &op->getRegion(0).front();
    buildPartialOrder();
  }

  bool isValid() const { return valid; }

  PartialOrder<mlir::Operation *> &getPartialOrder() { return partial_order; }
  const PartialOrder<mlir::Operation *> &getPartialOrder() const {
    return partial_order;
  }

private:
  bool valid = true;
  mlir::Block *block;
  void buildPartialOrder();

  PartialOrder<mlir::Operation *> partial_order;
};

// Module-scoped wrapper that computes SSA block partial order for @main
// entry block when available.
class MainFunctionSSABlockPartialOrderAnalysis {
public:
  MainFunctionSSABlockPartialOrderAnalysis(ModuleOp module,
                                           AnalysisManager &analysisManager);

  bool isValid() const { return valid; }

  SSABlockPartialOrderAnalysis &getAnalysis() {
    assert(valid && analysis && "main block partial order unavailable");
    return *analysis;
  }
  const SSABlockPartialOrderAnalysis &getAnalysis() const {
    assert(valid && analysis && "main block partial order unavailable");
    return *analysis;
  }

  PartialOrder<mlir::Operation *> &getPartialOrder() {
    return getAnalysis().getPartialOrder();
  }
  const PartialOrder<mlir::Operation *> &getPartialOrder() const {
    return getAnalysis().getPartialOrder();
  }

private:
  bool valid = true;
  SSABlockPartialOrderAnalysis *analysis = nullptr;
};
} // namespace mlir::enzyme::distributed

#endif