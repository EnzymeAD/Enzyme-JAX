#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H

#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/StringMap.h"

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

// Exact, context-wide memo of what a cost backend and the collective cost model
// returned, so the search and the annotate pass price an identical kernel or
// collective once. It holds values only: plain strings and numbers, never IR
// owned by a context, so a hit can't refer to IR that was destroyed. The code
// that computes the keys and fills the maps lives with its users
// (Passes/Distributed/KernelCostQuery.h, AnnotateKernelLatency.cpp).
//
// Keys are opaque strings; callers hash what determines a result into them.
// Each map has its own mutex around lookups and inserts. A caller computes a
// missing value outside the lock, so two threads may both compute one entry;
// the first insert wins and the entries are equal. The cache lives on the
// DistributedDialect, so entries last as long as the context.
class CostCache {
public:
  // What the structural kernel level maps a kernel's key to: the text key of
  // its simplified local module, or the diagnostic with which pricing the
  // kernel was rejected. Exactly one is set.
  struct StructuralEntry {
    std::optional<std::string> textKey;
    std::string rejection;
  };

  // A backend's output for one simplified local module.
  struct AnnotatedKernel {
    // The annotated module printed without locations.
    std::string moduleText;
    // The sum of distributed.latency over @kernel's top-level ops, in
    // nanoseconds.
    double latency;
  };

  // A collective's cost in nanoseconds, or why it can't be planned.
  struct CollectiveEntry {
    std::optional<int64_t> cost;
    std::string unplannable;
  };

  // The plan the search chose for a unit (a kernel that is planned as a
  // whole). Only lookupUnit exists; no insert is provided.
  struct UnitPlan {};

  // Structural kernel level: a key over a kernel's fingerprint, canonical
  // slots, backend and target, to its text key or rejection.
  std::optional<StructuralEntry> lookupStructural(llvm::StringRef key);
  void insertStructural(llvm::StringRef key, StructuralEntry entry);

  // Text level: a key over the backend, target and simplified local module
  // text, to the backend's annotated module and its latency.
  std::optional<AnnotatedKernel> lookupAnnotated(llvm::StringRef textKey);
  void insertAnnotated(llvm::StringRef textKey, AnnotatedKernel entry);
  // Only the latency of the entry, without copying its module text.
  std::optional<double> lookupAnnotatedLatency(llvm::StringRef textKey);

  // Collective memo.
  std::optional<CollectiveEntry> lookupCollective(llvm::StringRef key);
  void insertCollective(llvm::StringRef key, CollectiveEntry entry);

  std::optional<UnitPlan> lookupUnit(llvm::StringRef key);

private:
  template <typename Entry> struct Level {
    std::mutex mutex;
    llvm::StringMap<Entry> entries;

    std::optional<Entry> lookup(llvm::StringRef key) {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = entries.find(key);
      if (it == entries.end())
        return std::nullopt;
      return it->second;
    }
    void insert(llvm::StringRef key, Entry entry) {
      std::lock_guard<std::mutex> lock(mutex);
      entries.try_emplace(key, std::move(entry));
    }
  };

  Level<StructuralEntry> structural;
  Level<AnnotatedKernel> annotated;
  Level<CollectiveEntry> collectives;
  Level<UnitPlan> units;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
CostCache &getCostCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H
