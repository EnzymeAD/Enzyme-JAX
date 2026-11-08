#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H

#include "DerivationPareto.h"

#include <memory>
#include <mutex>
#include <optional>

namespace mlir::enzyme::distributed {

// The derivation frontiers shared by everything in one MLIRContext that
// derives at the default ParetoOptions (distributed-print-derivations and the
// axis analysis): they intern their keys in one expander and ask one engine,
// so a key's set is derived once per context.
//
// There is a single ruleset today, so keys alone identify a set. Once there
// are several rulesets, the ruleset must join the key. Rules must all be
// registered before the first use(); sets derived earlier would silently miss
// later ones, which use() asserts.
//
// The expander and engine are not thread-safe; use() hands them out under the
// cache's mutex. The axis analysis holds its access while it derives one
// operator's frontier, so nothing called meanwhile may call use(). The cache
// lives on the DistributedDialect, so keys and sets last as long as the
// context.
class DerivationCache {
public:
  // The expander and engine, usable until the access is destroyed. Holds the
  // cache's mutex, so don't call use() again on the same thread meanwhile.
  class Access {
    // Declared first so the lock is held while the cache creates its members.
    std::unique_lock<std::mutex> lock;

  public:
    BottomUpExpander &expander;
    ParetoDerivationEngine &engine;

  private:
    friend class DerivationCache;
    explicit Access(DerivationCache &cache)
        : lock(cache.mutex), expander(cache.ensureCreated()),
          engine(*cache.engine) {}
  };

  explicit DerivationCache(MLIRContext *context) : context(context) {}

  Access use() { return Access(*this); }

private:
  // The caller holds the mutex.
  BottomUpExpander &ensureCreated();

  MLIRContext *context;
  std::mutex mutex;
  // Created on first use: the expander needs the func, axis and distributed
  // dialects loaded, which isn't guaranteed while the distributed dialect
  // initializes.
  std::optional<BottomUpExpander> expander;
  std::optional<ParetoDerivationEngine> engine;
  // The registry's rule count when the expander was created.
  size_t numRulesAtCreation = 0;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
DerivationCache &getDerivationCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H
