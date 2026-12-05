#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H

#include "DerivationPareto.h"

#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>

namespace mlir::enzyme::distributed {

// The default decimation threshold (DerivationCache::setDecimationThreshold):
// the most rule choices a derivation tree's root may keep before the tree is
// derived at a coarser stride. 0 never decimates.
constexpr unsigned kDefaultDecimationThreshold = 0;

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
// cache's mutex. The axis analysis holds one access for each operator's
// choice, so nothing called meanwhile may call use(). The cache lives on the
// DistributedDialect, so keys and sets last as long as the context.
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
    // The cache's decimation threshold when the access was taken.
    unsigned decimationThreshold;

  private:
    friend class DerivationCache;
    explicit Access(DerivationCache &cache)
        : lock(cache.mutex), expander(cache.ensureCreated()),
          engine(*cache.engine),
          decimationThreshold(cache.decimationThreshold) {}
  };

  explicit DerivationCache(MLIRContext *context) : context(context) {}

  Access use() { return Access(*this); }

  // Sets the threshold at which internRootKey decimates the trees it roots
  // (BottomUpExpander::decimate), for every root interned afterwards.
  void setDecimationThreshold(unsigned threshold) {
    std::lock_guard<std::mutex> guard(mutex);
    decimationThreshold = threshold;
  }

  // Records that `unit` has warned about the mesh digit (axis, stride, extent)
  // and returns whether this is the first time, so that a warning about a unit
  // is emitted once per context however many times its plan is chosen. Takes
  // its own lock, so it is safe while an Access is held.
  bool markWarned(const Operation *unit, size_t axis, int64_t stride,
                  int64_t extent) {
    std::lock_guard<std::mutex> guard(warnedMutex);
    return warnedDigits.emplace(unit, axis, stride, extent).second;
  }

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
  unsigned decimationThreshold = kDefaultDecimationThreshold;
  std::mutex warnedMutex;
  std::set<std::tuple<const Operation *, size_t, int64_t, int64_t>>
      warnedDigits;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
DerivationCache &getDerivationCache(MLIRContext *context);

// A description interned in the context's derivation cache: its key, where
// its axes went in the key, and the key's axis extents.
struct InternedKey {
  KeyId id;
  SmallVector<KeyAxisRef> axisMap;
  SmallVector<uint64_t> extents;
};

// The helpers below work on an access to the derivation cache, which holds
// the cache's lock for as long as it lives. A caller takes one access for all
// of its cache work, and nothing it calls asks for the cache again, since the
// mutex isn't recursive.

// The key of `description`, which describes `op` (whose operand and result
// types join the key), at stride 1, where the key keeps every rule choice so
// that any choice named in a plan's text can be read against it.
InternedKey internKey(DerivationCache::Access &derivation, Operation *op,
                      const GrammarDescription &description);

// internKey as the root of a derivation tree, decimated at the cache's
// threshold. Frontiers are looked up on these, so that a key with very many
// rule choices is derived over a spread of them.
InternedKey internRootKey(DerivationCache::Access &derivation, Operation *op,
                          const GrammarDescription &description);

// The key's base string.
CanonicalString getBaseString(DerivationCache::Access &derivation, KeyId key);

// The key's base derivation: its base step alone, which witnesses the base
// string. A key's first step is its base step.
Derivation getBaseDerivation(KeyId key);

// The key's frontier, valid once the access is released (see
// ParetoDerivationEngine::set). Fails, after the engine's diagnostic at `op`.
FailureOr<ArrayRef<ParetoEntry>>
lookupFrontier(DerivationCache::Access &derivation, Operation *op, KeyId key);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_CACHE_H
