#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LEGALITY_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LEGALITY_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/ExploreKey.h"

#include <map>
#include <optional>

namespace mlir::enzyme::distributed {

// Whether some derivation of a key admits a pair of end layouts.
//
// The layouts are compared as strings (see endsString), and a derivation admits
// them when its string dominates theirs.
//
// The strings come from an engine with no cap on its sets, so the table holds
// every non-dominated string of every derivation of the key, built bottom-up
// over all of its applications. Propagation's engine keeps at most
// ParetoOptions::maxSetSize strings per key, which can reject layouts that a
// dropped string would admit.
//
// Answers are memoised per key and canonical pair. Like the structure memo it
// lives on the DistributedDialect and works under the derivation cache's
// access, whose expander it derives over.
class Legality {
public:
  // Whether some derivation of `key` admits `in` and `out`. Mesh digits
  // holding nothing at either end are irrelevant and may be omitted or
  // included. Fails, with the engine's diagnostic at `loc`, when the key does
  // not derive.
  FailureOr<bool> admits(DerivationCache::Access &derivation, KeyId key,
                         const EndLayout &in, const EndLayout &out,
                         Location loc);

  // The strings of `key`'s table, best first. Fails like `admits`.
  FailureOr<ArrayRef<ParetoEntry>> table(DerivationCache::Access &derivation,
                                         KeyId key, Location loc);

private:
  // The ends in canonical form: one entry per mesh digit holding something,
  // sorted.
  using Ends =
      SmallVector<std::pair<std::optional<SubDigit>, std::optional<SubDigit>>>;

  ParetoDerivationEngine &engineOver(DerivationCache::Access &derivation);

  std::optional<ParetoDerivationEngine> engine;
  std::map<std::pair<KeyId, Ends>, bool> memo;
};

// The string of the ends `in` and `out` on the key axes `labels` (ascending)
// of extents `axisExtents`: see Legality. Nullopt when no string can stand
// for them: a mesh digit holding two sub-digits of one axis, or two mesh
// digits holding the same stretch of one.
std::optional<CanonicalString>
endsString(ArrayRef<CanonicalString::Label> labels,
           ArrayRef<int64_t> axisExtents, const EndLayout &in,
           const EndLayout &out);

// The Legality of the DistributedDialect, which must be loaded in `context`.
Legality &getLegality(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LEGALITY_H
