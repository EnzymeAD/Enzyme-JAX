#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <typeinfo>

namespace mlir::enzyme::distributed {

// Charge frontiers estimate what holding a mesh digit at the ends of a key
// costs the key's operator, with no mesh and no mask: a few summaries per key,
// each a way to derive the operator with every mesh digit local (its local
// cost) and, per end sub-digit, the moves holding that sub-digit would force
// on that derivation. A consumer prices a move and takes the cheapest summary
// for the digits it holds (estimate()).
//
// Frontiers are built exhaustively over the key's applications and, in the
// default recursive depth, over every choice of a frontier summary for each of
// an application's occurrences. A population policy then reduces the
// candidates to at most `size` summaries, at every key, so what a policy loses
// compounds up the recursion.

// A count of moves: an integer from a derivation, fractional once summaries
// are merged, or kUnshardable (infinite) when the derivation cannot hold the
// sub-digit at all.
using MoveCount = double;
inline constexpr MoveCount kUnshardable = INFINITY;

using Cost = double;

// The cost of the key's base term with every mesh digit local.
using Pricer = std::function<Cost(KeyId)>;

// One way to derive a key, and what it charges.
struct ChargeSummary {
  Cost local;
  // Aligned with ChargeFrontier::inputs and ::outputs.
  SmallVector<MoveCount> input, output;
  // The steps this summary stands for and their weights: one step unless the
  // summary merges several, and the base step may be one of them.
  SmallVector<std::pair<StepRef, double>> origin;
};

struct ChargeFrontier {
  // The end sub-digits the summaries' entries are aligned with: the rows
  // and columns of the key's event table, except the none row and column.
  SmallVector<SubDigit> inputs, outputs;
  // The least local cost over all candidates, exact whatever the policy
  // dropped.
  Cost bestLocal = 0;
  // At most the requested size.
  SmallVector<ChargeSummary> summaries;
};

// How candidates become a frontier: evict, merge, or both. Policies are
// registered by name.
class FrontierPolicy {
public:
  virtual ~FrontierPolicy() = default;
  virtual StringRef name() const = 0;
  // At most `size` summaries standing for `candidates`, which are not empty.
  virtual SmallVector<ChargeSummary>
  reduce(SmallVector<ChargeSummary> candidates, unsigned size) const = 0;
};

// The policy registered under `name`, or null.
const FrontierPolicy *lookupFrontierPolicy(StringRef name);
// The registered names, in registration order.
SmallVector<StringRef> frontierPolicyNames();

// How far below a key's applications the entries recurse.
enum class ChargeDepth {
  // Every application's occurrence chooses among its key's frontier summaries.
  Recursive,
  // An occurrence that uses a sub-digit charges one move for it, and the key's
  // candidates are one per application.
  Root,
};

// The count pricer: every key that is not a relayout costs 1. It reads
// `expander`, so it is usable while the caller's access to the derivation
// cache is held.
Pricer countPricer(BottomUpExpander &expander);

// The summary's local cost plus `movePrice` for every move its entries count
// at the held sub-digits. A held sub-digit the frontier has no entry for is
// unshardable, which makes the estimate infinite.
Cost estimate(const ChargeFrontier &frontier, const ChargeSummary &summary,
              ArrayRef<SubDigit> heldInputs, ArrayRef<SubDigit> heldOutputs,
              Cost movePrice);

// The least estimate over the frontier's summaries.
Cost estimate(const ChargeFrontier &frontier, ArrayRef<SubDigit> heldInputs,
              ArrayRef<SubDigit> heldOutputs, Cost movePrice);

// The charge frontiers of the keys of one expander, built on first use and
// memoised on (key, depth, policy, size).
//
// Callers pass their access to the derivation cache. The memo does not key on
// the Pricer, so every call for the life of the cache must pass the same one.
// The pricer is identified by the type of its callable (each lambda has its
// own), and a call with a different one is a fatal error.
class ChargeCache {
public:
  explicit ChargeCache(StructureCache &structures) : structures(structures) {}

  // The frontier of `key` at most `size` summaries long. References stay valid
  // for the life of the cache. The key's kind must be a registered grammar
  // kind; a key that reaches itself is a fatal error.
  const ChargeFrontier &frontier(DerivationCache::Access &derivation, KeyId key,
                                 ChargeDepth depth,
                                 const FrontierPolicy &policy, unsigned size,
                                 const Pricer &pricer);

  // The candidates the frontier of `key` was reduced from: the base step's
  // first, then for each application in step order, one per choice of a
  // summary for each of its non-relayout occurrences (one choice each at the
  // root depth). Each has a single origin step.
  ArrayRef<ChargeSummary> candidates(DerivationCache::Access &derivation,
                                     KeyId key, ChargeDepth depth,
                                     const FrontierPolicy &policy,
                                     unsigned size, const Pricer &pricer);

  // The key's applications (rule steps) with the least estimate over their
  // own candidates at the held sub-digits, ascending; ties in step order.
  SmallVector<std::pair<StepRef, Cost>>
  orderApplications(DerivationCache::Access &derivation, KeyId key,
                    ChargeDepth depth, const FrontierPolicy &policy,
                    unsigned size, const Pricer &pricer,
                    ArrayRef<SubDigit> heldInputs,
                    ArrayRef<SubDigit> heldOutputs, Cost movePrice);

private:
  struct Entry {
    ChargeFrontier frontier;
    SmallVector<ChargeSummary> candidates;
  };
  using MemoKey = std::tuple<KeyId, ChargeDepth, std::string, unsigned>;

  const Entry &entry(DerivationCache::Access &derivation, KeyId key,
                     ChargeDepth depth, const FrontierPolicy &policy,
                     unsigned size, const Pricer &pricer);
  Entry build(DerivationCache::Access &derivation, KeyId key, ChargeDepth depth,
              const FrontierPolicy &policy, unsigned size,
              const Pricer &pricer);

  StructureCache &structures;
  // The callable type of the pricer of the first call, null before it.
  const std::type_info *pricerType = nullptr;
  std::map<MemoKey, Entry> memo;
  // The keys whose frontiers are being built, innermost last.
  SmallVector<KeyId> charging;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
ChargeCache &getChargeCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
