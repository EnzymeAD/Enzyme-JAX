#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLORE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLORE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Proposals.h"

#include <functional>
#include <unordered_map>
#include <vector>

namespace mlir::enzyme::distributed {

// Explore: for a key (a non-batched sub-problem with its end layouts), a few
// complete plans, each priced exactly at the key's sampled bindings and
// summarised so that it can be priced at any binding.
//
// A plan is one way to derive the key: its base step, or a rule step with the
// layouts around its relayout, whose other occurrences are child keys, each
// with its own frontier. The key's frontier holds the plans that win at some
// sample, filled with plans that are close to the best.

// A collective of a plan, as the collective memo prices it: an identity-free
// mask, the mesh digit of the summary's key that each of its digits is, and
// the per-device payload.
struct SummaryCollective {
  Mask mask;
  SmallVector<size_t> meshDigits;
  int64_t payloadBytes;
  // The batch elements per device the payload is repeated over, relative to the
  // batch of the summary's own key: the product of the local batches of the
  // child occurrences the collective was composed through. Priced at the
  // requested batch times this.
  int64_t batch = 1;
};

// What a plan costs at any binding of its key's mesh digits: kernels (which do
// not depend on the binding) and the collectives its relayouts need.
struct Summary {
  Cost kernels = 0;
  SmallVector<SummaryCollective> collectives;
};

// The frontier plan a plan uses for one occurrence of its step.
struct ChildPlan {
  // The occurrence's index in the step.
  unsigned occurrence;
  ExploreKey key;
  // Into the frontier of `key`.
  unsigned index;
  // The plan's mesh digit that each mesh digit of `key` is.
  SmallVector<size_t> parentDigit;
  // The batch elements each device holds for the occurrence, per batch element
  // of the plan's key: the occurrence's batch digits over the mesh digits that
  // hold them. The child key is batch-free, so its plans are priced at this
  // times the plan's batch.
  int64_t batch = 1;
};

// One way to derive a key.
struct FramePlan {
  // The key's base step or one of its rule steps.
  StepRef step;
  // A rule step's break: the layouts around its one relayout.
  SmallVector<BreakPair> breaks;
  // A rule step's other occurrences, in occurrence order.
  SmallVector<ChildPlan, 2> children;
  // The base step's kernel latency, in ns.
  Cost kernel = 0;
  // The break's collective, unless it moves nothing.
  std::optional<SummaryCollective> relayout;
};

struct FrontierEntry {
  FramePlan plan;
  Summary summary;
  // The mean, over the key's samples, of the plan's price over the best price
  // any plan of the key had at that sample.
  double score;
};

// At most `ExploreOptions::frontierSize` entries, ordered by their score. The
// samples are the key's bindings at each of its volume classes.
using ExploreFrontier = std::vector<FrontierEntry>;

// U: the price in ns of `summary` with its key's mesh digits on the physical
// axes `binding` gives, at `volume`: the kernels scaled by its batch and every
// collective priced at it. Infinite when a collective cannot be planned.
double priceSummary(const Summary &summary, const SurrogateTarget &target,
                    const MeshBinding &binding, Volume volume = {});

struct ExploreOptions {
  // Applications, break layouts and the policies that propose them.
  ProposalOptions proposals;
  // K: the most plans a frontier keeps.
  unsigned frontierSize = 4;
  // A plan within this multiple of the cheapest mean may fill the frontier.
  double band = 1.5;
};

// The registered `all` charges, class-patterns masks and greedy
// placement. The other options keep their declared defaults.
ExploreOptions defaultExploreOptions();

// The price of a key's base term at an assignment, in ns; fails with its own
// diagnostic.
using TermPrice = std::function<FailureOr<double>(
    DerivationCache::Access &, KeyId, const TermAssignment &, Location)>;

// What explore prices against.
struct ExploreTarget {
  SurrogateTarget collectives;
  // The physical mesh that kernel assignments name.
  FlatSymbolRefAttr mesh;
  TermPrice priceTerm;
  // Prices a key's base term with every mesh digit local, for the charge
  // frontiers that order applications.
  Pricer chargePricer;
};

// The explored frontiers of the keys of one target, memoised on the canonical
// explore key. Each call works under the caller's access to the derivation
// cache, whose expander the keys belong to, so a cache can outlive any one
// access. A key that reaches itself is a fatal error.
//
// Frontiers hold only the plans they keep: the alternatives a key tried are
// not stored.
class ExploreCache {
public:
  ExploreCache(ExploreTarget target, ExploreOptions options);

  const ExploreTarget &getTarget() const { return target; }

  // How many keys the cache holds frontiers for, those of child keys included.
  size_t numKeys() const { return memo.size(); }

  // The frontier of `key`, whose ends must be admitted by some derivation
  // (Legality) and which is in canonical form (canonicalExploreKey), so the
  // frontier's mesh digits are the key's. Fails, with a diagnostic at `loc`,
  // when a base term of this key or of a child cannot be priced, or legality
  // fails for a child key. References stay valid for the life of the cache.
  FailureOr<const ExploreFrontier *>
  explore(DerivationCache::Access &derivation, const ExploreKey &key,
          Location loc);

  // Checks U at every sample of every explored key's plans, and at `batch`
  // when it is above 1, against the plan priced part by part: the base kernel,
  // the relayout and each child plan at the binding translated into the child's
  // mesh digits. Emits an error at `loc` for the first plan that differs, and
  // returns how many (plan, sample) pairs were checked.
  FailureOr<size_t> checkU(Location loc, int64_t batch = 1);

  // Checks that `price`, U of plan `index` of `key`'s explored frontier at
  // `binding` and `volume`, equals the plan priced part by part there. Emits an
  // error at `loc` when it differs. Any binding and volume are accepted, not
  // only the key's samples.
  LogicalResult checkEntryPrice(const ExploreKey &key, size_t index,
                                const MeshBinding &binding, Volume volume,
                                double price, Location loc) const;

private:
  struct KeyHash {
    size_t operator()(const ExploreKey &key) const { return hash_value(key); }
  };

  // A plan with its price at each of its key's volume samples.
  struct PricedPlan {
    FramePlan plan;
    SmallVector<double> prices;
  };

  // The plan's price at `binding`, which gives the mesh digits of the plan's
  // key, and `volume`, summed part by part: its kernel, its relayout, and each
  // child plan at the binding translated into the child's mesh digits.
  double partsPrice(const FramePlan &plan, const MeshBinding &binding,
                    Volume volume) const;

  // The plan's summary: its own parts and those of its child plans, with the
  // children's mesh digits renamed to the plan's.
  Summary summaryOf(const FramePlan &plan) const;

  FailureOr<const ExploreFrontier *> build(DerivationCache::Access &derivation,
                                           const ExploreKey &key, Location loc);

  // Appends the plans that `candidate`, a break of one of `key`'s
  // applications, gives: one for every combination of the frontier plans of
  // its occurrences' keys. Appends nothing, and succeeds, when the candidate
  // cannot be carried out: a layout one of the child keys cannot describe or
  // that no derivation of it admits, or a child with no plan.
  LogicalResult expandCandidate(DerivationCache::Access &derivation,
                                const ExploreKey &key,
                                ArrayRef<VolumeSample> samples,
                                const ApplicationSlots &slots,
                                const Candidate &candidate,
                                std::vector<PricedPlan> &plans, Location loc);

  ExploreTarget target;
  ExploreOptions options;
  std::unordered_map<ExploreKey, ExploreFrontier, KeyHash> memo;
  // The volume classes each explored key was sampled at.
  std::unordered_map<ExploreKey, SmallVector<Volume>, KeyHash> volumes;
  // The keys being explored, innermost last.
  SmallVector<ExploreKey> exploring;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLORE_H
