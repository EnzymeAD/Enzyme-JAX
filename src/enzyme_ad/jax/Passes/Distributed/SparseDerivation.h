#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H

#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"

#include <map>
#include <memory>
#include <string>

namespace mlir::enzyme::distributed::lns {

// Sparse derivation of unit plans: a plan for a derivation unit at a mask and
// a byte budget, searched over segment plans (SegmentPlan.h) of a few
// skeletons, with joint layouts chosen one mask digit at a time by min-sum
// over estimate tables and priced exactly only when an estimate says a plan
// may beat the incumbent.
//
// The first answer for a unit:
// 1. Skeletons (derivations read as segments) are the same set of seeds for
//    every kind of operator:
//    - the base step;
//    - the witness derivation of each frontier string of the unit's key that
//      dominates the contract's string (the strings choosePlan tries);
//    - every choice of every rule of the key with every child at its base
//      step, which reaches the break variants no frontier string shows.
// 2. They are ranked without pricing anything: by the estimate of the
//    contract projection, then the best few by the estimate of their default
//    plan.
// 3. On each of the first few that have a default plan (the contract
//    projection, repaired to fit the budget, then each mask digit placed by
//    min-sum), that plan is priced and descended: per mask digit, then per two
//    mask digits of one physical axis, the labels of that digit in every
//    segment are re-chosen by min-sum, priced, and kept when cheaper.
// 4. The cheapest descended plan is the answer, memoized per canonical mask
//    key (maskKey) and budget.
//
// Estimates (SegmentPricer) aren't proven lower bounds. Where one isn't, the
// early stop that skips pricing a winner whose estimate doesn't beat the
// incumbent can miss a cheaper plan. The work counters record how often that
// stop fires and how many bound violations are met.

// The search's limits. These defaults are untuned.
struct DeriverOptions {
  // Rule-choice seeds per unit shape.
  size_t skeletonCap = 256;
  // Skeletons ranked again by the estimate of their default plan.
  size_t rankRefine = 8;
  // Skeletons a first answer descends: the first ranked ones with a default
  // plan within the budget.
  size_t firstSkeletons = 3;
  // Single-digit sweeps of descend while one improves.
  unsigned sweeps = 2;
  // Min-sum rounds per digit solve while the winner meets unknown atoms.
  unsigned repriceRounds = 4;
  // Entries of the largest intermediate min-sum table (minSum's guard).
  size_t maxTable = 4'000'000;
  // Compare every min-sum below 50,000 labelings with enumeration, failing on
  // a difference.
  bool checkMinSum = false;
  AtomKeyOptions keys;
};

// A unit plan and its exact price.
struct Answer {
  enum class Source { First };
  SegmentPlan plan;
  // Its skeleton, as an index into the unit shape's skeletons
  // (SparseDeriver::skeleton).
  unsigned skeleton = 0;
  PricedPlan priced;
  Source source = Source::First;
};

// Work done, cumulative over a deriver's life. Ledger misses count
// first-time atoms by type. `termLowerings` includes the all-local probes
// that estimates read.
struct DeriverWork {
  size_t plansPriced = 0;
  size_t termLowerings = 0;
  size_t relayoutForms = 0;
  size_t relayoutSizes = 0;
  size_t tableEntries = 0;
  size_t minSumCalls = 0;
  // Min-sums over the table guard; fallbacks are the single-digit ones solved
  // by coordinate descent instead, the rest are pair solves skipped.
  size_t guardTrips = 0;
  size_t fallbacks = 0;
  // Digit solves stopped because the winner's estimate didn't beat the
  // incumbent's price.
  size_t exactStops = 0;
  size_t estimateViolations = 0;
  // Min-sums compared with enumeration (DeriverOptions::checkMinSum).
  size_t minSumChecks = 0;
  // Seeds that buildSkeleton refused, and frontier witnesses with no
  // step-for-step counterpart on the operator's own key
  // (translateDerivation).
  size_t seedsRefused = 0;
  size_t witnessesUntranslated = 0;

  DeriverWork operator-(const DeriverWork &earlier) const;
};

// What a first answer tried, for reports and checks.
struct FirstAnswerTrace {
  // The unit shape's skeletons in rank order.
  SmallVector<unsigned> ranked;
  // Per descended skeleton, in rank order: its index, its default plan's
  // price (none when it has no default plan within the budget), and the
  // price descend reached from it.
  struct Tried {
    unsigned skeleton;
    std::optional<double> defaultPrice, descendedPrice;
  };
  SmallVector<Tried> tried;
  // Whether the answer came from the mask-key memo.
  bool memoized = false;
};

// Searches unit plans at one cost setup and link setting (the query's), with
// one atom ledger shared by every unit it is asked about. Skeletons are kept
// per unit shape (operator key, mesh, mask digits and frozen batch), so
// masks of one shape share them, and the pricer's per-skeleton state.
//
// Not thread-safe. Takes the context's DerivationCache, so callers must not
// hold it.
class SparseDeriver {
public:
  SparseDeriver(KernelCostQuery &query, DeriverOptions options = {});
  ~SparseDeriver();

  // The cheapest descended default plan over the first ranked skeletons that
  // have one (DeriverOptions::firstSkeletons), or none when no skeleton has a
  // plan within `budget`. Memoized per mask key and budget: a unit whose mask
  // is another's up to same-axis or equal-link swaps gets that unit's answer
  // with its mask digits mapped over, pricing nothing; on a mesh whose term
  // keys are positional (AtomLedger::termKeysCanonical), only an identical
  // mask does. Fails, with errors emitted, when an atom can't be priced, a
  // check fails, or the segment-plan path refuses every skeleton of the unit
  // (a boundary cut it doesn't implement).
  FailureOr<std::optional<Answer>>
  firstAnswer(const DerivationUnit &unit, const PathBudget &budget,
              FirstAnswerTrace *trace = nullptr);

  // `start` improved per mask digit and per two mask digits of one physical
  // axis (see the file comment). Never dearer than `start`.
  FailureOr<Answer> descend(const DerivationUnit &unit, Answer start,
                            const PathBudget &budget);

  // The skeleton's plan built from the contract projection, repaired to fit
  // `budget`, then placed digit by digit; none when no repair fits.
  FailureOr<std::optional<SegmentPlan>> defaultPlan(const DerivationUnit &unit,
                                                    unsigned skeleton,
                                                    const PathBudget &budget);

  // The unit's skeletons in rank order (see the file comment). The ranking
  // reads default plans, so it depends on `budget`.
  FailureOr<SmallVector<unsigned>> ranked(const DerivationUnit &unit,
                                          const PathBudget &budget);

  // Skeleton `index` of the unit's shape, which ranked() has seeded.
  const Skeleton &skeleton(const DerivationUnit &unit, unsigned index);

  // The canonical key memoized answers are found under.
  MaskKey maskKeyOf(const DerivationUnit &unit);

  AtomLedger &ledger() { return *atomLedger; }
  SegmentPricer &pricer() { return *segmentPricer; }
  DeriverWork work() const;

private:
  struct Shape;
  class Search;

  // The unit's shape, its seeds added for the unit's mask.
  FailureOr<Shape *> shapeOf(const DerivationUnit &unit);

  KernelCostQuery &query;
  DeriverOptions options;
  std::unique_ptr<AtomLedger> atomLedger;
  std::unique_ptr<SegmentPricer> segmentPricer;
  std::map<std::string, std::unique_ptr<Shape>> shapes;
  // Per mask key and budget, the answer with its layouts in the key's slot
  // order; none for a refusal.
  std::map<std::tuple<MaskKey, std::optional<int64_t>, std::optional<size_t>>,
           std::optional<Answer>>
      answers;
  // Counters of the deriver's own; the rest come from the pricer and ledger.
  DeriverWork own;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H
