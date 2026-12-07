#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSESTIMATES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSESTIMATES_H

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

// The plan search's estimate of what sharding one more digit of a draft gains,
// with no rollout, for the repairs to choose digits and groups by.
//
// - Reads. A plan's ops are read at its first-fit binding through the median
//   part cache, the cache the plan's assignment reads at. With every physical
//   axis at the median link the binding changes no step's price; it only names
//   the groups each communication step's shares go to.
// - Links. Each share is timed on the link GainLinks picks for it: under
//   Hinted and Median the link its group is assumed to get, the parent's mesh
//   digit for a group the draft kept (Draft::hints), else the median link;
//   under Optimistic the fastest mesh digit's; under Random a fresh draw.
// - Pieces. Under every GainLinks mode but Median, a term kernel or a unit's
//   kind term whose term communicates (KernelCost::pieces,
//   CostCache::UnitEntry::Term::pieces) is split as the rollout runs it: its
//   runs are kernel time, and its collectives and communication ops are
//   communication, timed per share as an edge's steps are. Its whole price as
//   kernel time would read its communication at the median link, which on a
//   multi-node mesh is the slow one, and would count it only on critical steps.
// - Gain. Adding a digit changes the ops that read its axis. Their kernel
//   time saved counts only on the parent's critical steps, and the
//   communication they add counts on every step, each event timed alone (no
//   pipelining hides any of it).
// - Units. A derivation unit is read through the median part cache as any
//   kernel is: under UnitPlans::Sparse, the median query's archive answers
//   each mask it meets once, its first answer computed on a miss, and the part
//   cache keeps it per placement.
// - Unpriceable. An op whose part can't be priced (a rejected kernel, a unit
//   its fixed plan refuses or whose read fails, an unplannable
//   collective) makes the gain -inf, so a repair never picks it, without
//   blocking the rest of the draft.
//
// The median part cache is the only memo of parts: a part per op and
// placement is already its entry, and turning one into nanoseconds costs about
// as much as hashing a key would.
namespace mlir::enzyme::distributed::lns {

// How the gain estimate times the communication a digit adds (the search's
// `gain-links`).
enum class GainLinks {
  // Each share on its group's assumed link, as under Hinted. A communicating
  // term is not split: its whole price, which reads its communication at the
  // median link, counts as kernel time.
  Median,
  // Each share on its group's assumed link, with communicating terms split
  // into their pieces.
  Hinted,
  // Each share on the fastest mesh digit's link, pieces split.
  Optimistic,
  // Each share on the link of a mesh digit drawn uniformly, independently per
  // share and estimate, pieces split. The draft's estimate and a candidate's
  // draw apart, so communication the digit leaves unchanged need not cancel
  // in the gain.
  Random,
};

// "median", "hinted", "optimistic" or "random"; nullopt for any other text.
std::optional<GainLinks> parseGainLinks(llvm::StringRef text);
// The option text of `links`, as parseGainLinks reads it.
llvm::StringRef gainLinksName(GainLinks links);

// How many gains the estimators computed, and how many of those were
// unpriceable (-inf).
struct EstimateCounts {
  unsigned gains = 0;
  unsigned unpriceable = 0;
};

// What an estimate reads, all alive for as long as the estimators reading it.
struct EstimateSources {
  const DigitProgram &program;
  const ProgramOrder &order;
  const Machine &machine;
  // The ops' key axes and steps; those of `prepared`.
  const OpAxes &axes;
  // The program `median` reads, at the median link (preparedAtMedianLink).
  const PreparedProgram &prepared;
  PartCache &median;
  // The factors leaf bindings are written with.
  LeafFactors &factors;
  // Where every gain computed (GainEstimator::terms) is counted; null counts
  // nothing.
  EstimateCounts *counts = nullptr;
  GainLinks links = GainLinks::Hinted;
  // The generator GainLinks::Random draws mesh digits from; set exactly under
  // it. Its own stream, so that the draws leave the search's other choices
  // as they would be under another mode.
  std::mt19937 *linkDraws = nullptr;
};

// One op's estimated time per occurrence, in nanoseconds.
struct OpEstimate {
  // The kernel's time: its price, or the runs of a term kernel whose term
  // communicates; for a unit, its kind terms', likewise. 0 for an edge.
  double kernel;
  // The communication events the op's part expands to, each timed alone: an
  // edge's steps, a unit's relayout terms' steps, and the collectives and
  // communication ops of a communicating term kernel or kind term.
  double exposed;
};

// The parts of one gain.
struct GainTerms {
  // Kernel time saved on the parent's critical steps.
  double saved = 0;
  // Communication time added on every step.
  double added = 0;
  // False when an op the digit touches can't be priced before or after.
  bool priceable = true;

  // saved - added, or -inf when unpriceable.
  double gain() const {
    return priceable ? saved - added : -std::numeric_limits<double>::infinity();
  }
};

// The gain of adding one digit to one group of a draft.
//
// Failure means only a part-cache=check difference in the median part cache,
// which checkFailure() then names; nothing is emitted. Read errors are
// collected, and make an op unpriceable.
class GainEstimator {
public:
  // `criticalSteps` holds one entry per ProgramOrder step
  // (Heuristics::criticalSteps), or is empty when the parent has no feasible
  // record, and then every step counts as critical. `draft.plan` must be
  // legal.
  GainEstimator(const EstimateSources &sources, Draft draft,
                llvm::ArrayRef<bool> criticalSteps);
  GainEstimator(GainEstimator &&) = default;
  ~GainEstimator();

  // The terms of adding `digit` to `group`, one of
  // legalGroups(program, draft.plan, digit), `draft.plan.groups.size()` for a
  // new group. Each call is counted in `sources.counts`. Over the ops reading
  // the digit's axis, with o's estimate before (the draft's, read once per
  // estimator) and after the addition:
  //  - saved: for each kernel o, (before.kernel - after.kernel) times o's
  //    critical steps;
  //  - added: for each kernel and edge o, (after.exposed - before.exposed)
  //    times o's steps.
  FailureOr<GainTerms> terms(Digit digit, unsigned group);
  // terms(digit, group).gain().
  FailureOr<double> gain(Digit digit, unsigned group);
  // (gain, group) for each of `groups`, gain falling, then group rising.
  FailureOr<llvm::SmallVector<std::pair<double, unsigned>>>
  bestGroups(Digit digit, llvm::ArrayRef<unsigned> groups);

  // The link a share of the draft's group `group` is timed on (GainLinks):
  // under Median and Hinted its hint's link, or the median link for a group
  // without one; under Optimistic the fastest mesh digit's; under Random a
  // fresh draw on each call.
  Link linkOf(unsigned group) const;

  const Draft &getDraft() const { return draft; }
  // Why the last failed estimate failed.
  const std::optional<std::string> &checkFailure() const {
    return sources.median.checkFailure();
  }

private:
  // A plan's reads: its first-fit binding, its placement, and its leaf view,
  // built on the first read that needs it.
  struct PlanRead;
  // An op's estimate; none when it can't be priced.
  using Estimate = std::optional<OpEstimate>;

  // terms() without counting it.
  FailureOr<GainTerms> uncountedTerms(Digit digit, unsigned group);
  FailureOr<Estimate> kernelEstimate(size_t index, PlanRead &read);
  // A derivation unit's estimate: read as any kernel is, its terms and
  // relayouts summed.
  FailureOr<Estimate> unitEstimate(size_t index, PlanRead &read);
  FailureOr<Estimate> edgeEstimate(size_t index, PlanRead &read);
  // Whether a communicating term is split into its pieces: every mode but
  // GainLinks::Median.
  bool splitsPieces() const { return sources.links != GainLinks::Median; }
  // `cut`'s runs as kernel time and its collectives' and communication ops'
  // steps under `binding` as exposed time (chainSeconds).
  OpEstimate piecesEstimate(const CostCache::UnitEntry::Cut &cut,
                            llvm::ArrayRef<unsigned> binding) const;
  // The draft's estimate of an op, read once.
  FailureOr<Estimate> kernelBefore(size_t index);
  FailureOr<Estimate> edgeBefore(size_t index);

  // The events of a step chain under `binding`, each timed alone
  // (commSeconds).
  double chainSeconds(const std::vector<PrimitiveStep> &chain,
                      llvm::ArrayRef<unsigned> binding) const;
  // One communication event: its launch, plus any rounds on axes no group
  // holds, plus each group's share on linkOf(group); aloneSeconds when no
  // group is on its mesh digits. On one link class this is aloneSeconds for
  // a step moving on one physical axis; a step moving on several sums its
  // axes' transfers where aloneSeconds takes the longest.
  double commSeconds(const CommEvent &comm,
                     llvm::ArrayRef<unsigned> binding) const;
  // How many of kernel `index`'s steps are critical.
  unsigned criticalCount(size_t index) const;

  EstimateSources sources;
  Draft draft;
  llvm::SmallVector<bool> criticalSteps;
  // medianRoundLatency of the machine.
  double roundLatency;
  // The machine's median link, which linkOf gives every group without a hint.
  // Kept since the machine is fixed for the estimator's life and its median
  // takes two sorts.
  Link machineMedianLink;
  // The link of the mesh digit with the highest bandwidth (ties: the lowest
  // round latency), GainLinks::Optimistic's; the median link without a mesh
  // digit.
  Link fastestLink;
  std::unique_ptr<PlanRead> before;
  // Per kernel and edge, its estimate under the draft once read.
  std::vector<std::optional<Estimate>> kernelsBefore;
  std::vector<std::optional<Estimate>> edgesBefore;
};

// How much one digit prefers its best group.
struct Regret {
  // The best gain less the second best, or less 0 when no other group is
  // priceable; -inf when even the best is unpriceable.
  double gap;
  double best;
  unsigned group;
};

// The regret of `digit` over `groups`, which is not empty.
FailureOr<Regret> regret(GainEstimator &estimator, Digit digit,
                         llvm::ArrayRef<unsigned> groups);

// The estimated gain of each of `placements` (relieve's) on the legal
// `draft`, every step counted: GainEstimator::gain of each placed digit,
// summed, by an estimator over `draft` with the placement's evictions made
// (one estimator shared by the placements that evict nothing). The gain the
// evicted digits gave is not subtracted. Fails only on a part-cache=check
// difference, which `sources` then names, emitting nothing.
FailureOr<llvm::SmallVector<double>>
placementGains(const EstimateSources &sources, const Draft &draft,
               llvm::ArrayRef<MemoryPlacement> placements);

// The unsharded digits of the legal `plan` with no legal group that some
// group of their prime, holding no digit of their axis, could take once the
// axes conflicting with them leave it. Axes in `program.axes` order, primes
// rising.
llvm::SmallVector<Digit> opportunityDigits(const DigitProgram &program,
                                           const Plan &plan);

// What clearing a group for a blocked digit is estimated to be worth.
struct Opportunity {
  // The gain of the digit in the cleared group, less its blockers' net scores.
  double value;
  // The cleared group, of `plan`.
  unsigned group;
  // Its members conflicting with the digit, axes rising.
  llvm::SmallVector<ShardedDigit> blockers;
  // `plan` without the blockers (takeOut), and the digit's group in it: the
  // cleared group, or a new group when the blockers emptied it.
  Draft draft;
  unsigned target;
};

// The opportunity of `digit`, one of opportunityDigits(program, plan), in
// `plan` bound by `binding`. Candidates are the groups of its prime holding no
// digit of its axis; the one cleared has the least summed net score of its
// blockers (`net` holds every sharded digit; ties: the lowest group).
// `criticalSteps` is as GainEstimator's.
FailureOr<Opportunity> opportunityCost(const EstimateSources &sources,
                                       const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding,
                                       llvm::ArrayRef<bool> criticalSteps,
                                       const DigitScores &net, Digit digit);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSESTIMATES_H
