#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSESTIMATES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSESTIMATES_H

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsCharges.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
// - Links. Each share is timed on the link its group is assumed to get: the
//   parent's mesh digit for a group the draft kept (Draft::hints), else the
//   median link.
// - Gain. Adding a digit changes the ops that read its axis. Their kernel
//   time saved counts only on the parent's critical steps, and the
//   communication they add counts on every step, each event timed alone (no
//   pipelining hides any of it).
// - Units under UnitPlans::Guide. A derivation unit is read from the charge
//   store (LnsCharges.h) at the plan's first-fit binding: its kernel, and each
//   mask digit's charge on the link of the group bound to that digit's mesh
//   digit, or on the mesh digit's own link when no group is. A unit the store
//   finds unreadable before or after the addition contributes nothing, as
//   every unit does under UnitEstimates::None: the rollout judges it.
// - Units under UnitPlans::Fixed or Sparse. A derivation unit is read through
//   the median part cache as any kernel is: under Sparse, the median query's
//   archive answers each mask it meets once, its first answer computed on a
//   miss, and the part cache keeps it per placement.
// - Unpriceable. An op whose part can't be priced (a rejected kernel, a unit
//   its fixed plan refuses or whose read fails, an unplannable
//   collective) makes the gain -inf, so a repair never picks it, without
//   blocking the rest of the draft.
//
// The median part cache is the only memo of parts: a part per op and
// placement is already its entry, and turning one into nanoseconds costs about
// as much as hashing a key would. Units under the guide have a memo of their
// own, UnitChargeCache, which holds link-free charges rather than seconds.
namespace mlir::enzyme::distributed::lns {

// How many gains the estimators computed, and how many of those were
// unpriceable (-inf).
struct EstimateCounts {
  unsigned gains = 0;
  unsigned unpriceable = 0;
};

// How the gain estimate prices derivation units under UnitPlans::Guide.
enum class UnitEstimates {
  // From the charge store, at the plan's first-fit binding and the links its
  // groups are assumed to get.
  Charges,
  // Not at all: a unit contributes nothing to a gain.
  None,
};

// "charges" or "none"; nullopt for any other text.
std::optional<UnitEstimates> parseUnitEstimates(llvm::StringRef text);

// Each derivation unit's charges (ChargeStore::read) per placement of its key
// axes (OpAxes::kernels), for the life of one search or print.
//
// A unit's contract is read from its slots alone, which are a function of the
// placement of its key axes (the part cache's key rule), so an entry is exact.
// A miss reads the contract as KernelCostQuery::priceUnit does, refines it to a
// flat-plan unit and reads that from the store. The store's answer is stored,
// an unreadable unit's included; a read that fails is not. In on mode, in
// builds with assertions, a miss reads a view holding only the kernel's key
// axes. Under PartCacheMode::Check every hit is also read fresh and compared
// field by field; under PartCacheMode::Off nothing is stored.
class UnitChargeCache {
public:
  // `prepared`, `program` and `axes` must outlive the cache.
  UnitChargeCache(const PreparedProgram &prepared, const DigitProgram &program,
                  const OpAxes &axes, PartCacheMode mode);

  // The charges of unit kernel `index` at `placement`, read through `store`.
  // `view` gives the leaf bindings and is called only on a miss, in off mode
  // and for check mode's fresh read. Points to none when the store finds the
  // unit unreadable (ChargeStore::read). Null when the unit can't be read,
  // with its errors emitted: its slots or contract can't be read,
  // getFlatPlanUnit refuses the contract, or the store can't read the unit.
  // Fails, emitting nothing, only on a check-mode difference, which
  // checkFailure() then names. The result lives as long as the cache, or, in
  // off mode, until the next read.
  FailureOr<const std::optional<UnitCharges> *>
  read(size_t index, const Placement &placement, ChargeStore &store,
       PartCache::ViewGetter view);

  // Reads answered from the cache.
  uint64_t getHits() const { return hits; }
  // Answers stored, one per unit and placement the store has read, an
  // unreadable unit's included.
  uint64_t getEntries() const {
    uint64_t stored = 0;
    for (const auto &unitEntries : entries)
      stored += unitEntries.size();
    return stored;
  }
  // Why the last read failed, when a check-mode hit differed from its fresh
  // read.
  const std::optional<std::string> &checkFailure() const {
    return lastCheckFailure;
  }

private:
  const PreparedProgram &prepared;
  const DigitProgram &program;
  const OpAxes &axes;
  PartCacheMode mode;
  // Per PreparedProgram kernel; empty for a kernel that isn't a unit. A
  // std::map, so stored charges never move.
  std::vector<std::map<PlacementKey, std::optional<UnitCharges>>> entries;
  // The last off-mode read.
  std::optional<UnitCharges> scratch;
  uint64_t hits = 0;
  std::optional<std::string> lastCheckFailure;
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
  // How the search prices units: under UnitPlans::Fixed or Sparse a unit is
  // read through `median`, under UnitPlans::Guide through `unitCharges`, or
  // not at all without one.
  UnitPlans units;
  // Where every gain computed (GainEstimator::terms) is counted; null counts
  // nothing.
  EstimateCounts *counts = nullptr;
  // Under UnitPlans::Guide with UnitEstimates::Charges, the store units are
  // read from and the memo of its reads; both null otherwise, and then a
  // unit contributes nothing.
  ChargeStore *charges = nullptr;
  UnitChargeCache *unitCharges = nullptr;
};

// One op's estimated time per occurrence, in nanoseconds.
struct OpEstimate {
  // The kernel's time; a fixed or sparse plan's non-relayout terms, a guide
  // unit's charge-store kernel. 0 for an edge.
  double kernel;
  // The communication events the op's part expands to (an edge's steps, a
  // fixed or sparse plan's relayout terms' steps), each timed alone; a guide
  // unit's charges (ChargeStore::exposed).
  double exposed;
  // False for a guide unit the charge store finds unreadable, which has no
  // estimate and so no part in a gain.
  bool known = true;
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
// Failure means only a part-cache=check difference, in the median part cache
// or the unit charge cache, which checkFailure() then names; nothing is
// emitted. Read errors are collected, and make an op unpriceable.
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

  // The link the estimate assumes for the draft's group `group`: its hint's
  // link, or the median link for a group without one.
  Link linkOf(unsigned group) const;

  const Draft &getDraft() const { return draft; }
  // Why the last failed estimate failed.
  const std::optional<std::string> &checkFailure() const {
    if (sources.unitCharges && sources.unitCharges->checkFailure())
      return sources.unitCharges->checkFailure();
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
  // A derivation unit's estimate. Under UnitPlans::Fixed or Sparse it is read
  // as any kernel is, its terms and relayouts summed. Under UnitPlans::Guide
  // it is read from the charge store (guideUnitEstimate), or is {0, 0}
  // without one: reading it through the median part cache would build a mask
  // frontier per hypothetical mask.
  FailureOr<Estimate> unitEstimate(size_t index, PlanRead &read);
  // The charge store's kernel and exposed time of the unit at the plan's
  // first-fit binding, each mask digit on meshDigitLink.
  FailureOr<Estimate> guideUnitEstimate(size_t index, PlanRead &read);
  FailureOr<Estimate> edgeEstimate(size_t index, PlanRead &read);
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
  // The link assumed for mesh digit `meshDigit` under `binding`: linkOf the
  // group bound to it, else the mesh digit's own link.
  Link meshDigitLink(unsigned meshDigit,
                     llvm::ArrayRef<unsigned> binding) const;
  // How many of kernel `index`'s steps are critical.
  unsigned criticalCount(size_t index) const;

  EstimateSources sources;
  Draft draft;
  llvm::SmallVector<bool> criticalSteps;
  // medianRoundLatency of the machine; 0 on a mesh without mesh digits, which
  // has no communication.
  double roundLatency;
  // The machine's median link, which linkOf gives every group without a hint;
  // none on a mesh without mesh digits. Kept since the machine is fixed for
  // the estimator's life and its median takes two sorts.
  std::optional<Link> machineMedianLink;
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
