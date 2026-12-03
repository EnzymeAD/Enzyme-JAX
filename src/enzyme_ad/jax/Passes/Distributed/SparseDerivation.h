#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H

#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"

#include <array>
#include <map>
#include <memory>
#include <set>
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
// An archive (SparseArchive) keeps answers per mask key and improves them in
// epochs, from more skeletons, plans of other masks of the same unit shape,
// and moves: one-step edits of a skeleton's derivation, which reach
// derivations deeper than the seeds. Skeletons built from moves are never
// ranked, so first answers search the seeds alone.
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
  // Where the plan was found: `First` for a first answer, otherwise the
  // archive epoch's candidate source (SparseArchive::epoch). Only the heavy
  // arm draws `Random` starts.
  enum class Source {
    First,
    Skeleton,
    Neighbour,
    Move,
    Library,
    Offer,
    Random
  };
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
  // Contracts, once per unit shape and mask key, that can't be read on a key
  // of their own, so their units get no frontier witnesses (frontierSeeds)
  // and are derived from rule seeds alone.
  size_t contractsUnkeyed = 0;
  // Moves of a derivation (one-step edits) that buildSkeleton refused.
  size_t movesRefused = 0;

  DeriverWork operator-(const DeriverWork &earlier) const;
};

// The source's name as reports print it: `first`, `skeleton`, `neighbour`,
// `move`, `library`, `offer` or `random`.
StringRef sourceName(Answer::Source source);

// What a first answer tried, for reports and checks.
struct FirstAnswerTrace {
  // The unit shape's seeds in rank order.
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
  // is another's up to switch-axis or equal-link swaps gets that unit's answer
  // with its mask digits mapped over, pricing nothing. Fails, with errors
  // emitted, when an atom can't be priced, a check fails, or the segment-plan
  // path refuses every skeleton of the unit (see refusal()).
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

  // For a unit whose answer failed: why, when it failed because every
  // skeleton cuts a boundary dimension's contract digits and plan digits in
  // different orders, so segment plans can't express the unit's contract and
  // the unit refuses it. None when the answer failed before every seed of
  // the unit's mask was tried, the unit has a skeleton, or its skeletons are
  // refused for another reason.
  std::optional<std::string> refusal(const DerivationUnit &unit);

  // The unit's seeds in rank order (see the file comment). The ranking
  // reads default plans, so it depends on `budget`.
  FailureOr<SmallVector<unsigned>> ranked(const DerivationUnit &unit,
                                          const PathBudget &budget);

  // Skeleton `index` of the unit's shape, which ranked() has seeded.
  const Skeleton &skeleton(const DerivationUnit &unit, unsigned index);

  // The canonical key memoized answers are found under.
  MaskKey maskKeyOf(const DerivationUnit &unit);

  AtomLedger &ledger() { return *atomLedger; }
  // The query every atom is priced through, at its links.
  const KernelCostQuery &getQuery() const { return query; }
  SegmentPricer &pricer() { return *segmentPricer; }
  DeriverWork work() const;

private:
  friend class SparseArchive;
  struct Shape;
  class Search;

  // The unit's shape, its seeds added for the unit's mask.
  FailureOr<Shape *> shapeOf(const DerivationUnit &unit);
  // The index of the skeleton `choices` spell in `shape`, built and added if
  // new; none when buildSkeleton refuses it (its diagnostics dropped). Only
  // seeds are ranked; other skeletons are reached by moves.
  std::optional<unsigned> addSkeleton(Shape &shape, const DerivationUnit &unit,
                                      ArrayRef<StepChoice> choices, bool seed);
  // The skeletons one move away from skeleton `skeleton` of `shape`, built
  // and added the first time they are asked for.
  ArrayRef<unsigned> movesOf(Shape &shape, const DerivationUnit &unit,
                             unsigned skeleton);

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

// An archived answer. Its layouts follow its mask key's slots (MaskKey), so
// every unit with that key reads it through its own slot order.
struct ArchiveEntry {
  SegmentPlan plan;
  // As Answer::skeleton, in the unit shape every unit of the key shares.
  unsigned skeleton = 0;
  double cost = 0;
  int64_t peakBytes = 0;
  size_t peakReplication = 0;
  Answer::Source source = Answer::Source::First;
  // The epoch that found it; 0 for a first answer.
  unsigned epoch = 0;
};

// What an archive entry is stored under: a mask key and the budget's limits
// (PathBudget::maxBytes, PathBudget::maxReplicated).
using ArchiveKey =
    std::tuple<MaskKey, std::optional<int64_t>, std::optional<size_t>>;

// The candidate sources of one epoch. The counts follow the Python prototype
// and are untuned.
struct EpochOptions {
  // Ranked seed skeletons not yet started at the mask, each started from its
  // default plan and descended.
  size_t skeletons = 3;
  // Snapshot entries of the unit's shape at most `neighbourDistance` cells
  // away, nearest then cheapest first, transplanted.
  size_t neighbours = 3, neighbourDistance = 2;
  // Moves of the best plan's derivation not yet started at the mask, the
  // best by their default plan's estimate, descended.
  size_t moves = 2;
  // Snapshot plans of the unit's shape, the best by estimate at the mask,
  // transplanted.
  size_t library = 2;
  // Whether the best plan is priced at the listed units one cell away.
  bool offers = true;
  // Sweeps of each descend (DeriverOptions::sweeps for first answers).
  unsigned sweeps = 2;
  // The heavy arm's own sources: every seed skeleton instead of `skeletons`
  // untried ones, and per skeleton this many random legal starts drawn from
  // `seed`, each descended.
  bool everySkeleton = false;
  unsigned randomStarts = 0;
  uint64_t seed = 0;
};

// The heavy arm: every seed skeleton, 4 sweeps, 5 random legal starts
// per skeleton, neighbours, moves and offers, no library. A reference for
// reports, never used by the search.
EpochOptions heavyEpochOptions();

// What an epoch did, per listed unit, for reports and checks.
struct EpochTrace {
  static constexpr size_t kNumSources = 7;
  // A plan an epoch read from the snapshot, as the snapshot held it.
  struct Read {
    Answer::Source source;
    ArchiveKey from;
    SegmentPlan plan;
  };
  struct Unit {
    // The unit's archived price before and after; none for a refusal.
    std::optional<double> before, after;
    // The cheapest plan offered for the unit's entry during the epoch: its
    // own best and other units' offers. The entry after is at most this and
    // `before`.
    std::optional<double> cheapestOffered;
    Answer::Source source = Answer::Source::First;
    // Per Answer::Source, the candidates priced, and those that improved:
    // - for the unit's own sources, those cheaper than its best so far, which
    //   starts at its snapshot entry (or first answer);
    // - for `Offer`, the unit's offers kept at the units they went to.
    std::array<size_t, kNumSources> candidates{}, improved{};
    // Snapshot entries of the shape within the neighbour distance.
    size_t neighboursFound = 0;
    // Snapshot entries whose plan is illegal at the unit's mask and budget,
    // each counted once whether read as a neighbour or for the library.
    size_t transplantsDiscarded = 0;
    SmallVector<Read, 0> reads;
    DeriverWork work;
  };
  // One per distinct key, in the order the epoch's units list them.
  SmallVector<Unit, 0> units;
  // Offers that replaced an entry.
  size_t offersKept = 0;
};
static_assert(EpochTrace::kNumSources == size_t(Answer::Source::Random) + 1,
              "every Answer::Source has a count");

// Answers by mask key and budget at one link setting (the deriver's), and
// epochs that improve them.
//
// - answer() memoizes a unit's first answer as its entry.
// - freeze() copies the entries into the snapshot epochs read.
// - epoch() improves each listed unit's entry from candidates (EpochOptions)
//   built by the deriver or read from the snapshot, never from entries the
//   epoch itself wrote. The deriver's ledger and skeletons do grow during
//   an epoch, so a unit's candidates still depend on the units before it.
// - Entries only get cheaper: an entry is replaced only by a cheaper plan at
//   its own key and budget.
//
// A plan transplants between masks of one unit shape, since the skeletons
// are the shape's and only the ends' relayouts change with the mask. A
// transplant:
// - refuses a plan illegal at the asking unit and budget (one from a looser
//   budget may be);
// - prices it there;
// - re-solves each mask digit whose cell differs between the two masks (its
//   pivots). Cells are compared slot by slot in the two mask keys, so a tie
//   in the canonical order can make two near masks look far.
//
// Holds the deriver, which must outlive it. Not thread-safe.
class SparseArchive {
public:
  explicit SparseArchive(SparseDeriver &deriver) : deriver(deriver) {}

  // The unit's entry at `budget`, its first answer on a miss; null when no
  // plan fits the budget. Fails as SparseDeriver::firstAnswer.
  FailureOr<const ArchiveEntry *> answer(const DerivationUnit &unit,
                                         const PathBudget &budget);
  // `entry`'s plan with its layouts in the mask digit order of `unit`, which
  // has the entry's mask key.
  SegmentPlan planFor(const DerivationUnit &unit, const ArchiveEntry &entry);

  void freeze();
  // Improves the listed units' entries against the snapshot; returns how many
  // entries got cheaper. Units without an entry get their first answer
  // first. `trace`, when given, is reset to this epoch's record. Fails as
  // SparseDeriver::firstAnswer.
  FailureOr<size_t>
  epoch(ArrayRef<std::pair<const DerivationUnit *, PathBudget>> units,
        const EpochOptions &options, EpochTrace *trace = nullptr);

  // Every key with an entry; null for a refusal.
  std::map<ArchiveKey, const ArchiveEntry *> entries() const;
  const std::map<ArchiveKey, std::optional<ArchiveEntry>> &snapshot() const {
    return frozen;
  }
  size_t size() const { return live.size(); }
  unsigned epochs() const { return epochCount; }
  // The deriver whose skeletons the entries' plans index.
  SparseDeriver &getDeriver() { return deriver; }

  // The key a unit's entry at `budget` is stored under.
  ArchiveKey keyOf(const DerivationUnit &unit, const PathBudget &budget);

private:
  class Epoch;

  SparseDeriver &deriver;
  std::map<ArchiveKey, std::optional<ArchiveEntry>> live, frozen;
  // Per key, the skeletons started at its mask (descended from a default
  // plan), which an epoch's skeletons and moves pass over.
  std::map<ArchiveKey, std::set<unsigned>> started;
  // Per mask key, per slot, its mask digit's cells on the inputs and on the
  // outputs, which neighbours and pivots compare slot by slot.
  std::map<MaskKey, SmallVector<std::pair<int64_t, int64_t>>> cellsOf;
  unsigned epochCount = 0;
};

// `text`, a plan of `unit` in formatSegmentPlan's form, priced within
// `budget` on a skeleton, ledger and pricer of its own over `query`, so that
// nothing a deriver memoized enters the price. Fails, with errors emitted at
// the unit's op, when the text doesn't parse, its skeleton can't be built or
// an atom can't be priced.
FailureOr<PricedPlan> priceSegmentPlanAfresh(KernelCostQuery &query,
                                             const DerivationUnit &unit,
                                             StringRef text,
                                             const PathBudget &budget,
                                             AtomKeyOptions keys = {});

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SPARSE_DERIVATION_H
