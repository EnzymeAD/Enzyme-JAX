#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_GUIDE_STORE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_GUIDE_STORE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include <chrono>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// The units and link settings a guide store of flat plans solves on.
//
// A store serves every DFT unit of one operator shape on one machine. A mask is
// a unit's contract, so the store solves on units built from the first real
// unit of its shape:
// - the released unit: the real unit with every mesh digit that holds its
//   batch holding nothing at both ends, so every mesh digit of extent 2 or
//   more is a mask digit and their count is the top degree;
// - a degree-k stand-in: the released unit with given ends on its first k
//   mask digits; the others hold nothing at every boundary and are cut from
//   the mask, so a plan over the stand-in keeps them replicated throughout.
//
// The shape is solved at several link settings: the median link on every
// physical axis, then key-seeded draws of the machine's own links. Each
// distinct setting has one PathPricing for the context's life.
//
// A store keeps pools of flat plans, one per degree, its members free of any
// mask: a member's layouts are over slots, and placing it on a unit of that
// degree puts each slot on one of the unit's mask digits. The top degree's
// pool is grown from the family masks' seeds by refinement rounds of the path
// solver (buildTopPool); each lower degree's is projected from it and, from
// degree 2 up, refined by one round (buildPools). A unit's guide alphabet
// gathers layouts from its own degree's pool, from members of lower degrees
// embedded on it, and from its ends with mask digits replicated
// (guideAlphabet).
namespace mlir::enzyme::distributed::lns {

// What a store is keyed by besides the machine, read off a released unit. The
// all-prime refinement of a unit's contract cuts every digit to its primes
// whatever holds it, so two units of one operator shape share a key whatever
// their batch holding. An interned key peels the batch, so the boundary
// extents are part of the key: units whose batches differ have different
// payloads, and so different relayout prices.
struct ShapeKey {
  KeyId key;
  Type elementType;
  // The extents of the term mesh's digits, prime after refinement.
  SmallVector<int64_t> meshExtents;
  // Per boundary tensor (inputs, then outputs), its `dims`: the prime extents
  // of every dimension's digits, batch included.
  SmallVector<SmallVector<SmallVector<int64_t>>> boundaryExtents;
  // All of the above printed, the key by its description rather than its id,
  // so it is stable across runs and can seed link draws.
  std::string text;

  bool operator==(const ShapeKey &other) const {
    return key == other.key && elementType == other.elementType &&
           meshExtents == other.meshExtents &&
           boundaryExtents == other.boundaryExtents;
  }
};

// The shape key of `released` (releasedUnit).
//
// Takes the context's DerivationCache, so the caller must not hold it.
ShapeKey shapeKeyOf(const FlatPlanUnit &released);

// `unit` with its batch holding dropped at both ends, refined again by
// getFlatPlanUnit.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FlatPlanUnit releasedUnit(const FlatPlanUnit &unit);

// The stand-in of degree `degree` of `released` with ends `lin` and `lout`,
// each of `degree` entries (see the file comment). At the top degree it is
// the released unit with other ends.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FlatPlanUnit standIn(const FlatPlanUnit &released, size_t degree,
                     const Layout &lin, const Layout &lout);

// The seed family's masks of degree `degree` on `released`, as (lin, lout).
// Positions run over every transformed dimension in the unit's order, n in
// all: the low fill is 0, 1, ... and the high fill n-1, n-2, .... With
// m = min(degree, n / 2), the first m entries of the in-end's fill pair with
// those of the out-end's; the first m mask digits take these pairs in order
// of their in-end position, and the others hold nothing. Four masks, in-end
// fill then out-end fill, low first; a repeat is kept once.
SmallVector<std::pair<Layout, Layout>> familyMasks(const FlatPlanUnit &released,
                                                   size_t degree);

// `alphabet` with, per layout and mask digit d, the layout with d set to
// lin[d] and the one with d set to lout[d]; a mask digit that held that
// position takes the one d held, so positions stay distinct. Sorted, without
// repeats.
SmallVector<Layout> endHybrids(ArrayRef<Layout> alphabet, const Layout &lin,
                               const Layout &lout);

// What a refinement of the mask (lin, lout) starts from: the end hybrids of
// the two ends and their one-digit changes, keeping the layouts that hold a
// position on every mask digit. Sorted, without repeats.
//
// A flat plan's run holds positions it doesn't consume, so it can't hold an
// end throughout; the ends' neighbours stand in for them.
SmallVector<Layout> seedAlphabet(const Layout &lin, const Layout &lout,
                                 size_t numPositions);

// The link settings of the mask (lin, lout) of degree `degree` of `shape`,
// on `setup`'s mesh, `samples` + 1 before removing repeats:
// - the median link (medianLink) on every physical axis, its round latency
//   rounded to whole nanoseconds;
// - per sample, every physical axis of extent 2 or more given the link of a
//   prime mesh digit drawn uniformly, seeded by the SHA-256 of the shape's
//   text, the degree, the ends and the sample index.
// Launch latency and extents are the mesh's. Settings equal by meshParamsKey
// are listed once, in first-seen order.
SmallVector<MeshCostParams> linkSettings(const CostSetup &setup,
                                         const ShapeKey &shape, size_t degree,
                                         const Layout &lin, const Layout &lout,
                                         size_t samples);

// `machine` with every physical axis of extent 2 or more given the link (round
// latency and bandwidth) of a prime mesh digit drawn uniformly from all of
// `machine`'s digits, seeded by the SHA-256 of `seedText`. linkSettings draws
// its samples this way.
MeshCostParams drawLinks(const MeshCostParams &machine, StringRef seedText);

// `base` with each of `axes`, in the order listed, given the link of a prime
// mesh digit of `machine` drawn as drawLinks draws it. drawLinks is this with
// `base` the machine and `axes` its axes of extent 2 or more in order.
MeshCostParams drawLinks(const MeshCostParams &machine, StringRef seedText,
                         ArrayRef<size_t> axes, const MeshCostParams &base);

// The one PathPricing of `setup` at `params` under `relayoutKey` and
// `termKey`, made on first use and kept in the context's SetupStates, on a
// private clone of the mesh so it never refers to the caller's IR. The modes
// are part of its key, so a relayout memo under RelayoutKey::Check holds only
// relayouts it compared itself. Every pricing shares the setup's TermPricer
// and RelayoutForms, and its RunColumnCache with every pricing whose
// `termKey` is Check exactly when its own is, so a relayout's normal form and
// a run's price are each computed once per setup, and under TermKey::Check a
// run is priced, its terms compared, in a column of its own mode.
//
// Not thread-safe: every caller at `params` gets the same PathPricing, whose
// query and relayout memo aren't safe to use concurrently, and the pricings
// of every setting share the setup's RelayoutForms.
PathPricing &pricingAt(const CostSetup &setup, const MeshCostParams &params,
                       RelayoutKey relayoutKey = RelayoutKey::On,
                       TermKey termKey = TermKey::On);

// The counters of the RunColumnCache that `setup`'s pricingAt pricings under
// `termKey` share.
RunColumnCache::Counts runColumnCounts(const CostSetup &setup, TermKey termKey);

// How a store is built. The defaults are untuned.
struct StoreOptions {
  // Refinement rounds over every family mask of a degree.
  size_t rounds = 2;
  // Key-seeded link draws per family mask besides the median link.
  size_t samples = 4;
  // Widening rounds of each refinement solve.
  size_t widenRounds = 10;
  // The cheapest placed members whose layouts enter a mask's own alphabet.
  size_t topMembers = 8;
  // The cheapest members of each lower degree embedded in a unit's guide
  // alphabet.
  size_t embedded = 4;
  // Widening rounds of a level-2 price (GuideStore::price).
  size_t levelTwoRounds = 3;
  // Whether the build's relayout prices verify their scratch IR
  // (KernelCostQuery::setScratchVerification). Off by default: in a dbg build
  // the check is most of a refinement solve's time, and every other caller of
  // relayout pricing still runs it.
  bool verifyScratch = false;
  // How every path solve of the store, and of the frontiers and solve-mode
  // prices built on it, visits previous layouts (solvePath). This and the
  // three modes below are part of the store's key only when one of them is
  // `check` (checkModesKey): a store found under another mode keeps the
  // modes it was built with.
  PathPrune prune = PathPrune::On;
  // How those solves key the relayouts they price (PathPricing), set on each
  // pricing pricingAt makes for them.
  RelayoutKey relayoutKey = RelayoutKey::On;
  // Where those solves' tables and the store's alphabet rankings take run
  // prices from (PathTables::build, FlatPlanPricer).
  TableReuse tables = TableReuse::On;
  // How those run prices find a term priced at another assignment
  // (TermPricer::price), set on each pricing pricingAt makes for them.
  TermKey termKey = TermKey::On;
};

// The path-solve modes of `options`, as the keys of the caches that keep
// solves (GuideStore::get, the CostCache's unit level) name them. A reused
// solve makes none of its checks again, so a key names every mode when one is
// `check`: a Check mode never reuses a solve made under other modes, whose
// comparisons were never made, though it reuses one made under the same
// modes, whose comparisons agreed. Otherwise it is empty: `on` and `off`
// change a solve's time, never its result, so they share entries.
std::string checkModesKey(const StoreOptions &options);

// `plan` on `numDigits` digits: slot w of every layout on digit `slots[w]`,
// every other digit holding nothing.
FlatPlan placedOn(const FlatPlan &plan, ArrayRef<size_t> slots,
                  size_t numDigits);

// Whether `first` and `second` have the same runs, each compared as
// (end, layout).
bool samePlan(const FlatPlan &first, const FlatPlan &second);

// The wall-clock seconds since `start`.
double secondsSince(std::chrono::steady_clock::time_point start);
// The process's CPU seconds so far (llvm::TimeRecord).
double processSeconds();

// `plan`, a flat plan over slots, at its least form over every permutation of
// its slots (each run's layout permuted alike), compared run by run as (end,
// layout). Two plans are equal up to a slot permutation exactly when their
// canonical forms are equal.
FlatPlan canonicalPlan(const FlatPlan &plan);

// A pool member at its cheapest placement on a unit.
struct RankedMember {
  double price;
  size_t member;
  // Per slot w, the unit's mask digit (an index into its maskDigits) it is
  // placed on. On a unit with more mask digits than slots, the others hold
  // nothing in every run.
  SmallVector<size_t> slots;
};

// The members of one degree: flat plans over `degree` slots, kept once up to
// a permutation of slots, in admission order.
class Pool {
public:
  explicit Pool(size_t degree) : degree(degree) {}

  size_t getDegree() const { return degree; }
  // In canonical form (canonicalPlan).
  ArrayRef<FlatPlan> getMembers() const { return members; }

  // Adds `plan`, a legal flat plan over `degree` slots, unless a member equals
  // it up to a slot permutation. Returns whether it was added.
  bool admit(const FlatPlan &plan);

  // Member `member` on `numDigits` mask digits (`degree` by default): slot w
  // on mask digit `slots[w]`, every other mask digit holding nothing in every
  // run.
  FlatPlan placed(size_t member, ArrayRef<size_t> slots) const {
    return placed(member, slots, degree);
  }
  FlatPlan placed(size_t member, ArrayRef<size_t> slots,
                  size_t numDigits) const;

  // The `top` cheapest members on `unit`, a unit of `degree` or more mask
  // digits, at `pricing`, each at its cheapest placement, cheapest first. A
  // placement is an injective map of the slots into the unit's mask digits;
  // every one is tried and priced exactly (FlatPlanPricer). Ties go
  // to the lower member, then to the placement first in lexicographic order.
  // Fails, with an error at the unit's op, above 6 mask digits (720
  // placements per member) or when a price can't be computed.
  //
  // Run prices come as `tables` says (FlatPlanPricer). Takes the context's
  // DerivationCache, so the caller must not hold it.
  FailureOr<SmallVector<RankedMember>>
  ranked(const FlatPlanUnit &unit, PathPricing &pricing, size_t top,
         TableReuse tables = TableReuse::On) const;

private:
  size_t degree;
  SmallVector<FlatPlan> members;
};

// A mask's own alphabet: the layouts of the `top` cheapest members of `pool`
// placed on `unit`, with the unit's two ends, and their end hybrids
// (endHybrids). Fails, and takes the DerivationCache, as Pool::ranked, which
// takes `tables`.
FailureOr<SmallVector<Layout>> ownAlphabet(const Pool &pool,
                                           const FlatPlanUnit &unit,
                                           PathPricing &pricing, size_t top,
                                           TableReuse tables = TableReuse::On);

// `plan`, a flat plan over slots, on slots `keep` only (ascending): each run
// keeps its end, and slot w of its layout is slot keep[w] of the plan's. A
// run whose projected layout equals the previous run's extends that run
// instead, so no two consecutive runs share a layout. A legal plan stays
// legal, since a run's layout then holds fewer positions.
FlatPlan projectPlan(const FlatPlan &plan, ArrayRef<size_t> keep);

// The pool of degree `degree` made from `top`, a pool of `degree` or more:
// every member projected (projectPlan) onto every ascending choice of `degree`
// of its slots, admitted in (member, choice) order.
Pool projectedPool(const Pool &top, size_t degree);

// `settings` as `standIn` sees them: every idle axis (a physical axis on which
// none of its mask digits lies) takes `median`'s link, and settings then equal
// by meshParamsKey are listed once, in first-seen order.
//
// An idle axis carries nothing for a plan over the stand-in, whose cut mesh
// digits hold nothing at every boundary and in every run (an axis of extent 1
// has no digits at all), so its link changes no price.
SmallVector<MeshCostParams> onStandInAxes(ArrayRef<MeshCostParams> settings,
                                          const FlatPlanUnit &standIn,
                                          const MeshCostParams &median);

// A pool of one degree and how it was built.
struct PoolBuild {
  Pool pool;
  // Per member, the round (from 1) that admitted it, or 0 for a member
  // projected from the top pool.
  SmallVector<size_t> roundOf;
  // How many members the projection from the top pool gave; 0 at the top
  // degree.
  size_t projected = 0;
  // The refinement solves run.
  size_t solves = 0;
  // The distinct link settings the refinement ran at, in first-seen order.
  std::vector<MeshCostParams> settings;
};

// The top-degree pool of `released`'s shape on `setup`'s machine. Per round,
// per family mask of the top degree, per link setting of the mask, the mask's
// stand-in is solved without replication and widened (widenPath), and the
// plan found joins the pool. The first round solves over each mask's seed
// alphabet; later rounds over its own alphabet from the pool as it stands.
// Fails, with an error at the unit's op, up front above 6 mask digits (as
// Pool::ranked), or when a solve does.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<PoolBuild> buildTopPool(const FlatPlanUnit &released,
                                  const CostSetup &setup,
                                  const StoreOptions &options);

// Every degree's pool of a shape.
struct PoolsBuild {
  // Indexed by degree - 1, for degrees 1 to the top.
  std::vector<PoolBuild> degrees;
};

// Every degree's pool of `released`'s shape:
// - the top degree's as buildTopPool builds it;
// - each lower degree k projected from the top pool (projectedPool), then,
//   for k of 2 or more, refined by one round as the top's later rounds are,
//   over the degree's family masks at their link settings on the stand-in's
//   axes (onStandInAxes). Degree 1 is projected only: a single widening
//   round over it already reaches every layout.
// Fails as buildTopPool.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<PoolsBuild> buildPools(const FlatPlanUnit &released,
                                 const CostSetup &setup,
                                 const StoreOptions &options);

// A member of a lower degree embedded on a unit: `slots` maps its slots into
// the unit's mask digits, and the others are replicated.
using EmbeddedMember = RankedMember;

// The `top` cheapest members of `lower` embedded on `unit`, which has more
// mask digits than `lower`'s degree, each at its cheapest injective map of its
// slots into the unit's mask digits (Pool::ranked). An embedded plan holds the
// member's positions and nothing else, so it is legal on the unit. Fails, and
// takes the DerivationCache, as Pool::ranked, which takes `tables`.
FailureOr<SmallVector<EmbeddedMember>>
embedded(const Pool &lower, const FlatPlanUnit &unit, PathPricing &pricing,
         size_t top, TableReuse tables = TableReuse::On);

// The layouts of every run of `members`, members of `lower` embedded on
// `numDigits` mask digits. Sorted, without repeats.
SmallVector<Layout> embeddedLayouts(const Pool &lower,
                                    ArrayRef<EmbeddedMember> members,
                                    size_t numDigits);

// The ends `lin` and `lout`, each with every nonempty set of at most `cap`
// of its mask digits replicated. Sorted, without repeats; replicating only
// mask digits that hold nothing gives the end itself. As a mask digit holds a
// position or nothing, this equals the rule that replicates any one digit or
// two or more position-holding digits.
SmallVector<Layout> gatheredEnds(const Layout &lin, const Layout &lout,
                                 size_t cap);

// The layouts a unit's path is solved over, and how many each part gave
// before their union.
struct GuideAlphabet {
  // Sorted, without repeats.
  SmallVector<Layout> layouts;
  // The own alphabet's layouts.
  size_t own = 0;
  // Per embedded lower degree q, ascending: (q, its embedded layouts).
  SmallVector<std::pair<size_t, size_t>> embeddedPerDegree;
  // The gathered ends.
  size_t gathered = 0;
};

// The guide alphabet of `unit`, of degree p (its mask digits), from its
// shape's pools at `pricing`, replicating at most `cap` mask digits beyond
// the own alphabet:
// - the own alphabet of degree p's pool (ownAlphabet, `topMembers`);
// - with `cap` 1 or more, for every lower degree q from max(1, p - cap) to
//   p - 1, the layouts of its `embedded` cheapest members embedded on the
//   unit (embedded), and the gathered ends (gatheredEnds).
// A unit with an empty mask (its batch holds every mesh digit) has the one
// empty layout, counted as its own part, and no pool is read. Fails, and
// takes the DerivationCache, as Pool::ranked.
FailureOr<GuideAlphabet> guideAlphabet(const PoolsBuild &pools,
                                       const FlatPlanUnit &unit,
                                       PathPricing &pricing, size_t cap,
                                       const StoreOptions &options);

// The fewest bytes one device holds of a tensor of `unit` at a layout that
// replicates `replicated` mask digits: the layout replicating the mask digits
// of smallest extent and holding distinct positions on the others
// (layoutBytes). None when the unit has too few positions for the others.
std::optional<int64_t> leastBytes(const FlatPlanUnit &unit, size_t replicated);

// `unit`'s unreplicated tile: its leastBytes at the fewest mask digits
// replicated. Replicating every mask digit needs no positions, so it exists.
int64_t unreplicatedTile(const FlatPlanUnit &unit);

// The byte budget of `unit`'s unreplicated tile times 2^`doublings`, a tile
// doubled past int64's range saturating at its maximum. `doublings` is within
// ±62.
PathBudget tileBudget(const FlatPlanUnit &unit, int doublings);

// Calls `price` within `budget`, then within doubled byte budgets while it
// finds no plan, and returns the doublings taken, leaving `budget` at the one
// that found a plan. A guide alphabet within a cap below the unit's degree
// may hold no path, but at the degree's cap declining fits (every mask digit
// replicated), so the widening ends with a plan. `budget` has a byte limit
// and no replication limit. `price` says whether it found a plan; it fails
// with its errors emitted. Fails too, with an error at the unit's op, when
// even the degree's cap has no plan, which is a fault.
FailureOr<size_t>
widenUntilPlanned(const FlatPlanUnit &unit, PathBudget &budget,
                  function_ref<FailureOr<bool>(const PathBudget &)> price);

// The most mask digits a layout of `unit` may replicate within `maxBytes` per
// device: the largest r whose leastBytes is at most `maxBytes`, or the unit's
// degree when `maxBytes` is unset. Replicating a mask digit only adds bytes,
// so a budget below the unit's unreplicated tile (leastBytes at the fewest
// replicated digits) fits no layout, and the answer is none.
std::optional<size_t> replicationCap(const FlatPlanUnit &unit,
                                     std::optional<int64_t> maxBytes);

// A mask's price from a guide store.
struct Priced {
  // None, with an infinite cost, when no plan fits the budget.
  std::optional<FlatPlan> plan;
  double cost = 0;
  unsigned level = 0;
  // The plan's planPeak; 0 with no plan.
  size_t peakReplication = 0;
  int64_t peakBytes = 0;
  // The (lattice point, layout) states of the solve kept: level 1's, or at
  // level 2 widenPath's incumbent, which is level 1's when no round was
  // cheaper. 0 when nothing was solved (level 0 of a nonempty mask).
  size_t states = 0;
};

// One shape's pools on one machine, and the prices of that shape's units.
//
// A store is built once per compilation by `get` and kept in the context's
// SetupStates. It holds no IR: a search clones and destroys modules, and the
// store outlives them. Its answers are full solves at one link setting; it
// caches no mask, so callers memoize what they reuse. A price is a function of
// (shape, machine, mask, link setting, budget, level): nothing asked earlier
// changes it.
class GuideStore {
public:
  GuideStore(ShapeKey shape, StoreOptions options, PoolsBuild pools)
      : shape(std::move(shape)), options(options), pools(std::move(pools)) {}

  // The store of `unit`'s shape (shapeKeyOf of its releasedUnit) on `setup`'s
  // machine under `options`, built by buildPools on the first request for it.
  // A later request for the same shape waits for that build and never builds
  // again. Builds of different shapes share pricingAt's pricings, so
  // concurrent requests are safe only for one shape. Fails, with the build's
  // error at the unit's op, when the build does; a later request then builds
  // again.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  static FailureOr<GuideStore *> get(const FlatPlanUnit &unit,
                                     const CostSetup &setup,
                                     const StoreOptions &options);

  // `unit`'s guide alphabet within `cap` (guideAlphabet). `unit` is of the
  // store's shape.
  FailureOr<GuideAlphabet> alphabet(const FlatPlanUnit &unit,
                                    PathPricing &pricing, size_t cap) const;

  // `unit`'s mask at `pricing` within `budget`, at effort `level`:
  // - 0: the cheapest member of the unit's degree placed (Pool::ranked);
  // - 1: solvePath over the unit's guide alphabet;
  // - 2: widenPath from level 1's solution, for `levelTwoRounds` rounds.
  // The replication cap of both the alphabet and the solves is
  // replicationCap's, lowered to `budget.maxReplicated` when set. Each level
  // keeps the lower level's plan unless its own is strictly cheaper, so no
  // level prices above a lower one. A budget with no cap gives no plan at every
  // level. A unit with an empty mask is solved over the one empty layout at
  // every level. Fails, with an error at the unit's op, as Pool::ranked and the
  // solves do.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  FailureOr<Priced> price(const FlatPlanUnit &unit, PathPricing &pricing,
                          const PathBudget &budget, unsigned level) const;

  ShapeKey shape;
  StoreOptions options;
  PoolsBuild pools;
};

// The terms of `plan`, legal over `unit`, in plan order: a `run` term per run
// at its kernel price (FlatPlanPricer::runPrices) and a `relayout` term per
// kept relayout, priced at `params` with its steps (planSummary,
// summaryTerms). `pricing` is pricingAt of `params`, and `tables` as
// FlatPlanPricer's. Fails, with an error at the unit's op, when either does.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<std::vector<CostCache::UnitEntry::Term>>
solvedPlanTerms(const FlatPlanUnit &unit, const FlatPlan &plan,
                PathPricing &pricing, const MeshCostParams &params,
                TableReuse tables = TableReuse::On);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_GUIDE_STORE_H
