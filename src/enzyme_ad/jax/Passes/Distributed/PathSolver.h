#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// A placed flat plan's price, term by term as planUnit prices a plan, with
// its end relayouts. Nanoseconds.
struct FlatPlanPrice {
  // Per term of the plan, in IR order (KernelCostQuery::priceTerms).
  std::vector<CostCache::UnitEntry::Term> terms;
  // Per run, its dft and twiddles; per change between runs, its relayout.
  SmallVector<double> runs;
  SmallVector<double> changes;
  // The relayouts from the contract's input to the first run's layout and
  // from the last run's layout to the contract's output.
  double enter = 0;
  double leave = 0;
  // The terms and both ends.
  double total = 0;
};

// Prices `placed`: its terms through priceTerms, its ends through
// priceRelayout on the contract's tensors. Fails with errors emitted at the
// unit's op.
FailureOr<FlatPlanPrice> priceFlatPlan(KernelCostQuery &query,
                                       const PlacedFlatPlan &placed);

// Whether two prices of one plan agree: within 1e-6 relative, absolute below
// 1 ns. Two infinite prices agree.
bool pricesAgree(double first, double second);

// `3:4,5;6:1,0`: each run's end point, then its layout, `-` for a mask digit
// holding none. The print passes' `plan` option takes this form.
std::string formatPlan(const FlatPlan &plan);

// What a solve prices with, on one cost setup at one set of mesh cost
// parameters (its link setting):
// - run prices: each dft and twiddle term through the setup's TermPricer, by
//   its key, at the assignment the run's layout gives it, memoized in the
//   shared CostCache's term level (each solve builds its own probes). Kernel
//   prices don't depend on links, so every setting shares the pricer;
// - changes and ends: the query's priceRelayout at the setting, memoized here,
//   so repeated solves re-read them;
// - the re-price of the winner: priceFlatPlan through the query.
//
// The relayout memo is keyed by everything priceRelayout reads (the two
// tensors, the term mesh, the element type), so units of one op with
// different contracts, such as a guide store's stand-ins, share a price
// exactly when the collective is the same.
struct PathPricing {
  // At the mesh's own cost parameters.
  explicit PathPricing(const CostSetup &setup);
  // At `params`, one entry per physical axis of the setup's mesh, with
  // `termPricer` the setup's, or getTermPricer's when null. A PathPricing
  // made inside SetupStates::getOrCreate must be given it: getTermPricer
  // takes the same lock.
  PathPricing(const CostSetup &setup, const MeshCostParams &params,
              std::shared_ptr<TermPricer> termPricer = nullptr);

  // The relayout of `unit`'s input held at `from` to it held at `to`, 0 when
  // they are equal.
  FailureOr<double> change(const FlatPlanUnit &unit, const Layout &from,
                           const Layout &to);
  // The relayouts from the contract's input to `layout`, and from `layout` to
  // the contract's output.
  FailureOr<double> enter(const FlatPlanUnit &unit, const Layout &layout);
  FailureOr<double> leave(const FlatPlanUnit &unit, const Layout &layout);

  std::shared_ptr<TermPricer> termPricer;
  KernelCostQuery query;

private:
  // The relayout of a tensor of `unit` from `from` to `to`, memoized.
  FailureOr<double> relayout(const FlatPlanUnit &unit,
                             const TensorAssignment &from,
                             const TensorAssignment &to);

  // A relayout as priceRelayout reads it: the element type and the term
  // mesh's symbol, then the mesh digits and both tensors flattened to
  // integers (see relayout and appendTensor in PathSolver.cpp).
  using RelayoutKey =
      std::tuple<const void *, const void *, std::vector<int64_t>>;
  std::map<RelayoutKey, double> relayouts;
};

struct RunProbe;

// Prices flat plans over one unit as solvePath's tables do: each run on a
// probe derivation of its from and to points (built on first use and kept),
// its terms through the pricing's TermPricer; the changes and both ends
// through the pricing's relayout memo. A plan's price agrees with
// priceFlatPlan's of the materialized plan wherever solvePath's re-price
// holds, without materializing it, so many placements of one plan are cheap
// to compare.
class FlatPlanPricer {
public:
  FlatPlanPricer(const FlatPlanUnit &unit, PathPricing &pricing);
  ~FlatPlanPricer();

  // `plan`'s runs, the changes between them and its two end relayouts.
  // `plan` is legal over the unit (as materializeFlatPlan takes it). Fails,
  // with an error at the unit's op, when a price can't be computed.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  FailureOr<double> price(const FlatPlan &plan);

private:
  const FlatPlanUnit &unit;
  PathPricing &pricing;
  std::map<std::pair<Point, Point>, std::unique_ptr<RunProbe>> probes;
};

// Every layout of `unit` replicating at most `maxReplicated` mask digits:
// each other mask digit on a distinct position, in lexicographic order
// (replicated first). An empty mask has one layout, the empty one. Fails,
// with an error at the unit's op, above 4096 layouts.
FailureOr<SmallVector<Layout>> everyLayout(const FlatPlanUnit &unit,
                                           size_t maxReplicated);
// everyLayout without replication.
FailureOr<SmallVector<Layout>> everyInjectiveLayout(const FlatPlanUnit &unit);

// The memory a solve may use, as limits on the layouts of its alphabet; unset
// is no limit. The ends are the contract's and never limited.
struct PathBudget {
  // Bytes one device holds at a layout (layoutBytes).
  std::optional<int64_t> maxBytes;
  // Mask digits a layout replicates (replicatedCount).
  std::optional<size_t> maxReplicated;
};

// The most mask digits replicated and bytes held by `plan`'s runs, its ends
// excluded: they belong to the contract.
struct PlanPeak {
  size_t replication = 0;
  int64_t bytes = 0;
};
PlanPeak planPeak(const FlatPlanUnit &unit, const FlatPlan &plan);

// The cheapest flat plan over an alphabet.
struct Solution {
  // No runs, an infinite cost and no placed plan when no flat plan over the
  // alphabet is legal.
  FlatPlan plan;
  double cost = 0;
  // The DP's (lattice point, layout) states, over the layouts the budget
  // keeps.
  size_t states = 0;
  // The plan's planPeak; 0 with no plan.
  size_t peakReplication = 0;
  int64_t peakBytes = 0;
  // The plan materialized, and priced term by term, which agrees with `cost`.
  std::optional<PlacedFlatPlan> placed;
  std::optional<FlatPlanPrice> price;
};

// The cheapest flat plan over `unit` whose every run is at a layout of
// `alphabet` within `budget`, with the relayouts from the contract's input and
// to its output. A budget that keeps no layout gives no plan.
//
// Exact dynamic programming. A state is (lattice point, layout): the positions
// consumed so far and the layout the next run starts at. A transition is one
// whole run to a later point at one layout, or a relayout between layouts at
// a point. The DP is exact because a run's price depends only on the positions
// it and the earlier runs consume and on its layout, and a relayout's price
// only on the two layouts, so the cheapest way into a state never depends on
// the path that reached it (see buildTables in PathSolver.cpp). The result
// depends on the alphabet as a set, with ties going to the lower layout.
//
// Each layout of `alphabet` has one entry per mask digit, its held positions
// distinct and in range. Fails, with an error at the unit's op, when a price
// can't be computed, or when the winner priced term by term disagrees with
// the DP's cost.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              ArrayRef<Layout> alphabet, PathPricing &pricing,
                              const PathBudget &budget = {});

// Every layout one mask digit away from one of `layouts`: mask digit d set to
// each target other than what it holds, nothing or a position below
// `numPositions`. When another mask digit held that position, it takes what d
// held, so every result holds distinct positions. Repeats are kept; solvePath
// reads its alphabet as a set.
SmallVector<Layout> oneDigitChanges(ArrayRef<Layout> layouts,
                                    size_t numPositions);

// A solve widened round by round.
struct Widened {
  // The cheapest solve found, and the first solve's cost.
  Solution solution;
  double firstCost = 0;
  // The widening rounds solved, the one that stopped the loop included, and
  // the size of the last alphabet solved over, within the budget.
  size_t rounds = 0;
  size_t layouts = 0;
};

// solvePath over `alphabet`, then up to `rounds` widening rounds while the
// incumbent has a plan: each adds the one-digit changes of the incumbent's
// layouts to the alphabet and solves again. The budget filters the changes as
// it filters `alphabet`, so `maxReplicated = 0` widens injectively. A round
// replaces the incumbent only when cheaper beyond pricesAgree, since prices
// carry the re-price tolerance; the first round that isn't stops the loop.
//
// Each round's alphabet holds the previous one, so its solve can't be dearer:
// a round dearer beyond pricesAgree means a price depended on the alphabet,
// and fails with an error at the unit's op.
//
// Rounds share `pricing`, whose relayout memo already holds the earlier
// rounds' layout pairs, so a round prices only the pairs its new layouts add.
//
// `alphabet` is as solvePath's. A caller already holding solvePath's solution
// over `alphabet` and `budget` passes it as `first`, and round 0 isn't solved
// again. Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<Widened> widenPath(const FlatPlanUnit &unit,
                             ArrayRef<Layout> alphabet, PathPricing &pricing,
                             const PathBudget &budget, size_t rounds,
                             std::optional<Solution> first = std::nullopt);

// Every legal flat plan over `unit` and `alphabet` within a budget (each run
// at a layout the budget keeps that holds none of its positions), priced term
// by term.
struct BruteForce {
  size_t plans = 0;
  // Infinite when no plan is legal.
  double minimum = 0;
};

// The minimum over every legal flat plan over `alphabet`, each materialized
// and priced by priceFlatPlan: an independent check of solvePath. Fails, with
// an error at the unit's op, above 2000 plans or when a plan can't be priced.
// `alphabet` and `budget` are as solvePath's.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<BruteForce> bruteForcePaths(const FlatPlanUnit &unit,
                                      ArrayRef<Layout> alphabet,
                                      PathPricing &pricing,
                                      const PathBudget &budget = {});

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
