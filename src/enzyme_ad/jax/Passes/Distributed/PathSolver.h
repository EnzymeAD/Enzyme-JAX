#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include <map>
#include <memory>
#include <optional>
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

// What a solve prices with, on one cost setup:
// - run prices: each dft and twiddle term through the setup's TermPricer, by
//   its key, at the assignment the run's layout gives it, memoized in the
//   shared CostCache's term level (each solve builds its own probes);
// - changes and ends: the query's priceRelayout, memoized here per unit, so
//   repeated solves on one unit re-read them;
// - the re-price of the winner: priceFlatPlan through the query.
//
// The relayout memo is keyed by the unit's body op, so a unit's op must
// outlive the PathPricing and keep its contract.
struct PathPricing {
  explicit PathPricing(const CostSetup &setup);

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
  struct UnitRelayouts {
    std::map<std::pair<Layout, Layout>, double> changes;
    std::map<Layout, double> enters, leaves;
  };
  DenseMap<Operation *, UnitRelayouts> relayouts;
};

// Every injective layout of `unit`: each mask digit on a distinct position, in
// lexicographic order. An empty mask has one layout, the empty one. Fails,
// with an error at the unit's op, above 4096 layouts.
FailureOr<SmallVector<Layout>> everyInjectiveLayout(const FlatPlanUnit &unit);

// The cheapest flat plan over an alphabet.
struct Solution {
  // No runs, an infinite cost and no placed plan when no flat plan over the
  // alphabet is legal.
  FlatPlan plan;
  double cost = 0;
  // The DP's (lattice point, layout) states.
  size_t states = 0;
  // The plan materialized, and priced term by term, which agrees with `cost`.
  std::optional<PlacedFlatPlan> placed;
  std::optional<FlatPlanPrice> price;
};

// The cheapest flat plan over `unit` whose every run is at a layout of
// `alphabet`, with the relayouts from the contract's input and to its output.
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
// Each layout of `alphabet` must have one distinct position per mask digit.
// Fails, with an error at the unit's op, when a price can't be computed, or
// when the winner priced term by term disagrees with the DP's cost.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              ArrayRef<Layout> alphabet, PathPricing &pricing);

// Every legal flat plan over `unit` and `alphabet` (each run at a layout of
// the alphabet that holds none of its positions), priced term by term.
struct BruteForce {
  size_t plans = 0;
  // Infinite when no plan is legal.
  double minimum = 0;
};

// The minimum over every legal flat plan over `alphabet`, each materialized
// and priced by priceFlatPlan: an independent check of solvePath. Fails, with
// an error at the unit's op, above 2000 plans or when a plan can't be priced.
// `alphabet` is as solvePath's.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<BruteForce> bruteForcePaths(const FlatPlanUnit &unit,
                                      ArrayRef<Layout> alphabet,
                                      PathPricing &pricing);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
