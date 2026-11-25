#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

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

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
