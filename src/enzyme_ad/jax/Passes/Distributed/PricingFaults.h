#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PRICING_FAULTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PRICING_FAULTS_H

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// The checks whose comparisons a test can force to disagree
// (PricingFaults::setForcedFault).
enum class PricingCheck {
  AtomKey,
  SparseReprice,
};

// The record of a setup's pricing faults, one per setup for the life of the
// context (getPricingFaults).
//
// Same threading as KernelCostQuery: single-threaded.
class PricingFaults {
public:
  // Faults of the setup's pricing, in the order found: failures that say the
  // pricing is wrong rather than the thing priced infeasible. They come from:
  // - KeyReduction::Check in the atom ledgers of the setup;
  // - a sparse unit's failures once it has a derivation unit, its re-price
  //   disagreeing with its archived price among them
  //   (KernelCostQuery::sparseUnitOrFault).
  // A fault fails its price like any other pricing failure, and is kept here
  // for the life of the context, so that no caller can lose it by swallowing
  // the failure: a search fails once the count has moved since it started
  // (lns::Evaluator), and a caller that caches rejections compares it around
  // a request so as not to cache a fault's (KernelCostQuery::priceUnit).
  // Each search reads only the first fault after its start, but all are
  // kept: a fault fails the search that meets it, so few accumulate, and the
  // list lets each search find its own first without resetting anything.
  llvm::ArrayRef<std::string> pricingFaults() const { return faults; }
  void notePricingFault(std::string message) {
    faults.push_back(std::move(message));
  }
  // notePricingFault, with `message` also emitted as an error at `loc`.
  LogicalResult emitPricingFault(Location loc, std::string message);

  // Debug only: while a check is forced, every comparison of a price it
  // makes disagrees, so a test can follow a fault to the search's failure. A
  // forced check still runs only where its mode or option asks for it.
  bool forcesFault(PricingCheck check) const { return forcedFault == check; }
  void setForcedFault(std::optional<PricingCheck> check) {
    forcedFault = check;
  }

private:
  std::vector<std::string> faults;
  std::optional<PricingCheck> forcedFault;
};

// The pricing-fault record of `setup`, identified by its backend, target and
// mesh by value, made on first use and kept for the life of the context, so
// searches that clone their module share one record per setup.
std::shared_ptr<PricingFaults> getPricingFaults(const CostSetup &setup);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PRICING_FAULTS_H
