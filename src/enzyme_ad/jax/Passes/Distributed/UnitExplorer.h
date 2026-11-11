#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_EXPLORER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_EXPLORER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveMemo.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Explore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

namespace mlir::enzyme::distributed {

// What pricing units by explore needs on one cost setup: an ExploreCache whose
// collectives are priced by a CollectiveMemo over the shared CostCache, and
// whose kernels by the setup's memoised TermPricer (getTermPricer), which the
// explorer holds by reference.
//
// An explorer is kept for the life of the context, beside the CostCache, under
// the values that determine its prices (termPricerKey). Every query on an equal
// mesh, in the scorer or a later pass, reads one memo of explored keys, which
// is what a UnitEntry's explore key and entry index into. It refers to the
// mesh only through the TermPricer's private clone, never to the caller's IR.
class UnitExplorer {
public:
  // The explorer of `setup`, made on first use. `dumpKernelModulesTo` is the
  // TermPricer's; it does not affect prices, so it is not part of the identity,
  // and only the setup that first creates the pricer decides whether terms are
  // dumped.
  static UnitExplorer &get(const CostSetup &setup,
                           llvm::StringRef dumpKernelModulesTo);

  explicit UnitExplorer(std::shared_ptr<TermPricer> termPricer);
  UnitExplorer(const UnitExplorer &) = delete;
  UnitExplorer &operator=(const UnitExplorer &) = delete;

  ExploreCache &getCache() { return cache; }

private:
  std::shared_ptr<TermPricer> termPricer;
  MeshCostParams params;
  SmallVector<PhysicalCommAxisType> axes;
  CollectiveMemo memo;
  ExploreCache cache;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_EXPLORER_H
