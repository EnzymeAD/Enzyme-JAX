#include "src/enzyme_ad/jax/Passes/Distributed/UnitExplorer.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SetupStates.h"

namespace mlir::enzyme::distributed {

namespace {

ExploreTarget makeTarget(TermPricer &termPricer, CollectiveMemo &memo,
                         const MeshCostParams &params,
                         ArrayRef<PhysicalCommAxisType> axes) {
  PhysicalMeshOp mesh = termPricer.getSetup().mesh;
  return ExploreTarget{
      SurrogateTarget{memo, params, axes},
      FlatSymbolRefAttr::get(mesh.getSymNameAttr()),
      [&termPricer](DerivationCache::Access &derivation, KeyId key,
                    const TermAssignment &assignment, Location loc) {
        return termPricer.price(derivation, key, assignment, loc);
      },
      termPricer.allLocalPricer()};
}

} // namespace

UnitExplorer &UnitExplorer::get(const CostSetup &setup,
                                llvm::StringRef dumpKernelModulesTo) {
  std::string key = "unit explorer\n" + termPricerKey(setup) + "\ndump " +
                    dumpKernelModulesTo.str();
  PhysicalMeshOp mesh = setup.mesh;
  // Taken before the states' lock: creating the explorer cannot ask for it
  // again.
  std::shared_ptr<TermPricer> termPricer =
      getTermPricer(setup, dumpKernelModulesTo);
  std::shared_ptr<void> state =
      getSetupStates(mesh.getContext())
          .getOrCreate(key, [&]() -> std::shared_ptr<void> {
            return std::make_shared<UnitExplorer>(std::move(termPricer));
          });
  return *static_cast<UnitExplorer *>(state.get());
}

UnitExplorer::UnitExplorer(std::shared_ptr<TermPricer> pricer)
    : termPricer(std::move(pricer)),
      params(meshCostParamsFromPhysicalMesh(termPricer->getSetup().mesh)),
      axes(getPhysicalAxes(termPricer->getSetup().mesh)),
      memo(getCostCache(
               PhysicalMeshOp(termPricer->getSetup().mesh).getContext()),
           PhysicalMeshOp(termPricer->getSetup().mesh).getDeviceTarget().str()),
      cache(makeTarget(*termPricer, memo, params, axes),
            defaultExploreOptions()) {}

} // namespace mlir::enzyme::distributed
