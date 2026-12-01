#include "src/enzyme_ad/jax/Passes/Distributed/PricingFaults.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SetupStates.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

namespace mlir::enzyme::distributed {

LogicalResult PricingFaults::emitPricingFault(Location loc,
                                              std::string message) {
  mlir::emitError(loc) << message;
  notePricingFault(std::move(message));
  return failure();
}

namespace {
// The values that identify a setup's pricing, as the unit cache's key lists
// them: backend, target, mesh shape and bandwidths, id strides and axis
// extents.
std::string pricingSetupKey(const CostSetup &setup) {
  PhysicalMeshOp mesh = setup.mesh;
  std::string key = setup.backend->name().str() + "\n" +
                    setup.target.cacheKey() + "\n" +
                    meshParamsKey(meshCostParamsFromPhysicalMesh(mesh)) + "\n" +
                    meshStridesKey(setup) + "\nextents";
  for (PhysicalCommAxisType axis : getPhysicalAxes(mesh))
    key += " " + std::to_string(axis.getExtent());
  return key;
}
} // namespace

std::shared_ptr<PricingFaults> getPricingFaults(const CostSetup &setup) {
  std::string key = "pricing faults\n" + pricingSetupKey(setup);
  std::shared_ptr<void> state =
      getSetupStates(PhysicalMeshOp(setup.mesh).getContext())
          .getOrCreate(key, []() -> std::shared_ptr<void> {
            return std::make_shared<PricingFaults>();
          });
  return std::static_pointer_cast<PricingFaults>(state);
}

} // namespace mlir::enzyme::distributed
