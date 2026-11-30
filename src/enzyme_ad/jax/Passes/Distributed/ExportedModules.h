#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H

#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <string>
#include <vector>

// The distinct modules of an exported program's regions, as the scorer priced
// them, named so that a measurement of one module on hardware can stand in for
// the price of every region that shares it.
//
// A region's module is its @kernel from buildRegionModule after
// KernelModuleSimplifier: the module priceRegions hands the backend. Regions
// share a module when their keys agree under one of two keys (ModuleKey):
//  - pricing: the scorer's normalized key (ExportedRegions.h), which sets the
//    values the backend's price doesn't depend on to fixed ones;
//  - text: the exact module.
// The module kept is the first such region's own module; a normalized clone
// is used only to compute the id.
//
// Module id
// ---------
// The first 16 hex digits of a SHA-256 over the mesh's symbol (the benchmark
// backend's name), its device_target and the key's module printed without
// locations (the normalized clone under the pricing key). No index or run
// state goes in, so the id is the same in every run and program that has the
// module on that backend. The backend's fitted rates are also left out
// (kernelTextKey includes them), so a calibration refit keeps the ids.
namespace mlir::enzyme::distributed {

enum class ModuleKey { Pricing, Text };

const char *toString(ModuleKey key);

struct RegionModule {
  std::string id;
  // The first region with this module, whose price every sharing region
  // takes.
  unsigned representative = 0;
  // The number of regions sharing it.
  unsigned regions = 0;
  OwningOpRef<ModuleOp> module;
};

struct RegionModules {
  ModuleKey key;
  // In the order of their representatives.
  std::vector<RegionModule> modules;
  // Per region of the cut, the index of its module.
  std::vector<unsigned> moduleOf;
};

// The modules of `cut`'s regions under `key`, after priceRegions has set the
// regions' keys. Fails with the simplifier's diagnostic.
FailureOr<RegionModules> collectRegionModules(const RegionCut &cut,
                                              const CostSetup &setup,
                                              ModuleKey key);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H
