#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H

#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

// The distinct modules of an exported program's regions, as the scorer priced
// them, named so that a measurement of one module on hardware can stand in for
// the price of every region that shares it.
//
// A region's module is its @kernel from buildRegionModule after
// KernelModuleSimplifier, as priceRegions builds it, with its inputs as
// parameters (partition_id last), its outputs as results and the constants it
// reads cloned in. Before it is named and written:
//  - each barrier the downstream schedule wrote (kScheduleWaitAttrName) whose
//    operands are all @kernel parameters is replaced by them. Such a barrier
//    starts the region: it orders the region after what produced its inputs,
//    which the module boundary already does, and inside the module it would
//    only stop XLA fusing there. Every other barrier stays: one inside the
//    region still orders the region's own ops, and the program's own barriers
//    (jax.checkpoint's, holding a rematerialized computation apart from the
//    original) keep XLA from merging the two;
//  - the backend annotates every op with its distributed.latency, as in the
//    calibration harness's kernels.
// Unlike the module priceRegions prices, no parameter is marked overwritable
// (kOverwritableAttrName, ComputeCost.h): measured alone, the module's
// parameters are not donated, so XLA copies a parameter it updates, and the
// roofline prices that update as a copy too.
//
// Regions share a module when their keys agree under one of two keys
// (ModuleKey):
//  - pricing: the scorer's normalized key (ExportedRegions.h), which sets the
//    values the backend's price doesn't depend on to fixed ones;
//  - text: the exact module.
// The module kept is the first such region's own, so under `pricing` the
// file written is the representative region's module, not its normalized
// form.
//
// Module id
// ---------
// The first 16 hex digits of a SHA-256 over the mesh's symbol (the benchmark
// backend's name), its device_target and the key's module printed without
// locations (the normalized clone under the pricing key). No index or run
// state goes in, so the id is the same in every run and program that has the
// module on that backend. The backend's fitted rates are also left out
// (kernelTextKey includes them), so a calibration refit keeps the ids. The
// id doesn't encode the key either: a text-key module that is already in
// normal form has the id of the pricing class it belongs to.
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
  // The module as written, annotated, and its text without locations.
  OwningOpRef<ModuleOp> module;
  std::string text;
  // The calibration harness's identity of `text` (calibration/_kernels.py
  // text_hash): the first 16 hex digits of its SHA-256 without `//` lines.
  std::string textHash;
};

struct RegionModules {
  ModuleKey key;
  // In the order of their representatives.
  std::vector<RegionModule> modules;
  // Per region of the cut, the index of its module.
  std::vector<unsigned> moduleOf;
};

// The modules of `cut`'s regions under `key`, after priceRegions has set the
// regions' keys. Fails with the simplifier's or the backend's diagnostic.
FailureOr<RegionModules> collectRegionModules(const RegionCut &cut,
                                              const CostSetup &setup,
                                              ModuleKey key);

// Writes each of `modules` to `directory` as <id>.mlir, with a manifest.jsonl
// listing one line per module. Emits an error at `errorAt` and fails when the
// directory can't be written.
//
// A manifest line has:
//  - the calibration harness's manifest fields (path, text_hash, op_class,
//    bucket, boundary_bytes, element_types), as its describe_kernel gives
//    them, except that boundary_bytes and element_types count only the
//    boundary's shaped types (a !stablehlo.token has neither);
//  - the module's id, key, region count, representative region and mesh;
//  - price_ns: the scorer's price for the representative region. The
//    module's own annotations can differ from it by what the backend charges
//    the optimization barriers dropped at the region's start (the roofline
//    charges nothing), by the copies of parameters the scorer prices as
//    updated in place, and, under the text key with normalized offsets, by
//    what normalization hid: the scorer prices the region's pricing class.
// The manifest lists this run's modules only; module files already in
// `directory` stay.
LogicalResult writeRegionModules(const RegionModules &modules,
                                 const RegionCut &cut, PhysicalMeshOp mesh,
                                 llvm::StringRef directory, Operation *errorAt);

// Closes `os`, opened on `path`, and reports a failed write as an error at
// `errorAt` ("can't write the <what> to <path>") rather than aborting when
// the stream is destroyed.
LogicalResult closeChecked(llvm::raw_fd_ostream &os, llvm::StringRef what,
                           llvm::StringRef path, Operation *errorAt);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDMODULES_H
