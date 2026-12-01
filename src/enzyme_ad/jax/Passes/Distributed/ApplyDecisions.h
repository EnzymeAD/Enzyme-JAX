#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

// Binding a search's decisions into IR: each decided logical axis's factors
// replace the axis's whole-extent factors, and the winner's chunk run items
// are written as `distributed.chunk` attributes (ChunkAttribute.h).

namespace mlir::enzyme::distributed {

struct UnitLoweringOptions;

// One item of a chunk run to write: on `target`, a DistributedKernel or the
// Await of an edge collective, or for a derivation unit's plan term `term`
// on the unit.
struct ChunkWrite {
  Operation *target;
  std::optional<int64_t> term;
  ChunkItem item;
};

// The pass that binds `decisions` into a clone of the module they were made
// against, which `originalToCloned` maps to. `keepAlive` owns the detached ops
// the decided factors live on, for as long as the pass does.
std::unique_ptr<Pass>
createApplyDecisionsPass(AxisDecisions decisions,
                         std::shared_ptr<const void> keepAlive,
                         IRMapping &originalToCloned);

// The pass that binds `decisions` into the module they were made against,
// and writes `chunks`, whose targets are that module's ops: one attribute per
// kernel or Await, and per unit one listing its terms' items in the order
// given. Asserts that no item is chunked more than `maxChunks` times.
std::unique_ptr<Pass> createApplyDecisionsInPlacePass(
    AxisDecisions decisions, std::shared_ptr<const void> keepAlive,
    std::vector<ChunkWrite> chunks = {}, unsigned maxChunks = 0);

// Clones `originalModule`, applies `decisions` to the clone, and lowers it as
// the winner's final pipeline does (per device). Reports whether the pipeline
// succeeded through `pipelineOk`.
//
// With `lowerCollectives` false the pipeline stops before collective lowering,
// leaving the collectives abstract for check-parts to price. `units` is the
// plan source of the pipeline's manifest pass.
//
// Runs a standalone PassManager rather than Pass::runPipeline, which requires
// its target to be nested under the operation the calling pass is processing;
// the clone is a disconnected top-level module. The search's prices do not
// come from this lowering; it serves check-parts and the dumped best
// candidate.
OwningOpRef<ModuleOp>
cloneAndApplyDecisions(ModuleOp originalModule, const AxisDecisions &decisions,
                       std::shared_ptr<const void> keepAlive,
                       bool disableVerifier, const UnitLoweringOptions &units,
                       bool &pipelineOk, bool lowerCollectives = true);

// Clones `originalModule` and applies `decisions` to the clone, without
// lowering it: the IR a leaf's parts are checked against. With
// `manifestUnits` its derivation units are then replaced by their plans from
// `units`, as the winner's lowering replaces them. Null when either fails.
OwningOpRef<ModuleOp>
cloneAndBindDecisions(ModuleOp originalModule, const AxisDecisions &decisions,
                      std::shared_ptr<const void> keepAlive,
                      bool disableVerifier, const UnitLoweringOptions &units,
                      bool manifestUnits = false);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H
