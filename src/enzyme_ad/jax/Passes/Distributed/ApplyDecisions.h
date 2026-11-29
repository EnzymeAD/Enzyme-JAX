#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H

#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <utility>

// Binding a search's decisions into IR: each decided logical axis's factors
// replace the axis's whole-extent factors.

namespace mlir::enzyme::distributed {

struct UnitLoweringOptions;

// The pass that binds `decisions` into a clone of the module they were made
// against, which `originalToCloned` maps to. `keepAlive` owns the detached ops
// the decided factors live on, for as long as the pass does.
std::unique_ptr<Pass>
createApplyDecisionsPass(AxisDecisions decisions,
                         std::shared_ptr<const void> keepAlive,
                         IRMapping &originalToCloned);

// The pass that binds `decisions` into the module they were made against.
std::unique_ptr<Pass>
createApplyDecisionsInPlacePass(AxisDecisions decisions,
                                std::shared_ptr<const void> keepAlive);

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
// `manifestUnits` its derivation units are then replaced by their plans of the
// `unitPlans` source, as the winner's lowering replaces them. Null when either
// fails.
OwningOpRef<ModuleOp>
cloneAndBindDecisions(ModuleOp originalModule, const AxisDecisions &decisions,
                      std::shared_ptr<const void> keepAlive,
                      bool disableVerifier, llvm::StringRef unitPlans,
                      bool manifestUnits = false);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_APPLYDECISIONS_H
