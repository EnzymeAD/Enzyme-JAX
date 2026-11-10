#ifndef DISTRIBUTED_PASSES_H
#define DISTRIBUTED_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

// Need it within pass declaration
#include <string>

namespace mlir {
namespace enzyme {
namespace distributed {

void registerShardyToDistributedPipeline();

// Explicitly runs the op verifiers of every DistributedKernelOp,
// DistributedFunctionOp and DistributedCallOp under `root`, emitting each
// failing op's own diagnostic. Independent of any PassManager verifier setting.
LogicalResult verifyDistributedOps(Operation *root);

// The first op under `root`, outermost first, that distributed-strip-shardy
// would remove or change: a Shardy op, or an op carrying an sdy.* attribute
// other than sdy.sharding_rule, on itself or on an argument or result of a
// function or call. Null if there is none.
Operation *findShardyIR(Operation *root);

// Splits every slot of `kernelOp` whose factors mix sharded and local kinds
// into one slot per maximal same-kind run, and rewrites all references.
void refineKernel(DistributedKernelOp kernelOp);

// Removes distributed.argument_shardings and distributed.output_shardings from
// every op in `kernelOp`'s body. They are stale once the kernel is lowered.
void dropKernelBodyShardingAttrs(DistributedKernelOp kernelOp);

// Hoists the stablehlo.partition_id ops in `kernelOp`'s body into one kernel
// operand, so the body reads as a standalone single-device program.
void hoistPartitionId(DistributedKernelOp kernelOp);

// Lowering pipeline run on a fully-decided distributed-search candidate,
// either for scoring (a disposable clone, see cloneAndApplyDecisions in
// SearchStrategies.cpp) or as the real final lowering of the search's
// winner. It takes the candidate from physical-axis sharding down through
// per-kernel local lowering (RefinePartitioningSlots, then PerDeviceLowering
// or the kernel-level chain, see `perDeviceLowering`), kernel-body cleanup
// and collective fusion/atomization, and AnnotateKernelLatency.
//
// `lowerLogicalAxes` should normally stay true: candidates reaching this
// pipeline are expected to already have every logical axis decided (e.g. by
// the search's heuristic completer), so there should be no un-sharded
// logical axis left to preserve. `dumpKernelModulesTo` is forwarded to
// AnnotateKernelLatency.
//
// distributed-inline-kernels and distributed-lower-collectives always run
// after AnnotateKernelLatency, materializing the kernel-dissolved,
// collective-lowered IR shape that ScheduleGraphAnalysis needs to build a
// correct event graph from, for every candidate reaching schedule-graph-
// building, not only the winner (see cloneAndApplyDecisions in
// SearchStrategies.cpp for the scoring clone's own use of this pipeline).
// `finalizeSchedule` gates only the last of the three, distributed-reorder-
// schedule, which physically reorders ops to match the simulated schedule
// and is meaningful just once, on the single candidate the search ultimately
// picks; it defaults to true for the real pipeline, but per-candidate
// scoring passes false explicitly.
//
// `reorderForLogging` also runs distributed-reorder-schedule when
// `finalizeSchedule` is false, so the 03-final logging checkpoint shows
// post-reorder IR for a non-winning candidate too. cloneAndApplyDecisions
// passes true exactly when logging is active, for every candidate.
//
// `perDeviceLowering` replaces CanonicalizeShardedFactorOrder,
// InlineDeviceLocalAxes and LowerKernels with PerDeviceLowering, which lowers
// each kernel and edge collective from the sharding assignment it declares.
// It is on by default; false selects the kernel-level normalization chain.
void buildDistributedSearchLoweringPipeline(
    OpPassManager &pm, bool lowerLogicalAxes = true,
    llvm::StringRef dumpKernelModulesTo = "", bool finalizeSchedule = true,
    bool reorderForLogging = false, bool perDeviceLowering = true);
void registerDistributedSearchLoweringPipeline();

#define GEN_PASS_DECL
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

} // namespace distributed
} // namespace enzyme
} // namespace mlir

#endif
