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
// operand, so the body reads as a standalone single-device program. The
// operand is `partitionId` when given (a chunk copy's id·k + j, ChunkAxis.h),
// else a partition id built before the kernel.
void hoistPartitionId(DistributedKernelOp kernelOp, Value partitionId = {});

// ManifestUnits' plan source in the distributed search lowering pipeline,
// forwarded to ManifestUnits' options:
//  - unitPlans and, under "sparse", the budgetDoublings of each unit's
//    answer. Only with the plan search's own values does the lowering read
//    the plans the search priced; with others it derives the units at
//    those, and may lower plans the search never priced.
//  - segmentPlan (debug): when set, every unit is lowered from this one
//    segment plan instead.
//  - checkLoweredUnits (debug): the manifest keeps each unit's priced entry,
//    the per-device lowering compares its term kernels with it, and after
//    fusion distributed-report-lowered-units reports how many of each unit's
//    term collectives were fused or dropped.
struct UnitLoweringOptions {
  std::string unitPlans = "sparse";
  int budgetDoublings = 1;
  std::string segmentPlan;
  bool checkLoweredUnits = false;
};

// Adds distributed-manifest-units with the plan source `units`.
void addManifestUnitsPass(OpPassManager &pm, const UnitLoweringOptions &units);

// Lowering pipeline run on a fully-decided distributed-search candidate: as the
// real final lowering of the search's winner, or on a disposable clone (see
// cloneAndApplyDecisions in ApplyDecisions.h) for dump-best and check-parts. It
// takes the candidate from physical-axis sharding down through per-kernel local
// lowering (RefinePartitioningSlots, then PerDeviceLowering), kernel-body
// cleanup, collective fusion/atomization, AnnotateKernelLatency, kernel
// inlining, collective lowering and sinking the collectives' result-side glue.
//
// `dumpKernelModulesTo` is forwarded to AnnotateKernelLatency, `units` to
// ManifestUnits, and `oneCall` and `checkCalls` to LowerCollectives. With
// `checkOrder`, CheckOrder runs before kernel inlining.
void buildDistributedSearchLoweringPipeline(
    OpPassManager &pm, llvm::StringRef dumpKernelModulesTo = "",
    const UnitLoweringOptions &units = {}, bool checkOrder = false,
    bool oneCall = true, bool checkCalls = false);

// The prefix of that pipeline that stops before collective lowering: kernels
// are inlined and carry their distributed.latency, and collectives are still
// abstract, so each can be priced by planCollective.
void buildDistributedSearchPipelineBeforeCollectiveLowering(
    OpPassManager &pm, llvm::StringRef dumpKernelModulesTo = "",
    const UnitLoweringOptions &units = {}, bool checkOrder = false);

void registerDistributedSearchLoweringPipeline();

#define GEN_PASS_DECL
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

} // namespace distributed
} // namespace enzyme
} // namespace mlir

#endif
