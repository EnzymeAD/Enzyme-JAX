#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::enzyme::distributed {

void buildDistributedSearchLoweringPipeline(OpPassManager &pm,
                                            bool lowerLogicalAxes,
                                            llvm::StringRef dumpKernelModulesTo,
                                            bool finalizeSchedule,
                                            bool reorderForLogging,
                                            bool perDeviceLowering) {
  LowerKernelsPassOptions options;
  options.lowerLogicalAxes = lowerLogicalAxes;
  pm.addPass(createRefinePartitioningSlotsPass());
  if (perDeviceLowering) {
    // Reads each op's assignment from the refined slots, so it takes the place
    // of the normalization chain and of LowerKernels below.
    pm.addPass(createPerDeviceLoweringPass());
  } else {
    // CanonicalizeShardedFactorOrder must run first: both
    // InlineDeviceLocalAxes and LowerKernels assume every DeviceLocalAxis is
    // already contiguous and minor-most on its dimension, which is exactly
    // the invariant this establishes.
    pm.addPass(createCanonicalizeShardedFactorOrderPass());
    pm.addPass(createInlineDeviceLocalAxesPass());
  }
  // InlineDeviceLocalAxes builds its axis-algebra ops (axis.getaxis,
  // axis.factor, axis.product, axis.map) at each rewrite site rather than a
  // shared location, so the same computation is often rebuilt at several
  // nearby sites; those ops are Pure, so CSE collapses the duplicates. The
  // per-device lowering builds its axis algebra the same way.
  pm.addPass(createCSEPass());
  GreedyRewriteConfig canonConfig;
  canonConfig.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
  pm.addPass(createCanonicalizerPass(canonConfig));
  if (!perDeviceLowering)
    pm.addPass(createLowerKernelsPass(options));
  // distributed-lower-kernels (or the per-device lowering) is the last real
  // consumer of kernel body ops' own distributed.argument_shardings and
  // output_shardings and of Shardy's sharding-rule attributes; once it's done
  // they're stale (and the former can go dangling if a later pass, e.g.
  // merge-adjacent-trivial-kernels, shrinks or empties partitioning_axes).
  pm.addPass(createDropKernelBodyShardingAttrsPass());
  pm.addPass(createDropShardingRuleAttrsPass());
  // Every trivial kernel (not just ones that happen to be merge-adjacent)
  // should have its own sharding metadata blanked too, so the axis-algebra
  // chain feeding its now-unused partitioning_axes can be swept up below.
  pm.addPass(createDropTrivialKernelShardingPass());
  // Can only drop anchors after inlining tensor types
  pm.addPass(createDropIdentityCollectivesPass());
  pm.addPass(createDropIdentityPartitioningAnchorsPass());
  // Must run after the anchor/cast folds above: a trivial kernel's boundary
  // casts need to already be gone for its operand/result types to line up
  // with its body's block-args/yield, which is what marks it mergeable.
  pm.addPass(createMergeAdjacentTrivialKernelsPass());
  // Rebuilds any constant/pure computation that crosses a kernel boundary as
  // an ordinary operand back inside the consuming kernel's own body, so the
  // kernel's standalone module sees the value itself rather than an opaque
  // argument. Runs after merging so it only has to handle producer/consumer
  // pairs merging did not already fuse into one body; the CSE after it
  // collapses a value sunk into more than one kernel from duplicate copies
  // of its producer chain.
  pm.addPass(createSinkKernelBoundaryValuesPass());
  pm.addPass(createCSEPass());
  // These two run here, after the kernel-side cleanup above and before
  // AnnotateKernelLatency: MakeReplicationsExplicit needs a module whose
  // collectives' mesh bookkeeping is otherwise settled (no more identity
  // collectives to fold away, no dangling sharding metadata) before it
  // commits to explicit replication factors, and AtomizeCollectives'
  // idempotent per-atom rewrite is cheapest to run once that's the only
  // thing left changing collective operands. AnnotateKernelLatency wants
  // the fully merged, cleaned-up state that follows.
  pm.addPass(createMakeReplicationsExplicitPass());
  // Fusion needs explicit replication (every mesh atom on both sides of both
  // collectives) but resolves its own atom space, so it does not need atomic
  // input; atomize then runs last over the fused and unfused collectives
  // alike, and is a no-op on the atomic collectives fusion builds.
  pm.addPass(createFuseCollectivesPass());
  pm.addPass(createAtomizeCollectivesPass());
  // A kernel's standalone module returns exactly what the kernel yields, so
  // every yielded value should be consumed outside the kernel. Clustering
  // yields every value that crosses its boundary, and merging turns some of
  // those into internal-only values, so unused results are pruned here,
  // after the last merge and before AnnotateKernelLatency, for scoring
  // clones and the winner alike.
  pm.addPass(createCanonicalizerPass(canonConfig));
  // Runs after every kernel-merging/cleanup pass above, so each kernel is
  // hoisted exactly once, over its final body, rather than possibly once per
  // merged constituent. Must precede AnnotateKernelLatency
  // unconditionally, like that pass, regardless of finalizeSchedule: a
  // kernel's standalone module describes one device's computation in
  // isolation, so every kernel, whether the eventual winner or a
  // per-candidate scoring clone, needs stablehlo.partition_id hoisted out
  // into an argument first.
  pm.addPass(createHoistKernelPartitionIdPass());
  {
    DumpDistributedLoggingCheckpointPassOptions checkpointOptions;
    checkpointOptions.checkpointName = "01-before-kernel-costing";
    pm.addPass(createDumpDistributedLoggingCheckpointPass(checkpointOptions));
  }
  // Runs after all the kernel merging and cleanup above, so every kernel is
  // costed, and dumped, over its final merged body.
  AnnotateKernelLatencyPassOptions latencyOptions;
  latencyOptions.dumpKernelModulesTo = dumpKernelModulesTo.str();
  pm.addPass(createAnnotateKernelLatencyPass(latencyOptions));

  // Kernel inlining and collective lowering materialize real physical IR
  // (spliced-in kernel bodies, StableHLO op chains for collectives),
  // but neither depends on which candidate wins the search: every
  // candidate's ScheduleGraphAnalysis needs to see the same fully
  // materialized shape, kernel wrappers dissolved and collectives already
  // lowered, that scoring and finalization both cost from, so both always
  // run here rather than being gated to the winner. Schedule reordering is
  // different: it physically reorders ops to match a simulated admission
  // order, which is only meaningful, and only wanted, once on the single
  // candidate ultimately chosen, so it alone stays behind finalizeSchedule
  // (or reorderForLogging, see that parameter's doc comment).
  pm.addPass(createInlineKernelsPass());
  // Once inlined, kernel bodies share one block, so CSE merges the identical
  // constants each kernel keeps for itself, and any copy of a value a kernel
  // captured from outside (buildKernelBodyModule) with its outer original.
  pm.addPass(createCSEPass());
  {
    DumpDistributedLoggingCheckpointPassOptions checkpointOptions;
    checkpointOptions.checkpointName = "02-before-collectives";
    checkpointOptions.countCollectivesAs =
        "distributed.logging_num_collectives_before";
    pm.addPass(createDumpDistributedLoggingCheckpointPass(checkpointOptions));
  }
  pm.addPass(createLowerCollectivesPass());
  if (finalizeSchedule || reorderForLogging)
    pm.addPass(createReorderSchedulePass());
  // This dump no-ops unless logging is active (see
  // DumpDistributedLoggingCheckpointPass), and cloneAndApplyDecisions sets
  // reorderForLogging exactly when logging is active. So whenever it writes
  // anything, distributed-reorder-schedule has already run above.
  {
    DumpDistributedLoggingCheckpointPassOptions checkpointOptions;
    checkpointOptions.checkpointName = "03-final";
    checkpointOptions.countCollectivesAs =
        "distributed.logging_num_collectives_after";
    pm.addPass(createDumpDistributedLoggingCheckpointPass(checkpointOptions));
  }
}

namespace {
// Pipeline-level mirror of LowerKernelsPass's lowerLogicalAxes option, for
// CLI use (see buildDistributedSearchLoweringPipeline for the option's
// meaning in this pipeline's context).
struct DistributedSearchLoweringPipelineOptions
    : public PassPipelineOptions<DistributedSearchLoweringPipelineOptions> {
  Option<bool> lowerLogicalAxes{
      *this, "lower-logical-axes",
      llvm::cl::desc(
          "Whether to lower sharding over logical axes. Should normally "
          "stay true: candidates reaching this pipeline are expected to "
          "already have every logical axis decided. Default: true"),
      llvm::cl::init(true)};
  Option<std::string> dumpKernelModulesTo{
      *this, "dump-kernel-modules-to",
      llvm::cl::desc("Forwarded to distributed-annotate-kernel-latency."),
      llvm::cl::init("")};
  Option<bool> finalizeSchedule{
      *this, "finalize-schedule",
      llvm::cl::desc(
          "Whether to run distributed-reorder-schedule, physically "
          "reordering ops to match the simulated schedule, after lowering. "
          "distributed-inline-kernels and distributed-lower-collectives "
          "always run regardless of this option. Should normally stay "
          "true; set to false to inspect the pipeline's output before "
          "reordering. Default: true"),
      llvm::cl::init(true)};
  Option<bool> reorderForLogging{
      *this, "reorder-for-logging",
      llvm::cl::desc(
          "Also run distributed-reorder-schedule when finalize-schedule is "
          "false, so the 03-final logging checkpoint (see "
          "DumpDistributedLoggingCheckpointPass) shows post-reorder IR even "
          "for a candidate that is not the real winner. Has no effect when "
          "finalize-schedule is true (its default). Default: false"),
      llvm::cl::init(false)};
  Option<bool> perDeviceLowering{
      *this, "per-device-lowering",
      llvm::cl::desc(
          "Lower kernels and edge collectives per op from the sharding "
          "assignment each declares (distributed-per-device-lowering), "
          "instead of through the kernel-level normalization chain "
          "(canonicalize-sharded-factor-order, inline-device-local-axes, "
          "lower-kernels). It does not lower logical axes: "
          "lower-logical-axes has no effect with it, and a logical axis "
          "fails the pass. Default: false"),
      llvm::cl::init(false)};
};
} // namespace

void registerDistributedSearchLoweringPipeline() {
  PassPipelineRegistration<DistributedSearchLoweringPipelineOptions>(
      "distributed-search-lowering-pipeline",
      "Lowers a fully-decided module written in terms of physical execution "
      "axes to its sharded form.",
      [](OpPassManager &pm,
         const DistributedSearchLoweringPipelineOptions &options) {
        buildDistributedSearchLoweringPipeline(
            pm, options.lowerLogicalAxes, options.dumpKernelModulesTo,
            options.finalizeSchedule, options.reorderForLogging,
            options.perDeviceLowering);
      });
}

} // namespace mlir::enzyme::distributed
