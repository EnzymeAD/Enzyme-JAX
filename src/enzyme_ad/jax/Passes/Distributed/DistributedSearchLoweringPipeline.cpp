#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::enzyme::distributed {

void addManifestUnitsPass(OpPassManager &pm, const UnitLoweringOptions &units) {
  ManifestUnitsPassOptions manifestOptions;
  manifestOptions.unitPlans = units.unitPlans;
  manifestOptions.unitBudgetDoublings = units.budgetDoublings;
  manifestOptions.segmentPlan = units.segmentPlan;
  manifestOptions.recordUnitEntries = units.checkLoweredUnits;
  pm.addPass(createManifestUnitsPass(manifestOptions));
}

void buildDistributedSearchPipelineBeforeCollectiveLowering(
    OpPassManager &pm, llvm::StringRef dumpKernelModulesTo,
    const UnitLoweringOptions &units, bool checkOrder) {
  // Merges identical edges first, as the search's rollout prices them
  // (lns::ProgramOrder::Step::sameEdge): before chunk expansion splits one of
  // them into chunks, and before fusion composes one with a neighbour, either
  // of which leaves the two different.
  pm.addPass(createMergeIdenticalCollectivesPass());
  // Replaces derivation units by their plans' term kernels and edges, which
  // the slot refinement and the per-device lowering then treat like any other.
  addManifestUnitsPass(pm, units);
  pm.addPass(createRefinePartitioningSlotsPass());
  // Reads each op's assignment from the refined slots. check-lowered-units
  // runs inside this pass, on the term kernels it lowers, before merging and
  // fusion change them.
  PerDeviceLoweringPassOptions perDeviceOptions;
  perDeviceOptions.checkLoweredUnits = units.checkLoweredUnits;
  pm.addPass(createPerDeviceLoweringPass(perDeviceOptions));
  // The per-device lowering builds its axis algebra (axis.getaxis,
  // axis.factor, axis.product, axis.map) at each rewrite site rather than a
  // shared location, so the same computation is often rebuilt at several
  // nearby sites; those ops are Pure, so CSE collapses the duplicates.
  pm.addPass(createCSEPass());
  GreedyRewriteConfig canonConfig;
  canonConfig.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
  pm.addPass(createCanonicalizerPass(canonConfig));
  // The per-device lowering is the last real consumer of kernel body ops' own
  // distributed.argument_shardings and output_shardings and of Shardy's
  // sharding-rule attributes; once it's done they're stale (and the former can
  // go dangling if a later pass, e.g. merge-adjacent-trivial-kernels, shrinks
  // or empties partitioning_axes).
  pm.addPass(createDropKernelBodyShardingAttrsPass());
  pm.addPass(createDropShardingRuleAttrsPass());
  // Every trivial kernel (not just ones that happen to be merge-adjacent)
  // should have its own sharding metadata blanked too, so the axis-algebra
  // chain feeding its unused partitioning_axes can be swept up below.
  pm.addPass(createDropTrivialKernelShardingPass());
  // Can only drop anchors after inlining tensor types
  pm.addPass(createDropIdentityCollectivesPass());
  pm.addPass(createDropIdentityPartitioningAnchorsPass());
  // Must run after the anchor/cast folds above: a trivial kernel's boundary
  // casts need to already be gone for its operand/result types to line up
  // with its body's block-args/yield, which is what marks it mergeable.
  pm.addPass(createMergeAdjacentTrivialKernelsPass());
  // Moves any constant/pure computation that crosses a kernel boundary as an
  // ordinary operand into its single consuming kernel's own body, so the
  // kernel's standalone module sees the value itself rather than an opaque
  // argument. Runs after merging so it only has to handle producer/consumer
  // pairs merging did not already fuse into one body. The CSE after it
  // removes duplicate pure ops across the remaining kernel bodies.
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
  if (units.checkLoweredUnits)
    pm.addPass(createReportLoweredUnitsPass());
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
  // unconditionally, like that pass: a kernel's standalone module describes
  // one device's computation in isolation, so every kernel needs
  // stablehlo.partition_id hoisted out into an argument first.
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

  // The last point where kernels and collectives stand as the search ordered
  // them; inlining dissolves the kernels and lowering replaces the
  // collectives in place.
  if (checkOrder)
    pm.addPass(createCheckOrderPass());
  // Kernel inlining dissolves the kernel wrappers into the surrounding block,
  // leaving each op with its distributed.latency.
  pm.addPass(createInlineKernelsPass());
  // Once inlined, kernel bodies share one block, so CSE merges the identical
  // constants each kernel keeps for itself, and any copy of a value a kernel
  // captured from outside (buildKernelBodyModule) with its outer original.
  pm.addPass(createCSEPass());
  // Two base cases that communicate one value emit the same collective
  // twice, which XLA cannot merge once each has its own channel id. Merged
  // here, after the CSE above has made their input tensors the same values,
  // together with any other identical pair the lowering left.
  pm.addPass(createMergeIdenticalCollectivesPass());
  {
    DumpDistributedLoggingCheckpointPassOptions checkpointOptions;
    checkpointOptions.checkpointName = "02-before-collectives";
    checkpointOptions.countCollectivesAs =
        "distributed.logging_num_collectives_before";
    pm.addPass(createDumpDistributedLoggingCheckpointPass(checkpointOptions));
  }
}

void buildDistributedSearchLoweringPipeline(OpPassManager &pm,
                                            llvm::StringRef dumpKernelModulesTo,
                                            const UnitLoweringOptions &units,
                                            bool checkOrder, bool oneCall,
                                            bool checkCalls) {
  buildDistributedSearchPipelineBeforeCollectiveLowering(
      pm, dumpKernelModulesTo, units, checkOrder);
  LowerCollectivesPassOptions lowerOptions;
  lowerOptions.oneCall = oneCall;
  lowerOptions.checkCalls = checkCalls;
  pm.addPass(createLowerCollectivesPass(lowerOptions));
  // The collectives' result-side glue waits at its consumer, as the rollout
  // times a collective's wait.
  pm.addPass(createSinkCollectiveGluePass());
  {
    DumpDistributedLoggingCheckpointPassOptions checkpointOptions;
    checkpointOptions.checkpointName = "03-final";
    checkpointOptions.countCollectivesAs =
        "distributed.logging_num_collectives_after";
    pm.addPass(createDumpDistributedLoggingCheckpointPass(checkpointOptions));
  }
}

namespace {
// Pipeline options for CLI use; see buildDistributedSearchLoweringPipeline.
struct DistributedSearchLoweringPipelineOptions
    : public PassPipelineOptions<DistributedSearchLoweringPipelineOptions> {
  Option<std::string> dumpKernelModulesTo{
      *this, "dump-kernel-modules-to",
      llvm::cl::desc("Forwarded to distributed-annotate-kernel-latency."),
      llvm::cl::init("")};
  Option<std::string> unitPlans{
      *this, "unit-plans",
      llvm::cl::desc("Forwarded to distributed-manifest-units."),
      llvm::cl::init("sparse")};
  Option<int> budgetDoublings{
      *this, "unit-budget-doublings",
      llvm::cl::desc("Forwarded to distributed-manifest-units, which reads it "
                     "under unit-plans=sparse."),
      llvm::cl::init(1)};
  Option<std::string> segmentPlan{
      *this, "segment-plan",
      llvm::cl::desc("Debug: forwarded to distributed-manifest-units, which "
                     "lowers every unit from this segment plan."),
      llvm::cl::init("")};
  Option<bool> checkLoweredUnits{
      *this, "check-lowered-units",
      llvm::cl::desc(
          "Debug check: fail when a manifested term is not lowered as its "
          "unit was priced (distributed-per-device-lowering's "
          "check-lowered-units), and report the term collectives fused or "
          "dropped after it."),
      llvm::cl::init(false)};
  Option<bool> checkOrder{
      *this, "check-order",
      llvm::cl::desc("Debug check: fail when the kernels and collectives "
                     "distributed-search-strategies numbered with tag-order "
                     "no longer come in its order before kernel inlining "
                     "(distributed-check-order)."),
      llvm::cl::init(false)};
  Option<bool> oneCall{
      *this, "one-call",
      llvm::cl::desc("Forwarded to distributed-lower-collectives."),
      llvm::cl::init(true)};
  Option<bool> checkCalls{
      *this, "check-calls",
      llvm::cl::desc(
          "Debug check: forwarded to distributed-lower-collectives."),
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
            pm, options.dumpKernelModulesTo,
            UnitLoweringOptions{options.unitPlans, options.budgetDoublings,
                                options.segmentPlan, options.checkLoweredUnits},
            options.checkOrder, options.oneCall, options.checkCalls);
      });
}

} // namespace mlir::enzyme::distributed
