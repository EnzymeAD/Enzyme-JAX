#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"

#include <string>

namespace mlir::enzyme::distributed {

namespace {
// Pipeline-level mirror of MaterializeDistributedCollectivesPass's dump
// options, forwarded to that pass when constructing the pipeline.
struct ShardyToDistributedPipelineOptions
    : public PassPipelineOptions<ShardyToDistributedPipelineOptions> {
  Option<bool> dumpValueAxes{
      *this, "dump-value-axes",
      llvm::cl::desc("Print ShardyLogicalAxisAnalysis axis symbols for each "
                     "SSA value in main, before collective materialization"),
      llvm::cl::init(false)};
  Option<bool> dumpOperationAxes{
      *this, "dump-operation-axes",
      llvm::cl::desc("Print ShardyLogicalAxisAnalysis axis symbols for each "
                     "operation in main, before collective materialization"),
      llvm::cl::init(false)};
  Option<bool> deriveOperators{
      *this, "derive-operators",
      llvm::cl::desc("Take operator strings from derivation frontiers (see "
                     "convert-main-to-distributed-function); on by "
                     "default"),
      llvm::cl::init(true)};
  Option<bool> localEdgeBreaks{
      *this, "local-edge-breaks",
      llvm::cl::desc("Keep local operator digits apart from the tensor digits "
                     "they meet (see convert-main-to-distributed-function)"),
      llvm::cl::init(true)};
  Option<bool> wholeProgram{
      *this, "whole-program",
      llvm::cl::desc("The pipeline controls main's callers, so main's declared "
                     "argument and result shardings are not frozen (see "
                     "distributed-freeze-contracts)"),
      llvm::cl::init(false)};
  Option<bool> convertShardyBreaks{
      *this, "convert-shardy-breaks",
      llvm::cl::desc("Keep the input's sdy.reshard and sdy.propagation_barrier "
                     "ops as reshard points instead of dropping them (see "
                     "distributed-convert-shardy-breaks)"),
      llvm::cl::init(false)};
  Option<bool> reportBreaks{
      *this, "report-breaks",
      llvm::cl::desc("Print every break the axis analysis leaves (see "
                     "convert-main-to-distributed-function)"),
      llvm::cl::init(false)};
  Option<unsigned> decimationThreshold{
      *this, "decimation-threshold",
      llvm::cl::desc("The most rule choices a derivation tree's root may keep "
                     "before the tree is derived at a coarser stride; 0 never "
                     "decimates (see convert-main-to-distributed-function)"),
      llvm::cl::init(kDefaultDecimationThreshold)};
  Option<std::string> kernelOrder{
      *this, "kernel-order",
      llvm::cl::desc("How the kernels are ordered once formed: 'waves' or "
                     "'source' (see cluster-distributed-kernels)"),
      llvm::cl::init("waves")};
};
} // namespace

void registerShardyToDistributedPipeline() {
  PassPipelineRegistration<ShardyToDistributedPipelineOptions>(
      "shardy-to-distributed-pipeline",
      "Run the Shardy-to-distributed conversion pipeline from a Shardy-sharded "
      "module through kernel clustering. End result: all computation "
      "distributed on maximal logical axes",
      [](OpPassManager &pm, const ShardyToDistributedPipelineOptions &options) {
        // Precedes the freeze, which hides main's argument shardings behind
        // its anchor and reshard point: a reshard of an argument would then
        // find no source sharding and break every dimension.
        if (options.convertShardyBreaks)
          pm.addPass(createConvertShardyBreaksPass());
        // Reads the declared shardings, so it precedes the strip.
        if (!options.wholeProgram)
          pm.addPass(createFreezeContractsPass());
        pm.addPass(createStripShardyPass());
        // Merge duplicated computation (e.g. per-layer masks, per-projection
        // tables) before materialization binds each copy to its own axes.
        pm.addPass(createCSEPass());
        ConvertMainToDistributedFunctionPassOptions convertOptions;
        convertOptions.deriveOperators = options.deriveOperators;
        convertOptions.localEdgeBreaks = options.localEdgeBreaks;
        convertOptions.reportBreaks = options.reportBreaks;
        convertOptions.decimationThreshold = options.decimationThreshold;
        pm.addPass(createConvertMainToDistributedFunctionPass(convertOptions));
        MaterializeDistributedCollectivesPassOptions materializeOptions;
        materializeOptions.dumpValueAxes = options.dumpValueAxes;
        materializeOptions.dumpOperationAxes = options.dumpOperationAxes;
        pm.addPass(
            createMaterializeDistributedCollectivesPass(materializeOptions));
        pm.addPass(createCanonicalizerPass());
        // Merges what materialization and canonicalization made equal. Copies
        // laid out differently differ in their operands or in their recorded
        // distributed.sharding_choice, so they stay apart. Identical source ops
        // were already merged before the analysis, so a recorded choice only
        // separates ops the analysis saw as distinct.
        pm.addPass(createCSEPass());
        ClusterDistributedKernelsPassOptions clusterOptions;
        clusterOptions.kernelOrder = options.kernelOrder;
        pm.addPass(createClusterDistributedKernelsPass(clusterOptions));
        // The last analysis build was Cluster's; the search never sees the
        // recorded choices.
        pm.addPass(createDropShardingChoicePass());
        pm.addPass(createDistributedVerifyKernelsPass());
      });
}

} // namespace mlir::enzyme::distributed
