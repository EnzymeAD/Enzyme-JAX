#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Transforms/Passes.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"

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
                     "convert-main-to-distributed-function)"),
      llvm::cl::init(false)};
  Option<bool> localEdgeBreaks{
      *this, "local-edge-breaks",
      llvm::cl::desc("Keep local operator digits apart from the tensor digits "
                     "they meet (see convert-main-to-distributed-function)"),
      llvm::cl::init(false)};
  ListOption<int64_t> meshPrimes{
      *this, "mesh-primes",
      llvm::cl::desc("The mesh's prime atoms, against which breaks are priced "
                     "(see convert-main-to-distributed-function)")};
  Option<bool> reportBreaks{
      *this, "report-breaks",
      llvm::cl::desc("Print every break the axis analysis leaves (see "
                     "convert-main-to-distributed-function)"),
      llvm::cl::init(false)};
};
} // namespace

void registerShardyToDistributedPipeline() {
  PassPipelineRegistration<ShardyToDistributedPipelineOptions>(
      "shardy-to-distributed-pipeline",
      "Run the Shardy-to-distributed conversion pipeline from explicit "
      "reshards through kernel clustering. End result: all computation "
      "distributed on maximal logical axes",
      [](OpPassManager &pm, const ShardyToDistributedPipelineOptions &options) {
        pm.addPass(mlir::sdy::createInsertExplicitReshardsPass());
        // Merge duplicated computation (e.g. per-layer masks, per-projection
        // tables) before materialization binds each copy to its own axes.
        // Only copies with equal sdy.sharding merge. Runs before the
        // gather/scatter isolation so CSE cannot fold two isolated ops.
        pm.addPass(createCSEPass());
        pm.addPass(createIsolateGatherScatterPass());
        ConvertMainToDistributedFunctionPassOptions convertOptions;
        convertOptions.deriveOperators = options.deriveOperators;
        convertOptions.localEdgeBreaks = options.localEdgeBreaks;
        convertOptions.meshPrimes.assign(options.meshPrimes.begin(),
                                         options.meshPrimes.end());
        convertOptions.reportBreaks = options.reportBreaks;
        pm.addPass(createConvertMainToDistributedFunctionPass(convertOptions));
        MaterializeDistributedCollectivesPassOptions materializeOptions;
        materializeOptions.dumpValueAxes = options.dumpValueAxes;
        materializeOptions.dumpOperationAxes = options.dumpOperationAxes;
        pm.addPass(
            createMaterializeDistributedCollectivesPass(materializeOptions));
        pm.addPass(createCanonicalizerPass());
        // Materialization has laid out each copy of duplicated computation
        // separately, and only their sdy.sharding tells apart copies with
        // different layouts, so it must stay until after CSE. Identical source
        // ops were already merged before the analysis, so a recorded
        // distributed.sharding_choice only separates ops the analysis saw as
        // distinct.
        pm.addPass(createCSEPass());
        pm.addPass(createClusterDistributedKernelsPass());
        // The last analysis build was Cluster's; the search never sees the
        // recorded choices.
        pm.addPass(createDropShardingChoicePass());
        pm.addPass(mlir::sdy::createDropShardingAndMeshPass());
        pm.addPass(createDistributedVerifyKernelsPass());
      });
}

} // namespace mlir::enzyme::distributed
