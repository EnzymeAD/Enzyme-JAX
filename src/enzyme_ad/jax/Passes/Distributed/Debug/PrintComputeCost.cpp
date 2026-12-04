#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OptimisticEstimate.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTCOMPUTECOSTPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Compact decimal, so hand-computed values can be matched textually.
std::string shortest(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%g", value);
  return text;
}

// Exact, for byte counts, which are whole numbers.
std::string exact(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%.0f", value);
  return text;
}

// One remark on `kernel` with the optimistic estimate of `body`: the flops of
// its ops, its boundary and intermediate bytes, and their roofline time.
void remarkOptimisticEstimate(Operation *kernel, Block &body,
                              const DeviceCostParams &device) {
  OpCost estimate;
  size_t numSkippedOps = 0;
  for (Operation &op : body.without_terminator()) {
    if (std::optional<OpCost> cost = costOp(&op))
      estimate.flops += cost->flops;
    else
      ++numSkippedOps;
  }
  OptimisticMemory memory = optimisticKernelMemory(body);
  estimate.bytes = memory.bytes();
  InFlightDiagnostic remark = kernel->emitRemark();
  remark << "optimistic: flops=" << shortest(estimate.flops)
         << " boundary=" << exact(memory.boundaryBytes)
         << " intermediate=" << exact(memory.intermediateBytes)
         << " time=" << shortest(estimate.time(device));
  if (numSkippedOps || memory.numSkipped)
    remark << " (skipped: " << numSkippedOps << " ops, " << memory.numSkipped
           << " values)";
}

struct PrintComputeCostPass
    : public impl::PrintComputeCostPassBase<PrintComputeCostPass> {
  using PrintComputeCostPassBase::PrintComputeCostPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // A debug pass on hand-written inputs, so the mesh is optional here.
    DeviceCostParams device;
    auto meshes = module.getOps<PhysicalMeshOp>();
    if (!meshes.empty())
      device = deviceCostParamsFromPhysicalMesh(*meshes.begin());
    if (flops >= 0)
      device.flops = flops;
    if (memBandwidth >= 0)
      device.memBandwidth = memBandwidth;

    if (optimistic) {
      module.walk([&](DistributedKernelOp kernel) {
        assert(kernel.getPartitioningAxes().empty() &&
               "kernel bodies are costed at local shapes");
        remarkOptimisticEstimate(kernel, kernel.getBody().front(), device);
      });
      auto kernel = module.lookupSymbol<func::FuncOp>("kernel");
      if (kernel && !kernel.isExternal())
        remarkOptimisticEstimate(kernel, kernel.getBody().front(), device);
      return;
    }

    ComputeCostSummary summary = summarizeKernelCompute(
        module, device, [&](Operation *op, const OpCost &cost) {
          op->emitRemark() << "flops=" << shortest(cost.flops)
                           << " bytes=" << shortest(cost.bytes)
                           << " time=" << shortest(cost.time(device))
                           << (cost.unknown ? " (unknown op)" : "");
        });
    module.emitRemark() << "compute cost: total=" << shortest(summary.total)
                        << " over " << summary.numKernels << " kernels, "
                        << summary.numOps
                        << " ops (unknown: " << summary.numUnknownOps
                        << ", collective: " << summary.numCollectiveOps
                        << ", skipped: " << summary.numSkippedOps << ")";
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
