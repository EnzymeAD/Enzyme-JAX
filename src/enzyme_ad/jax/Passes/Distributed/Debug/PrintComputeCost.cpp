#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OptimisticEstimate.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/RooflineBackend.h"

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
// its ops, its boundary and intermediate bytes, and its price.
void remarkOptimisticEstimate(Operation *kernel, Block &body,
                              const InHouseArguments &arguments) {
  OptimisticPrice price = optimisticKernelPrice(body, arguments);
  InFlightDiagnostic remark = kernel->emitRemark();
  remark << "optimistic: flops=" << shortest(price.flops)
         << " boundary=" << exact(price.memory.boundaryBytes)
         << " intermediate=" << exact(price.memory.intermediateBytes)
         << " time=" << shortest(price.time());
  if (price.numSkippedOps || price.memory.numSkipped)
    remark << " (skipped: " << price.numSkippedOps << " ops, "
           << price.memory.numSkipped << " values)";
}

struct PrintComputeCostPass
    : public impl::PrintComputeCostPassBase<PrintComputeCostPass> {
  using PrintComputeCostPassBase::PrintComputeCostPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // A debug pass on hand-written inputs, so the mesh is optional here. Its
    // arguments are the in-house backend's only when it names that backend.
    InHouseArguments arguments;
    auto meshes = module.getOps<PhysicalMeshOp>();
    if (!meshes.empty()) {
      PhysicalMeshOp mesh = *meshes.begin();
      arguments.device = deviceCostParamsFromPhysicalMesh(mesh);
      CostBackend *backend = lookupCostBackend(mesh.getDeviceTarget());
      DictionaryAttr args = mesh.getCostBackendArgsAttr();
      if (backend && backend->name() == "roofline" && args) {
        FailureOr<InHouseArguments> read = InHouseArguments::read(
            args, arguments.device, [&] { return mesh.emitError(); });
        if (failed(read))
          return signalPassFailure();
        arguments = std::move(*read);
      }
    }
    if (flops >= 0)
      arguments.device.flops = flops;
    if (memBandwidth >= 0)
      arguments.device.memBandwidth = memBandwidth;
    const DeviceCostParams &device = arguments.device;

    if (optimistic) {
      module.walk([&](DistributedKernelOp kernel) {
        assert(kernel.getPartitioningAxes().empty() &&
               "kernel bodies are costed at local shapes");
        remarkOptimisticEstimate(kernel, kernel.getBody().front(), arguments);
      });
      auto kernel = module.lookupSymbol<func::FuncOp>("kernel");
      if (kernel && !kernel.isExternal())
        remarkOptimisticEstimate(kernel, kernel.getBody().front(), arguments);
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
