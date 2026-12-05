#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H

#include "CostBackend.h"

#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::enzyme::distributed {

// The in-house backend's arguments, a mesh's cost_backend_args. Every key is
// optional, and a number may be written as an integer or a float:
//   - flops: peak FLOP/s of one device, above 0. Default: the mesh's
//     device_flops.
//   - memory_bandwidth: peak memory bytes/s of one device, above 0. Default:
//     the mesh's device_mem_bandwidth.
struct InHouseArguments {
  DeviceCostParams device;

  // Reads `args` over the mesh's rates `meshDevice`. Fails with a diagnostic
  // from `emitError` on an unknown key or a value of the wrong type or range.
  static FailureOr<InHouseArguments>
  read(DictionaryAttr args, const DeviceCostParams &meshDevice,
       llvm::function_ref<InFlightDiagnostic()> emitError);

  // The arguments of `target`, which the backend has checked.
  static InHouseArguments of(const CostTarget &target);
};

// Prices each top-level op of @kernel by ComputeCost.h's per-op roofline
// (costOp), at 0 when costOp cannot cost it. Never groups ops.
class RooflineBackend : public CostBackend {
public:
  llvm::StringRef name() const override { return "roofline"; }
  LogicalResult checkArguments(DictionaryAttr args,
                               Location loc) const override;
  LogicalResult annotate(ModuleOp kernelModule,
                         const CostTarget &target) override;

  // Sets every slice's starts, every pad's low padding and every constant's
  // value to fixed ones: the roofline charges by types alone.
  void normalizeForPricing(ModuleOp kernelModule) const override;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H
