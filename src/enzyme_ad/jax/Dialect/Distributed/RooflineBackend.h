#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H

#include "CostBackend.h"
#include "OptimisticEstimate.h"

#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"

#include <algorithm>
#include <cstddef>

namespace mlir::enzyme::distributed {

// How the in-house backend prices a kernel.
enum class InHouseModel {
  // Each top-level op alone by its roofline (ComputeCost.h), every
  // intermediate through memory.
  PerOp,
  // The kernel whole by its optimistic estimate (optimisticKernelPrice).
  Optimistic,
};

// The in-house backend's arguments, a mesh's cost_backend_args. Every key is
// optional, and a number may be written as an integer or a float:
//   - model: "per_op" (the default) or "optimistic" (InHouseModel).
//   - flops: peak FLOP/s of one device, above 0. Default: the mesh's
//     device_flops.
//   - memory_bandwidth: peak memory bytes/s of one device, above 0. Default:
//     the mesh's device_mem_bandwidth.
//   - launch: seconds the optimistic estimate charges once per kernel, at
//     least 0. Default: 0.
//   - ceiling: a table of the fraction of `flops` an op reaches under the
//     optimistic estimate, each in (0, 1]. A key is an op class of
//     kHarnessOpClasses (`dot`), or a class and an element type (`dot.f32`).
//     An op takes the entry of its class and the element type of its first
//     operand (of its first result when it has none) if there is one, else
//     that of its class, else 1.
struct InHouseArguments {
  DeviceCostParams device;
  InHouseModel model = InHouseModel::PerOp;
  // Nanoseconds.
  double launch = 0;
  llvm::StringMap<double> ceilings;

  // The fraction of device.flops `op` reaches.
  double ceiling(Operation *op) const;

  // Reads `args` over the mesh's rates `meshDevice`. Fails with a diagnostic
  // from `emitError` on an unknown key or a value of the wrong type or range.
  static FailureOr<InHouseArguments>
  read(DictionaryAttr args, const DeviceCostParams &meshDevice,
       llvm::function_ref<InFlightDiagnostic()> emitError);

  // The arguments of `target`, which the backend has checked.
  static InHouseArguments of(const CostTarget &target);
};

// The optimistic estimate of a kernel: max(flop time, memory time) + launch,
// with intermediates between fusing ops free (OptimisticEstimate.h).
struct OptimisticPrice {
  // The flops of the body's top-level ops, by costOp's counts.
  double flops = 0;
  // Each op's flops at device.flops times its ceiling, summed, in
  // nanoseconds.
  double flopTime = 0;
  OptimisticMemory memory;
  // memory.bytes() at device.memBandwidth, in nanoseconds.
  double memoryTime = 0;
  // Nanoseconds.
  double launch = 0;
  // Top-level ops costOp can't cost (ComputeCost.h, R6, R7), counted as 0
  // flops.
  size_t numSkippedOps = 0;

  double time() const { return std::max(flopTime, memoryTime) + launch; }
};

// The optimistic estimate of `body`, a kernel body as optimisticKernelMemory
// takes it, under `arguments`' rates, ceilings and launch.
OptimisticPrice optimisticKernelPrice(Block &body,
                                      const InHouseArguments &arguments);

// The in-house backend. Prices a kernel by the model its arguments name: per
// op, each top-level op of @kernel at costOp's roofline, at 0 when costOp
// cannot cost it; or optimistic, the kernel's whole estimate on its last
// top-level op and 0 on the others. Never groups ops.
class RooflineBackend : public CostBackend {
public:
  llvm::StringRef name() const override { return "roofline"; }
  LogicalResult checkArguments(DictionaryAttr args,
                               Location loc) const override;
  bool pricesWholeKernel(const CostTarget &target) const override;
  LogicalResult annotate(ModuleOp kernelModule,
                         const CostTarget &target) override;

  // Sets every slice's starts, every pad's low padding and every constant's
  // value to fixed ones: either model charges by types and layouts alone.
  void normalizeForPricing(ModuleOp kernelModule) const override;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_ROOFLINE_BACKEND_H
