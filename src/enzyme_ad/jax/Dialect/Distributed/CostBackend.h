#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKEND_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKEND_H

#include "MeshCostMetadata.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::enzyme::distributed {

// Discardable attribute holding a schedulable op's single-device latency: an
// f64 count of nanoseconds, at least 0 (checked by
// DistributedDialect::verifyOperationAttribute). It is the op's whole price.
inline constexpr llvm::StringLiteral kLatencyAttrName = "distributed.latency";

// The latency `op` carries, if any.
std::optional<double> getLatency(Operation *op);
void setLatency(Operation *op, double nanoseconds);

// Puts `nanoseconds`, a whole kernel's price, on the last top-level op of the
// kernel body `body` and 0 on the others, as a backend whose
// pricesWholeKernel holds annotates.
void setWholeKernelLatency(Block &body, double nanoseconds);

// The value of a numeric cost backend argument, a finite integer or float, or
// nullopt for anything else, an i1 (boolean) IntegerAttr included.
std::optional<double> numericArgument(Attribute value);

// What a backend costs a kernel for: the mesh's device_target, which chose
// the backend, the backend's arguments and the device's roofline parameters.
struct CostTarget {
  std::string deviceTarget;
  // The mesh's cost_backend_args, empty when it has none. The backend has
  // checked them (CostBackend::checkArguments).
  DictionaryAttr args;
  // The mesh's device_flops and device_mem_bandwidth, or their defaults.
  // They are the in-house backend's rates when its arguments don't set them,
  // and what callers pricing ops per op outside a backend read.
  DeviceCostParams device;
  // The heavy tier's threshold in nanoseconds, when the caller decides tiers.
  // The caller compares a module's roofline time, weighted as it chooses,
  // with it. A tiered backend's output depends on it, so it is part of the
  // key.
  std::optional<double> heavyThreshold;

  // Text that distinguishes any two targets a backend could cost
  // differently, for keying cached results. It covers every field above, so
  // a field added here or to DeviceCostParams belongs in it too.
  std::string cacheKey() const;
};

// Single-device kernel latency for one kind of device.
//
// The input is the module buildKernelBodyModule builds from a kernel: one
// func.func @kernel at local shapes, holding plain StableHLO, and copies of
// the program's symbols its ops name. annotate leaves the copies alone, so
// that splicing binds them to the program's symbols again, and rewrites
// @kernel in place so that afterwards:
//   - @kernel keeps its signature;
//   - every top-level op of @kernel except the terminator carries
//     kLatencyAttrName;
//   - ops that must be scheduled together are moved into a new sibling
//     func.func and replaced by one func.call carrying the group's latency.
//     The sibling funcs are the backend's own functions and stay in the
//     program after splicing (spliceKernelBodyModule).
class CostBackend {
public:
  virtual ~CostBackend() = default;

  virtual llvm::StringRef name() const = 0;

  // Fails with a diagnostic at `loc` unless `args` is a table of arguments
  // this backend reads. A mesh's arguments are user input that nothing
  // upstream checks, so every backend checks its own. By default a backend
  // takes no arguments.
  virtual LogicalResult checkArguments(DictionaryAttr args, Location loc) const;

  // Fails with a diagnostic already emitted when the backend cannot cost the
  // kernel.
  virtual LogicalResult annotate(ModuleOp kernelModule,
                                 const CostTarget &target) = 0;

  // Whether annotate puts a kernel's whole price on its last top-level op
  // and 0 on the others, so that only the sum over a kernel's ops is a price
  // and no op's latency is its own. By default each op carries its own.
  virtual bool pricesWholeKernel(const CostTarget &target) const {
    return false;
  }

  // Rewrites `kernelModule` in place so that modules this backend prices
  // alike print alike, by setting values its prices don't depend on to fixed
  // ones. The result still verifies and keeps every op's types. Callers key
  // a module's price by its printed normal form. By default nothing is
  // erased.
  virtual void normalizeForPricing(ModuleOp kernelModule) const {}
};

using CostBackendFactory = std::function<std::unique_ptr<CostBackend>()>;

// Registers `factory` under the device_target `name`, which must not be
// registered yet. The roofline backend is registered as "cpu" and
// "roofline".
void registerCostBackend(llvm::StringRef name, CostBackendFactory factory);

// The backend registered for `deviceTarget`, created on first lookup and
// owned by the registry, or null if none is registered.
CostBackend *lookupCostBackend(llvm::StringRef deviceTarget);

// Every registered device_target name, sorted.
std::vector<std::string> registeredCostBackendNames();

// Registers a backend on construction. An optional backend's library, linked
// with alwayslink, defines one static registrar, so linking the library is
// what registers the backend.
struct CostBackendRegistrar {
  CostBackendRegistrar(llvm::StringRef name, CostBackendFactory factory) {
    registerCostBackend(name, std::move(factory));
  }
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKEND_H
