#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHAREDOPREF_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHAREDOPREF_H

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"

#include <memory>
#include <vector>

namespace mlir::enzyme::distributed {

/**
 * Lifetime model of the searches' temporary ops:
 *
 * The searches over bindings of logical mesh axes to physical/device-local
 * execution resources manipulate temporary MLIR metadata ops, such as axis
 * factors and device-local axes, so that they can reuse the existing axis
 * dialect utilities for factor arithmetic. These temporary ops are not part of
 * the input module.
 *
 * For ordinary search logic, prefer non-owning typed SSA values such as
 * TypedValue<AxisFactorType>. SharedOpRef is only an ownership handle for
 * detached temporary ops that must outlive the helper that created them.
 * Detached ops are built with an OpBuilder that has no insertion point, so MLIR
 * will not own them through a parent block. Be careful about making multiple
 * copies of the owner handle: cloning a SharedOpRef is fine, but spinning up a
 * new one creates two independent owners that will result in double deletion /
 * read-after-free.
 */

template <typename OpTy>
using SharedOpRef = std::shared_ptr<mlir::OwningOpRef<OpTy>>;

// Converts a typed value to a SharedOpRef by extracting its defining op
template <typename ValT, typename OpT>
inline SharedOpRef<OpT> sharedOpRefFromValue(ValT value) {
  if (auto defOp = value.template getDefiningOp<OpT>()) {
    auto owningRef = mlir::OwningOpRef<OpT>(defOp);
    return std::make_shared<decltype(owningRef)>(std::move(owningRef));
  }
  return nullptr;
}

// Converts a SharedOpRef to its typed result value
template <typename ValT, typename OpT>
inline ValT sharedOpRefToValue(const SharedOpRef<OpT> &opRef,
                               unsigned resultIndex) {
  assert(opRef && *opRef && "Invalid shared op reference");
  Value result = (*opRef)->getResult(resultIndex);
  return cast<ValT>(result);
}

// Converts a SharedOpRef to its typed result value for ops with a single unique
// result (e.g., AxisFactorOp which has a typed no-argument getResult())
template <typename ValT, typename OpT>
inline ValT sharedOpRefToUniqueValue(const SharedOpRef<OpT> &opRef) {
  assert(opRef && *opRef && "Invalid shared op reference");
  Value result = (*opRef)->getResult();
  return cast<ValT>(result);
}

// A device-local factor of `extent`, with an owning ref to the axis op it
// views. The factor is only valid while that ref is alive.
struct DeviceLocalFactor {
  SharedOpRef<axis::AxisFactorOp> factor;
  SharedOpRef<Operation *> axis;
};

inline DeviceLocalFactor makeDeviceLocalFactor(OpBuilder &builder, Location loc,
                                               int64_t extent) {
  DeviceLocalAxisOp localizationAxis =
      builder.create<DeviceLocalAxisOp>(loc, extent);
  auto factor = axis::viewAxisAsFactor(localizationAxis, builder, loc);
  return {sharedOpRefFromValue<TypedValue<axis::AxisFactorType>,
                               axis::AxisFactorOp>(factor),
          std::make_shared<OwningOpRef<Operation *>>(localizationAxis)};
}

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHAREDOPREF_H
