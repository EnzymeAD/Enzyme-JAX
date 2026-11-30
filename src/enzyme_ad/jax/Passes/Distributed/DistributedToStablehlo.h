#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_DISTRIBUTED_TO_STABLEHLO_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_DISTRIBUTED_TO_STABLEHLO_H

#include "mlir/IR/Builders.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include <string>

namespace mlir::enzyme::distributed {

// The private per-device function the export's global @main calls.
constexpr llvm::StringLiteral kPerDeviceEntryName = "main_per_device";

// The pieces of the global-shaped export entry (a @main in the form
// jax.shard_map lowers to) that other producers of per-device programs reuse.

inline constexpr llvm::StringLiteral kShardingAttrName = "mhlo.sharding";
inline constexpr llvm::StringLiteral kManualSharding = "{manual}";
inline constexpr llvm::StringLiteral kReplicatedSharding = "{replicated}";

// The device-id digits each tensor dimension is split over, one list per
// dimension, its first digit the most significant.
using DimensionDigits = SmallVector<SmallVector<axis::AxisAtom>>;

// The HloSharding of a global tensor tiled over `digits` on `deviceCount`
// densely numbered devices, in XLA's iota notation.
std::string formatHloSharding(const DimensionDigits &digits,
                              uint64_t deviceCount);

// A `stablehlo.custom_call @target` carrying `sharding` as mhlo.sharding.
Value createShardingCustomCall(OpBuilder &builder, Location loc,
                               StringRef target, Value operand, Type resultType,
                               StringRef sharding);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_DISTRIBUTED_TO_STABLEHLO_H
