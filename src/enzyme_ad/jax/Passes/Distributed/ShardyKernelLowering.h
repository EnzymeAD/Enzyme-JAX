#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHARDY_KERNEL_LOWERING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHARDY_KERNEL_LOWERING_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

namespace mlir::enzyme::distributed {

struct ShardyKernelLoweringOptions {
  // Whether factors of logical mesh axes are lowered too, instead of being
  // left in their slots.
  bool lowerLogicalAxes = false;
  bool verifyShardyLowering = false;
  bool dumpShardyModules = false;
  bool dumpLoweredModules = false;
};

// Lowers `kernel`'s body through Shardy, replacing it with one device's
// StableHLO. The kernel's operands, results and sharding attributes are
// untouched.
//
// Shardy sees only the shardable factors: physical mesh factors, plus logical
// ones when lowerLogicalAxes. Device-local and replication factors stay in
// their slots. In the body:
// - block arguments and yielded values shrink by their shardable factors;
// - each slot holding a shardable factor becomes the product of its remaining
//   factors.
//
// Shardy tiles a dimension as contiguous blocks over its sharding axes, so
// each dimension's shardable factors must be major to its device-local
// factors. A replication factor takes no digit, so where it sits doesn't
// matter. Callers must establish this. CanonicalizeShardedFactorOrder does so,
// and the per-device lowering rejects a layout that breaks it.
//
// Fails, with errors already emitted, when a sharded dense constant can't be
// sliced or Shardy's pipeline fails. The body is still spliced back, so a
// caller lowering many kernels can report every failure in one run.
LogicalResult
lowerKernelBodyThroughShardy(DistributedKernelOp kernel,
                             const ShardyKernelLoweringOptions &options);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHARDY_KERNEL_LOWERING_H
