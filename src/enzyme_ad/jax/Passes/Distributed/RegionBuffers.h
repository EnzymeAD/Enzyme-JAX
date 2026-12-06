#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

// The buffers a region of compute makes and reads itself: a kernel body in the
// plan search's memory account, a region of an exported program in its
// scorer's peak memory.
//
// Each such value is held from just before the op that makes it until just
// after its last reader, in the region's op order. Nothing is credited for
// fusion, nor for reusing a buffer in place other than by an in-place
// dynamic_update_slice, so this over-counts where the target compiler fuses or
// reuses buffers; no single tensor is expected to dominate the over-count.
//
// - A buffer is a result of a member op that only members read, directly, in a
//   nested region, or through stablehlo.optimization_barrier results passing
//   it through. A value some other op reads is the region's output, which the
//   caller holds by its own rule.
// - A stablehlo.optimization_barrier's result is no buffer: it is the buffer
//   of the value it passes through, whose readers it extends.
// - So is the result of a stablehlo.dynamic_update_slice that writes in place
//   (updatesInPlace, ComputeCost.h, judged on the whole block): it is the
//   buffer of the value it updates.
// - A stablehlo.constant's result is no buffer: constants are program data,
//   not computed by the region.
// - Values made inside a member's nested regions (a reduction's body) are not
//   counted; their reads count as reads by that member.
// - A result nothing reads is held at its own op.
namespace mlir::enzyme::distributed {

struct RegionBuffer {
  OpResult value;
  // The positions in the region's ops of its maker and of its last reader.
  unsigned first;
  unsigned last;
};

// The buffers of the region whose member ops are `ops`, in program order, all
// in one block.
llvm::SmallVector<RegionBuffer> regionBuffers(llvm::ArrayRef<Operation *> ops);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H
