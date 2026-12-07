#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H

#include "src/enzyme_ad/jax/Passes/Distributed/FusionViews.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

// The buffers a region of compute makes and reads itself: a kernel body in the
// plan search's memory account, a region of an exported program in its
// scorer's peak memory.
//
// Each such value is held from just before the op that makes it until just
// after its last reader, in the region's op order. Fusion is credited only as
// fused views (FusionViews.h), and reuse of a buffer in place only for an
// in-place dynamic_update_slice, so this over-counts where the target compiler
// fuses or reuses buffers otherwise.
//
// - A buffer is a result of a member op that only members read, directly, in a
//   nested region, through stablehlo.optimization_barrier results passing it
//   through, or through fused views of it. A value some other op reads is an
//   output of the region, which the caller holds by its own rule.
// - The result of a fused view that is not materialized (FusionViews.h) is
//   no buffer: its readers read its input's. A materialized view's is a
//   buffer like any other.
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

struct RegionMemory {
  llvm::SmallVector<RegionBuffer> buffers;
  // The members' results the caller holds: those read outside the region,
  // directly or through barriers, in-place updates or fused views. Barrier
  // and in-place update results are left out, being the buffers they pass on.
  llvm::SmallVector<Value> outputs;
};

// The buffers of the region whose member ops are `ops`, in program order, all
// in one block, and its outputs, by `views`' account of its fused views.
RegionMemory regionBuffers(llvm::ArrayRef<Operation *> ops, FusedViews &views);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_REGIONBUFFERS_H
