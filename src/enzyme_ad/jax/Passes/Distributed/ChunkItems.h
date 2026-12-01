#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H

// Whether the items carrying a `distributed.chunk` attribute
// (ChunkAttribute.h) can be chunked along the digit they name, checked where
// the attribute is read. The dialect's verifier has checked its form; this
// needs the item's assignment, which the verifier can't read, or a unit's
// plan.
//
// The digit, at the item's place on its first output, must be
// - a digit of that tensor, held by no mesh digit;
// - of an extent the chunk count divides (the chunks are its major part);
// - in few enough chunks that a chunk mesh of the item's count fits the
//   device bound (fitsChunkAxis);
// - one the item is an independent chunk along, by the rules of
//   ChunkClasses.h, with the chunk axis holding the digit's major part in the
//   item's count, as the item is lowered and as the plan search tests a
//   carry at its largest count:
//   - an ordinary kernel: kernelChunkRejection, the digit being a device-local
//     factor of one of its slots;
//   - a term kernel (isTermKernel) or a unit's term: termChunkAt, at the
//     term's own output place of the digit, and its kind's base case
//     admitting the major part (chunkTermAssignmentAt);
//   - an edge collective or a unit's relayout: a digit its two layouts leave
//     unheld at the same place (unmovedLocalChunks); a unit's relayout that
//     moves nothing is refused, since it builds no edge.
//
// The term-kernel rule works on tensor places: from the digit's place on the
// term's output it follows the class digit by role to each input's own place.
// A manifested term kernel can give one plan digit different local slots on
// its input and its output. Holding one slot factor on a chunk axis
// (readingOnChunkAxis) would then chunk only one side of it, so lowering such
// a kernel's chunk has to hold the class digit at each tensor's own place.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"

namespace mlir::enzyme::distributed {

struct MaterializedPlan;

// Emits an error on `op` and fails when `item`, the chunk of `op` (a
// DistributedKernel that is no derivation unit, or the Await of an edge
// collective), names a digit `op` can't be chunked along.
LogicalResult verifyChunkItem(Operation *op, const ChunkItem &item);

// verifyChunkItem on every kernel and Await of `module` that has a chunk,
// derivation units aside.
LogicalResult verifyChunkItems(ModuleOp module);

// Emits an error on `unit` and fails when `item`, the chunk of its term
// `term`, names no term of `plan`, the unit's plan, or a digit that term can't
// be chunked along.
LogicalResult verifyUnitChunkItem(DistributedKernelOp unit,
                                  const MaterializedPlan &plan, int64_t term,
                                  const ChunkItem &item);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H
