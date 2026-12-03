#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H

// Whether the items carrying a `distributed.chunk` attribute
// (ChunkAttribute.h) can be chunked along the digit they name, checked where
// the attribute is read. The dialect's verifier has checked its form; this
// needs the item's assignment, which the verifier can't read, or a unit's
// plan.
//
// The item's place on its first output names the major end of its chunk
// digits, which the walk reads from there at the item's count
// (chunkDigitsFrom): the digits that follow in the tile's local order, whole
// while they fit and the last one's major part. The item must name
// - a digit of that tensor, held by no mesh digit;
// - from which the walk reaches the count exactly;
// - in few enough chunks that a chunk mesh of the item's count fits the
//   device bound (fitsChunkAxis);
// - digits the item is an independent chunk along, by the rules of
//   ChunkClasses.h, with the chunk axis holding the taken digits, one mesh
//   digit each, as the item is lowered and as the plan search tests a carry
//   at its largest count:
//   - an ordinary kernel: kernelChunkRejection, each digit being a
//     device-local factor of one of its slots;
//   - a term kernel (isTermKernel) or a unit's term: termChunkAt at the
//     term's own output place of each digit (getTermChunkMembers). A unit's
//     term is checked on the plan, but its digits are read on the tile its
//     kernel yields, in the output node's view, and its inputs' tiles in
//     their nodes' views;
//   - an edge collective or a unit's relayout: digits its two layouts leave
//     unheld at the same place (unmovedLocalChunks); a unit's relayout that
//     moves nothing is refused, since it builds no edge.
// Every other tile of a kernel or an edge that holds one of the digits holds
// them all, one after another in its local order, so the expansion can cut
// each tile's chunks as one contiguous range (ChunkExpansion.h). A term
// kernel's tiles are checked where it is lowered, which follows the digits
// through its glue.
//
// The term-kernel rule works on tensor places: from the digit's place on the
// term's output it follows the class digit by role to each input's own place.
// A manifested term kernel can give one plan digit different local slots on
// its input and its output. Holding one slot factor on a chunk axis
// (readingOnChunkAxis) would then chunk only one side of it, so lowering such
// a kernel's chunk has to hold the class digit at each tensor's own place.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"

namespace mlir::enzyme::distributed {

struct PlacedPlan;

// The chunk digits of `item` on `output`, the first output of an item the
// checks below accepted: the digits its count takes from its place on
// (chunkDigitsFrom).
SmallVector<ChunkDigit> getChunkDigits(const TensorAssignment &output,
                                       const ChunkItem &item);

// The device-local slot factors of the kernel of `reading` that form `digits`
// on a tensor it declares by `sharding`, one per digit; none when a digit is
// its dimension's remainder, which no slot holds.
std::optional<SmallVector<KernelSlotFactor>>
getChunkFactors(const KernelReading &reading,
                IndexedTensorShardingAttr sharding,
                ArrayRef<ChunkDigit> digits);

// Why the chunk digits `digits` (of an item, read on its first output's tile)
// aren't held alike by another tile `tensor` of the item at `places`, one per
// digit (none where the tensor doesn't have it), or none when they are or the
// tensor has none of them. A tile holding them has them all, one after another
// in its local order with the same extents, so its chunks are one contiguous
// range of it too.
std::optional<std::string>
chunkAdjacencyRejection(const TensorAssignment &tensor,
                        ArrayRef<std::optional<DigitPlace>> places,
                        ArrayRef<ChunkDigit> digits);

// The members of a chunk of the term `op` (of kind `entry`, with `roles` and
// `params`) at `assignment` on the physical mesh `mesh` along `digits`, chunk
// digits whose places on the term's first output are `places`: per digit,
// termChunkAt at its place, at the extent the chunk takes of it. The reason
// instead when the term isn't an independent chunk along one of them. A kind
// whose base case admits each digit alone admits them held together
// (asserted).
std::variant<SmallVector<TermChunk>, std::string>
getTermChunkMembers(const GrammarKindEntry &entry, Operation *op,
                    OperatorAxesAttr roles, DictionaryAttr params,
                    const TermAssignment &assignment, PhysicalMeshOp mesh,
                    ArrayRef<DigitPlace> places, ArrayRef<ChunkDigit> digits);

// The members of a chunk of an edge from layout `input` to layout `output`
// along `digits`, chunk digits of `output`: per digit, its place on both
// layouts (unmovedLocalChunks) at the extent the chunk takes of it. None
// when the edge moves one of them.
std::optional<SmallVector<TermChunk>>
getEdgeChunkMembers(const TensorAssignment &input,
                    const TensorAssignment &output,
                    ArrayRef<ChunkDigit> digits);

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
                                  const PlacedPlan &plan, int64_t term,
                                  const ChunkItem &item);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_ITEMS_H
