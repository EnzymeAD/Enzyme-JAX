#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_ATTRIBUTE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_ATTRIBUTE_H

// The `distributed.chunk` attribute: an item of a chunk run, to be lowered as
// `k` unrolled copies, each one chunk of the item (ChunkAxis.h).
//
// A run is one digit of the data followed through a connected set of items
// (kernels, unit terms, edge collectives). Its chunk digits are the major
// digits of that digit, and each item holds a prefix of them, so neighbours
// may run in different numbers of chunks. The items of a run are ordered in
// stages, the compute between its collectives, and by position within a
// stage.
//
// One item's attribute is a dictionary:
//
//   {run = r, dimension = d, digit = g, extents = array<i64: e1, ...>,
//    stage = s, position = p}
//
// - `dimension` and `digit` name the chunked digit on the item's first
//   output, as its assignment reads it: a kernel's result 0, an edge
//   collective's output layout, a unit term's output in the unit's plan. The
//   output names it because it is what the item's chunks write and the next
//   item reads, and because a place on a tensor, unlike a kernel's slot
//   index, survives slot refinement.
// - `extents` are the chunk digits the item holds, major first; their product
//   `k` is its chunk count. The chunks take the major part of the digit, so
//   `k` divides the digit's extent.
// - `run`, `stage` and `position` place the item in its run.
//
// Where it sits:
// - on a DistributedKernel of either kind;
// - on the Await of an edge collective, since a Collective doesn't print its
//   attributes back without a reduction body;
// - on a derivation unit, as an array of such dictionaries, each also naming
//   the plan term it chunks (`term = t`, relayouts counted).
//   distributed-manifest-units passes each to the kernel or edge it builds
//   for that term.
//
// What is checked where:
// - the form, by the dialect's attribute verifier (verifyChunkAttribute);
// - whether the item carries the digit, where the attribute is read, against
//   the item's assignment or its unit's plan (ChunkItems.h). The verifier
//   can't read either.

#include "Dialect.h"
#include "GrammarRegistry.h"

namespace mlir::enzyme::distributed {

inline constexpr llvm::StringLiteral kChunkAttrName = "distributed.chunk";

// One item of a chunk run, as its attribute reads.
struct ChunkItem {
  int64_t run;
  // The chunked digit on the item's first output.
  DigitPlace place;
  // The chunk digits the item holds, major first.
  SmallVector<int64_t> extents;
  int64_t stage;
  int64_t position;

  // The item's chunk count: the product of its extents.
  int64_t count() const;
};

// Emits an error on `op` and fails when `value`, the value of `op`'s
// `distributed.chunk` attribute, isn't of the form above for `op`.
LogicalResult verifyChunkAttribute(Operation *op, Attribute value);

// The chunk item of `op`, a DistributedKernel that is no derivation unit or an
// Await, or none when it has no attribute. The verifier has checked its form.
std::optional<ChunkItem> getChunkItem(Operation *op);

// The chunk items of `unit`'s plan terms, by term index, in the order its
// attribute lists them; empty when it has no attribute.
SmallVector<std::pair<int64_t, ChunkItem>>
getUnitChunkItems(DistributedKernelOp unit);

// An error on `op` about its `distributed.chunk` attribute, prefixed with the
// attribute's name.
InFlightDiagnostic emitChunkError(Operation *op);

// The attribute of `item` on a kernel or an Await.
DictionaryAttr buildChunkAttribute(MLIRContext *context, const ChunkItem &item);

// The attribute of a derivation unit whose plan terms `items` chunks, each
// item with the index of its term, in the order given.
ArrayAttr
buildUnitChunkAttribute(MLIRContext *context,
                        ArrayRef<std::pair<int64_t, ChunkItem>> items);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_ATTRIBUTE_H
