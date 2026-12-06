// What the base cases of `stablehlo.gather` (Gather.cpp) and
// `stablehlo.scatter` (Scatter.cpp) share. The two ops have the same
// structure, as Shardy's addGatherScatterFactors reads them: an operand indexed
// by start indices, and a slices tensor (the gather's result, the scatter's
// updates) of offset (update window) and batch dimensions.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GATHERSCATTER_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GATHERSCATTER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Utils.h"

namespace mlir::enzyme::distributed {

// The dimensions of a gather or scatter that share their elements block for
// block across its operand, start indices and slices, as (tensor, dimension)
// pairs whose holdings must agree.
struct SlicePairs {
  // (operand dimension, slices offset dimension), for operand dimensions that
  // are neither collapsed (inserted) nor batching.
  SmallVector<std::pair<int64_t, int64_t>> offsets;
  // (start indices dimension, slices batch dimension), for every start indices
  // dimension but the index vector one.
  SmallVector<std::pair<int64_t, int64_t>> batches;
};

// The pairs of a gather (slices = result, `offsetDims`, `collapsedDims` =
// collapsed slice dims) or a scatter (slices = updates, `offsetDims` = update
// window dims, `collapsedDims` = inserted window dims).
SlicePairs getSlicePairs(int64_t slicesRank, ArrayRef<int64_t> offsetDims,
                         ArrayRef<int64_t> collapsedDims,
                         ArrayRef<int64_t> operandBatchingDims,
                         int64_t indexVectorDim);

// A device's start indices with the positions along held operand dimensions
// split into an owning device and a local position (see splitStartIndices).
struct SplitStartIndices {
  // Per position of the index vector, the start indices along it: the local
  // position for a split dimension, the global one otherwise. Each has the
  // shape of the indices with an index vector dimension of 1 (or the indices'
  // shape, for an implicit index vector).
  SmallVector<Value> positions;
  // i1, of the positions' shape: whether this device owns the element every
  // split position names. Null if no position is split.
  Value owned;
  // The indices' type, widened to i64 where its element type can't hold a
  // split dimension's size.
  RankedTensorType indicesType;
  int64_t indexVectorDim;
};

// Splits `localIndices`, a device's start indices, at the index vector
// positions `splitPositions`, each indexing an operand dimension that
// `operand` holds on a mesh digit: each start index along such a dimension is
// clamped into the dimension, then split by buildOwnedPosition into the owning
// device and the position in its tile.
// - The arithmetic is in the indices' element type when it holds every split
//   dimension's size, and in i64 otherwise.
// - With `ownsOnlyInRange`, an index outside the dimension is owned by no
//   device, as a scatter skips it; otherwise it is owned where its clamped
//   value is, as a gather clamps it.
SplitStartIndices
splitStartIndices(LoweringContext &context, const TensorAssignment &operand,
                  ArrayRef<int64_t> operandShape, ArrayRef<int64_t> indexMap,
                  ArrayRef<int64_t> splitPositions, Value localIndices,
                  int64_t indexVectorDim, bool ownsOnlyInRange);

// Whether a gather or scatter moves its index side rather than its table over
// the mesh digits that hold both the table's indexed dimension (N) and the
// index batch dimension (E), given the device's tiles of each side.
// - Table side (`tableTiles`): the gather all-gathers its operand, the scatter
//   reduce-scatters its inputs widened to every row along those digits.
// - Index side (`indexTiles`): the gather all-gathers its start indices and
//   reduce-scatters its result widened to every index vector along those
//   digits; the scatter all-gathers its start indices and updates.
// Over the shared digits, of extent k, either side moves k - 1 times its
// tiles' bytes, so the side of fewer bytes moves. A tie moves the table, in
// one collective fewer for a gather. The choice reads the tiles alone: the
// price of the emission it picks is what the search sees.
bool movesIndexSide(TypeRange tableTiles, TypeRange indexTiles);

// The start indices `split` holds, joined back into one index vector.
Value joinStartIndices(LoweringContext &context,
                       const SplitStartIndices &split);

// A tensor of `type` filled with the identity of `kind`, the value each device
// but one contributes to an element of a partial result, or null where `kind`
// has none on the element type.
// - Floating-point addition takes -0.0, which keeps the sign of a -0.0 it is
//   added to (+0.0 would not), or +0.0 on an unsigned type. A type without
//   zero (f8E8M0FNU) has none.
// - Max and min take the type's least and greatest values: -inf and +inf, or
//   on a type without infinities its most negative and most positive finite
//   values. On an unsigned type the least value is zero, or without one the
//   smallest positive value (2^-127 on f8E8M0FNU).
// - Complex numbers have no order, so complex max and min have none.
DenseElementsAttr getReductionIdentity(RankedTensorType type,
                                       stablehlo::ReduceOpKind kind);

// Whether `kind` has an identity (getReductionIdentity) on the element type of
// every one of `types`, the ranked tensors a reduction of that kind combines.
bool hasReductionIdentity(TypeRange types, stablehlo::ReduceOpKind kind);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GATHERSCATTER_H
