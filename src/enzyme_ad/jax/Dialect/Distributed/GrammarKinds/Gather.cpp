#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::enzyme::distributed {

namespace {

// A gather's dimensions that share their elements block for block across its
// operand, start indices and result, as (tensor, dimension) pairs with the
// same holding on each.
struct GatherPairs {
  // (operand dimension, result offset dimension), for operand dimensions that
  // are neither collapsed nor batching.
  SmallVector<std::pair<int64_t, int64_t>> offsets;
  // (start indices dimension, result batch dimension), for every start indices
  // dimension but the index vector one.
  SmallVector<std::pair<int64_t, int64_t>> batches;
};

GatherPairs getGatherPairs(stablehlo::GatherOp gather) {
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  ArrayRef<int64_t> offsetDims = numbers.getOffsetDims();
  GatherPairs pairs;
  int64_t operandDimension = 0;
  int64_t indicesDimension = 0;
  for (int64_t resultDimension : llvm::seq(gather.getType().getRank())) {
    if (llvm::is_contained(offsetDims, resultDimension)) {
      while (llvm::is_contained(numbers.getCollapsedSliceDims(),
                                operandDimension) ||
             llvm::is_contained(numbers.getOperandBatchingDims(),
                                operandDimension))
        ++operandDimension;
      pairs.offsets.push_back({operandDimension++, resultDimension});
      continue;
    }
    if (indicesDimension == numbers.getIndexVectorDim())
      ++indicesDimension;
    pairs.batches.push_back({indicesDimension++, resultDimension});
  }
  return pairs;
}

// Admits an assignment that holds, besides the dimensions every device reads
// the same way, only collapsed dimensions the start indices index:
// - a whole offset dimension the same way on the operand and the result;
// - a start indices batch dimension the same way on the indices and the
//   result, and on the operand for an explicit batch;
// - a collapsed dimension of the operand that the start indices index (N),
//   on mesh digits that hold nothing of the indices or the result, which the
//   op then reduces over.
// Sliced offset dimensions, collapsed dimensions the indices don't index and
// the index vector dimension stay unheld.
bool gatherAdmits(Operation *op, const TermAssignment &assignment) {
  auto gather = cast<stablehlo::GatherOp>(op);
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  const TensorAssignment &operand = assignment.inputs[0];
  const TensorAssignment &indices = assignment.inputs[1];
  const TensorAssignment &result = assignment.outputs[0];
  ArrayRef<int64_t> operandShape = gather.getOperand().getType().getShape();
  GatherPairs pairs = getGatherPairs(gather);

  for (auto [operandDimension, resultDimension] : pairs.offsets) {
    if (gather.getSliceSizes()[operandDimension] !=
        operandShape[operandDimension]) {
      if (holdsDimension(operand, operandDimension) ||
          holdsDimension(result, resultDimension))
        return false;
    } else if (getDimensionHolding(operand, operandDimension) !=
               getDimensionHolding(result, resultDimension)) {
      return false;
    }
  }
  for (auto [indicesDimension, resultDimension] : pairs.batches) {
    auto holding = getDimensionHolding(indices, indicesDimension);
    if (holding != getDimensionHolding(result, resultDimension))
      return false;
    const auto *batching =
        llvm::find(numbers.getStartIndicesBatchingDims(), indicesDimension);
    if (batching != numbers.getStartIndicesBatchingDims().end() &&
        holding !=
            getDimensionHolding(
                operand,
                numbers.getOperandBatchingDims()
                    [batching - numbers.getStartIndicesBatchingDims().begin()]))
      return false;
  }
  if (numbers.getIndexVectorDim() <
          gather.getStartIndices().getType().getRank() &&
      holdsDimension(indices, numbers.getIndexVectorDim()))
    return false;
  for (int64_t collapsed : numbers.getCollapsedSliceDims()) {
    if (!holdsDimension(operand, collapsed))
      continue;
    if (!llvm::is_contained(numbers.getStartIndexMap(), collapsed))
      return false;
    for (auto [meshDigit, place] : llvm::enumerate(operand.layout))
      if (place && place->dimension == collapsed &&
          (indices.layout[meshDigit] || result.layout[meshDigit]))
        return false;
  }
  return true;
}

// The additive identity of `type`, a tensor of numbers or booleans: -0.0 for
// floating point, whose sum with a gathered -0.0 keeps its sign (+0.0 would
// not), and 0 otherwise.
DenseElementsAttr getAdditiveIdentity(OpBuilder &builder,
                                      RankedTensorType type) {
  Type elementType = type.getElementType();
  if (auto complex = dyn_cast<ComplexType>(elementType)) {
    APFloat zero = APFloat::getZero(
        cast<FloatType>(complex.getElementType()).getFloatSemantics(),
        /*Negative=*/true);
    Complex<APFloat> complexZero(zero, zero);
    return DenseElementsAttr::get(type, ArrayRef(complexZero));
  }
  if (auto floatType = dyn_cast<FloatType>(elementType))
    return DenseElementsAttr::get(
        type, APFloat::getZero(floatType.getFloatSemantics(),
                               /*Negative=*/true));
  return cast<DenseElementsAttr>(builder.getZeroAttr(type));
}

// The same gather on the device's tiles, with the local slice sizes. For each
// held collapsed dimension N, the start index along N is clamped as the
// global gather clamps it and then split into the device's position by
// buildOwnedPosition; the gather reads the owning device's local row, and
// every device that doesn't own it selects the additive identity instead,
// leaving a result partial over N's mesh digits. A select rather than a
// multiply keeps a NaN or an infinity on another device's row out of the sum.
//
// The index arithmetic is in the start indices' element type when it holds
// N's size, and in i64 otherwise.
FailureOr<SmallVector<Value>> gatherLower(LoweringContext &context,
                                          Operation *op,
                                          const TermAssignment &assignment,
                                          ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto gather = cast<stablehlo::GatherOp>(op);
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  const TensorAssignment &operand = assignment.inputs[0];
  Value localOperand = localInputs[0];
  Value localIndices = localInputs[1];
  ArrayRef<int64_t> operandShape = gather.getOperand().getType().getShape();
  auto localOperandType = cast<RankedTensorType>(localOperand.getType());
  RankedTensorType resultType =
      getLocalType(assignment.outputs[0], gather.getType().getElementType());

  // A whole dimension's slice is the device's whole tile of it.
  SmallVector<int64_t> sliceSizes;
  for (auto [dimension, size] : llvm::enumerate(gather.getSliceSizes()))
    sliceSizes.push_back(size == operandShape[dimension]
                             ? localOperandType.getDimSize(dimension)
                             : size);

  // The positions in the index vector of the held collapsed dimensions. A held
  // whole offset dimension may be indexed too; its start clamps to 0 on every
  // device.
  ArrayRef<int64_t> indexMap = numbers.getStartIndexMap();
  SmallVector<int64_t> heldPositions;
  int64_t widest = 0;
  for (auto [position, dimension] : llvm::enumerate(indexMap))
    if (llvm::is_contained(numbers.getCollapsedSliceDims(), dimension) &&
        holdsDimension(operand, dimension)) {
      heldPositions.push_back(position);
      widest = std::max(widest, operandShape[dimension]);
    }

  Value owned;
  if (!heldPositions.empty()) {
    auto indicesType = cast<RankedTensorType>(localIndices.getType());
    Type indexType = indicesType.getElementType();
    if (!llvm::isIntN(indexType.getIntOrFloatBitWidth(), widest)) {
      indicesType = indicesType.clone(builder.getI64Type());
      localIndices =
          builder.create<stablehlo::ConvertOp>(loc, indicesType, localIndices);
    }
    int64_t vectorDimension = numbers.getIndexVectorDim();
    bool implicitVector = vectorDimension == indicesType.getRank();

    // The start indices, one index vector position at a time.
    SmallVector<Value> positions;
    for (int64_t position : llvm::seq<int64_t>(indexMap.size())) {
      if (implicitVector || indexMap.size() == 1) {
        positions.push_back(localIndices);
        continue;
      }
      SmallVector<int64_t> start(indicesType.getRank(), 0);
      SmallVector<int64_t> limit(indicesType.getShape());
      start[vectorDimension] = position;
      limit[vectorDimension] = position + 1;
      positions.push_back(builder.create<stablehlo::SliceOp>(
          loc, localIndices, start, limit,
          SmallVector<int64_t>(indicesType.getRank(), 1)));
    }
    for (int64_t position : heldPositions) {
      int64_t dimension = indexMap[position];
      auto scalarType = RankedTensorType::get({}, indicesType.getElementType());
      auto scalar = [&](int64_t value) -> Value {
        return builder.create<stablehlo::ConstantOp>(
            loc, DenseElementsAttr::get(
                     scalarType, builder.getIntegerAttr(
                                     indicesType.getElementType(), value)));
      };
      Value low = scalar(0);
      Value high = scalar(operandShape[dimension] - 1);
      Value clamped = builder.create<stablehlo::ClampOp>(
          loc, low, positions[position], high);
      OwnedPosition split =
          buildOwnedPosition(context, operand, dimension, clamped);
      positions[position] = split.local;
      owned = owned ? builder.create<stablehlo::AndOp>(loc, owned, split.owned)
                          .getResult()
                    : split.owned;
    }
    localIndices = positions.size() == 1
                       ? positions.front()
                       : builder.create<stablehlo::ConcatenateOp>(
                             loc, positions, vectorDimension);

    // The ownership of each index vector, at the result's batch dimensions.
    if (!implicitVector) {
      SmallVector<int64_t> batchShape(indicesType.getShape());
      batchShape.erase(batchShape.begin() + vectorDimension);
      owned = builder.create<stablehlo::ReshapeOp>(
          loc, RankedTensorType::get(batchShape, builder.getI1Type()), owned);
    }
    SmallVector<int64_t> batchDimensions;
    for (int64_t dimension : llvm::seq(resultType.getRank()))
      if (!llvm::is_contained(numbers.getOffsetDims(), dimension))
        batchDimensions.push_back(dimension);
    owned = builder.create<stablehlo::BroadcastInDimOp>(
        loc, resultType.clone(builder.getI1Type()), owned,
        builder.getDenseI64ArrayAttr(batchDimensions));
  }

  // The local start indices are sorted only if the global ones were and no
  // dimension was split into device positions.
  Value local = builder.create<stablehlo::GatherOp>(
      loc, resultType, localOperand, localIndices, numbers,
      builder.getDenseI64ArrayAttr(sliceSizes),
      gather.getIndicesAreSorted() && heldPositions.empty());
  if (owned) {
    Value identity = builder.create<stablehlo::ConstantOp>(
        loc, getAdditiveIdentity(builder, resultType));
    local = builder.create<stablehlo::SelectOp>(loc, owned, local, identity);
  }
  return SmallVector<Value>{local};
}

} // namespace

void registerGatherKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = gatherAdmits;
  entry.lower = gatherLower;
  // A gather that reduces over no mesh digit is the same local gather on every
  // device, which Shardy lowers on any mesh. One that does is chosen by its
  // partial result instead (see selectBaseCase).
  entry.needsBaseCase = [](Operation *, ArrayRef<int64_t>) { return false; };
  entry.createsPartials = true;
  entry.admitsRejection =
      "this gather holds a dimension its base case can't gather on one "
      "device's tile: a sliced offset dimension, a collapsed dimension the "
      "indices don't index or that shares its mesh digits with the indices or "
      "the result, the index vector dimension, or a dimension held "
      "differently on the tensors it spans";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::GatherOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
