#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

SlicePairs getGatherPairs(stablehlo::GatherOp gather) {
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  return getSlicePairs(gather.getType().getRank(), numbers.getOffsetDims(),
                       numbers.getCollapsedSliceDims(),
                       numbers.getOperandBatchingDims(),
                       numbers.getIndexVectorDim());
}

// Admits an assignment that holds, besides the dimensions every device reads
// the same way, only collapsed dimensions the start indices index:
// - a whole offset dimension the same way on the operand and the result;
// - a start indices batch dimension the same way on the indices and the
//   result, and on the operand for an explicit batch;
// - a collapsed dimension of the operand that the start indices index (N),
//   when addition has an identity on the element type (hasReductionIdentity),
//   on any mesh digit: gatherLower communicates over it.
// Sliced offset dimensions, collapsed dimensions the indices don't index and
// the index vector dimension stay unheld.
bool gatherAdmits(Operation *op, const TermAssignment &assignment) {
  auto gather = cast<stablehlo::GatherOp>(op);
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  const TensorAssignment &operand = assignment.inputs[0];
  const TensorAssignment &indices = assignment.inputs[1];
  const TensorAssignment &result = assignment.outputs[0];
  ArrayRef<int64_t> operandShape = gather.getOperand().getType().getShape();
  SlicePairs pairs = getGatherPairs(gather);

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
    if (!llvm::is_contained(numbers.getStartIndexMap(), collapsed) ||
        !hasReductionIdentity(gather->getResultTypes(),
                              stablehlo::ReduceOpKind::Add))
      return false;
  }
  return true;
}

// The same gather on the device's tiles, with the local slice sizes, and the
// collectives that the mesh digits holding an indexed collapsed dimension N of
// the operand need:
// - digits the indices hold too (an index batch dimension E, which the result
//   holds there as well), where one side moves (movesIndexSide):
//   - the table: it is all-gathered over them first, so each device reads
//     every row its own indices name;
//   - the index side: the indices are all-gathered over them, each device
//     gathers the rows it owns for every index vector along them, masked as
//     below, and a reduce-scatter sums the result and returns each device its
//     own index vectors;
// - any other digit: masked. The start index along N is clamped as the global
//   gather clamps it and then split into the device's position
//   (splitStartIndices). The gather reads the owning device's local row,
//   every device that doesn't own it selects the additive identity instead,
//   and an all-reduce over these digits sums the result. A select rather than
//   a multiply keeps a NaN or an infinity on another device's row out of the
//   sum.
FailureOr<SmallVector<Value>> gatherLower(LoweringContext &context,
                                          Operation *op,
                                          const TermAssignment &assignment,
                                          ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto gather = cast<stablehlo::GatherOp>(op);
  stablehlo::GatherDimensionNumbersAttr numbers = gather.getDimensionNumbers();
  const TensorAssignment &result = assignment.outputs[0];
  Type elementType = gather.getType().getElementType();
  Type indexType = gather.getStartIndices().getType().getElementType();
  Value localOperand = localInputs[0];
  Value localIndices = localInputs[1];
  ArrayRef<int64_t> operandShape = gather.getOperand().getType().getShape();

  // The digits of N that the indices share, and those of N alone.
  SmallVector<size_t> sharedDigits, reducedDigits;
  for (auto [meshDigit, place] : llvm::enumerate(assignment.inputs[0].layout))
    if (place &&
        llvm::is_contained(numbers.getCollapsedSliceDims(), place->dimension))
      (assignment.inputs[1].layout[meshDigit] ? sharedDigits : reducedDigits)
          .push_back(meshDigit);

  // The operand, indices and result as the local gather reads and writes them:
  // the side that moves is replicated over the shared digits, and with the
  // index side moving the result is summed over them too.
  TensorAssignment operand = assignment.inputs[0];
  TensorAssignment indices = assignment.inputs[1];
  TensorAssignment written = result;
  bool indexSideMoves =
      !sharedDigits.empty() &&
      movesIndexSide(SmallVector<Type>{getLocalType(operand, elementType)},
                     SmallVector<Type>{getLocalType(indices, indexType),
                                       getLocalType(result, elementType)});
  for (size_t meshDigit : sharedDigits) {
    if (indexSideMoves) {
      indices.layout[meshDigit] = std::nullopt;
      written.layout[meshDigit] = std::nullopt;
      reducedDigits.push_back(meshDigit);
    } else {
      operand.layout[meshDigit] = std::nullopt;
    }
  }
  llvm::sort(reducedDigits);
  // Replicates `local`, laid out as `from`, as `to`.
  auto replicate = [&](const TensorAssignment &from, TensorAssignment &to,
                       Value &local, Type type) -> LogicalResult {
    if (sameTensorAssignment(from, to))
      return success();
    to.localOrder = getNaturalLocalOrder(to.dims, to.layout);
    FailureOr<Value> gathered =
        buildRelayoutCollective(builder, loc, context.mesh, assignment.mesh,
                                from, to, local, getLocalType(to, type));
    if (failed(gathered))
      return failure();
    local = *gathered;
    return success();
  };
  if (failed(replicate(assignment.inputs[0], operand, localOperand,
                       elementType)) ||
      failed(replicate(assignment.inputs[1], indices, localIndices, indexType)))
    return failure();
  if (indexSideMoves)
    written.localOrder = getNaturalLocalOrder(written.dims, written.layout);
  RankedTensorType resultType = getLocalType(written, elementType);
  auto localOperandType = cast<RankedTensorType>(localOperand.getType());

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
  for (auto [position, dimension] : llvm::enumerate(indexMap))
    if (llvm::is_contained(numbers.getCollapsedSliceDims(), dimension) &&
        holdsDimension(operand, dimension))
      heldPositions.push_back(position);

  Value owned;
  if (!heldPositions.empty()) {
    SplitStartIndices split = splitStartIndices(
        context, operand, operandShape, indexMap, heldPositions, localIndices,
        numbers.getIndexVectorDim(), /*ownsOnlyInRange=*/false);
    localIndices = joinStartIndices(context, split);

    // The ownership of each index vector, at the result's batch dimensions.
    owned = split.owned;
    if (split.indexVectorDim != split.indicesType.getRank()) {
      SmallVector<int64_t> batchShape(split.indicesType.getShape());
      batchShape.erase(batchShape.begin() + split.indexVectorDim);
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
        loc, getReductionIdentity(resultType, stablehlo::ReduceOpKind::Add));
    local = builder.create<stablehlo::SelectOp>(loc, owned, local, identity);
  }
  if (!reducedDigits.empty()) {
    std::shared_ptr<Region> sum =
        buildReductionBody(stablehlo::ReduceOpKind::Add, elementType);
    FailureOr<Value> reduced = buildRelayoutCollective(
        builder, loc, context.mesh, assignment.mesh, written, result, local,
        getLocalType(result, elementType),
        RelayoutReduction(reducedDigits, *sum));
    if (failed(reduced))
      return failure();
    local = *reduced;
  }
  return SmallVector<Value>{local};
}

} // namespace

void registerGatherKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = gatherAdmits;
  entry.lower = gatherLower;
  // A gather that holds no indexed collapsed dimension on the mesh is the
  // same local gather on every device, which Shardy lowers on any mesh. One
  // that does communicates over it (selectsLoweringOnlyBaseCase).
  entry.needsBaseCase = [](Operation *, ArrayRef<int64_t>) { return false; };
  // The indexed collapsed dimensions, which Shardy's rule makes reductions.
  entry.terminalFactors = [](Operation *op, sdy::OpShardingRuleAttr rule) {
    stablehlo::GatherDimensionNumbersAttr numbers =
        cast<stablehlo::GatherOp>(op).getDimensionNumbers();
    SmallVector<int64_t> factors;
    for (int64_t dimension : numbers.getCollapsedSliceDims())
      if (llvm::is_contained(numbers.getStartIndexMap(), dimension))
        llvm::append_range(factors, rule.getOperandMapping(0)
                                        .getDimMappings()[dimension]
                                        .getFactorIndices());
    return factors;
  };
  entry.admitsRejection =
      "this gather holds a dimension its base case can't gather on one "
      "device's tile: a sliced offset dimension, a collapsed dimension the "
      "indices don't index or whose element type has no zero, the index "
      "vector dimension, or a dimension held differently on the tensors it "
      "spans";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::GatherOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
