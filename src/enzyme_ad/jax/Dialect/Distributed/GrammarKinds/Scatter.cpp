#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/IR/IRMapping.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

// The inserted window dimensions of `scatter` that its indices index, as
// positions in the index vector.
SmallVector<int64_t> getIndexedInsertedPositions(stablehlo::ScatterOp scatter) {
  stablehlo::ScatterDimensionNumbersAttr numbers =
      scatter.getScatterDimensionNumbers();
  SmallVector<int64_t> positions;
  for (auto [position, dimension] :
       llvm::enumerate(numbers.getScatterDimsToOperandDims()))
    if (llvm::is_contained(numbers.getInsertedWindowDims(), dimension))
      positions.push_back(position);
  return positions;
}

// Admits an assignment that holds, besides the dimensions every device reads
// the same way, only:
// - inserted window dimensions the indices index (N);
// - index batch dimensions that aren't explicit batch dimensions (E), when
//   the combiner is a reduction with an identity on every input's element
//   type. The op reduces over their mesh digits, or on a digit that holds N
//   too may gather the indices and updates over it instead.
// The dimensions every device reads the same way are whole update window
// dimensions, held the same way on the inputs, updates and results, and
// explicit batch dimensions, held the same way on the inputs, indices and
// updates. Every input, update and result is held as the first of its kind.
// Sliced window dimensions, inserted dimensions the indices don't index and
// the index vector dimension stay unheld.
bool scatterAdmits(Operation *op, const TermAssignment &assignment) {
  auto scatter = cast<stablehlo::ScatterOp>(op);
  stablehlo::ScatterDimensionNumbersAttr numbers =
      scatter.getScatterDimensionNumbers();
  int64_t count = scatter.getInputs().size();
  ArrayRef<TensorAssignment> inputs =
      ArrayRef(assignment.inputs).take_front(count);
  const TensorAssignment &indices = assignment.inputs[count];
  ArrayRef<TensorAssignment> updates =
      ArrayRef(assignment.inputs).drop_front(count + 1);
  const TensorAssignment &input = inputs.front();
  const TensorAssignment &update = updates.front();
  auto inputType = cast<RankedTensorType>(scatter.getInputs()[0].getType());
  auto updateType = cast<RankedTensorType>(scatter.getUpdates()[0].getType());

  auto heldAlike = [](const TensorAssignment &lhs,
                      const TensorAssignment &rhs) {
    return llvm::all_of(llvm::seq<int64_t>(lhs.dims.size()),
                        [&](int64_t dimension) {
                          return getDimensionHolding(lhs, dimension) ==
                                 getDimensionHolding(rhs, dimension);
                        });
  };
  for (int64_t i : llvm::seq(count))
    if (!heldAlike(inputs[i], input) ||
        !heldAlike(assignment.outputs[i], input) ||
        !heldAlike(updates[i], update))
      return false;

  SlicePairs pairs = getSlicePairs(
      updateType.getRank(), numbers.getUpdateWindowDims(),
      numbers.getInsertedWindowDims(), numbers.getInputBatchingDims(),
      numbers.getIndexVectorDim());
  for (auto [inputDimension, updateDimension] : pairs.offsets) {
    if (updateType.getDimSize(updateDimension) !=
        inputType.getDimSize(inputDimension)) {
      if (holdsDimension(input, inputDimension) ||
          holdsDimension(update, updateDimension))
        return false;
    } else if (getDimensionHolding(input, inputDimension) !=
               getDimensionHolding(update, updateDimension)) {
      return false;
    }
  }
  for (auto [indicesDimension, updateDimension] : pairs.batches) {
    auto holding = getDimensionHolding(indices, indicesDimension);
    if (holding != getDimensionHolding(update, updateDimension))
      return false;
    ArrayRef<int64_t> batchingDims = numbers.getScatterIndicesBatchingDims();
    const auto *batching = llvm::find(batchingDims, indicesDimension);
    if (batching != batchingDims.end()) {
      if (holding !=
          getDimensionHolding(
              input,
              numbers.getInputBatchingDims()[batching - batchingDims.begin()]))
        return false;
      continue;
    }
    if (!holdsDimension(update, updateDimension))
      continue;
    stablehlo::ReduceOpKind kind = stablehlo::classifyReduceBlockKind(
        scatter.getUpdateComputation().front());
    if (!hasReductionIdentity(scatter.getInputs().getTypes(), kind))
      return false;
  }
  if (numbers.getIndexVectorDim() <
          scatter.getScatterIndices().getType().getRank() &&
      holdsDimension(indices, numbers.getIndexVectorDim()))
    return false;
  for (int64_t inserted : numbers.getInsertedWindowDims())
    if (holdsDimension(input, inserted) &&
        !llvm::is_contained(numbers.getScatterDimsToOperandDims(), inserted))
      return false;
  return true;
}

// The same scatter on the device's tiles, its update window the local
// updates' window.
// - Held N: each start index along N is split into the device's position
//   (splitStartIndices). Where the device doesn't own the row, or the index
//   lies outside N so the global scatter skips it, the start becomes the
//   tile's size along N, out of range, so the local scatter skips the update
//   window as the global one skips it on every device but the owner.
// - Held E: on digits that hold N too, one side moves (movesIndexSide):
//   - the index side: the indices and updates are all-gathered over them, and
//     each device scatters the updates that land in its own rows, as for N
//     alone;
//   - the table: the op reduces over them, as over E alone below, with the
//     identity widened to every row of N along them, so the device can
//     scatter into any row, and the collective reduce-scatters, returning
//     each device its own rows.
//   Over E alone the op reduces: each device scatters its updates into the
//   combiner's identity, an all-reduce combines the devices' contributions,
//   and the device's input tile is combined in after, so each input element
//   counts once.
FailureOr<SmallVector<Value>> scatterLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto scatter = cast<stablehlo::ScatterOp>(op);
  stablehlo::ScatterDimensionNumbersAttr numbers =
      scatter.getScatterDimensionNumbers();
  int64_t count = scatter.getInputs().size();
  SmallVector<Value> inputs(localInputs.take_front(count));
  Value indices = localInputs[count];
  SmallVector<Value> updates(localInputs.drop_front(count + 1));
  ArrayRef<int64_t> inputShape =
      cast<RankedTensorType>(scatter.getInputs()[0].getType()).getShape();
  stablehlo::ReduceOpKind kind = stablehlo::classifyReduceBlockKind(
      scatter.getUpdateComputation().front());

  // The mesh digits holding E and N, and the updates as the local scatter
  // reads them: replicated over those digits when the index side moves there.
  TensorAssignment update = assignment.inputs[count + 1];
  SmallVector<size_t> sharedDigits;
  for (auto [meshDigit, place] : llvm::enumerate(update.layout)) {
    std::optional<DigitPlace> held = assignment.inputs[0].layout[meshDigit];
    if (place && held &&
        llvm::is_contained(numbers.getInsertedWindowDims(), held->dimension))
      sharedDigits.push_back(meshDigit);
  }
  SmallVector<Type> indexTiles{indices.getType()};
  llvm::append_range(indexTiles, ValueRange(updates).getTypes());
  if (!sharedDigits.empty() &&
      movesIndexSide(ValueRange(inputs).getTypes(), indexTiles)) {
    // Replicates the local value of input `position` over the shared digits.
    auto replicate = [&](int64_t position, Value &local) -> LogicalResult {
      const TensorAssignment &from = assignment.inputs[position];
      TensorAssignment to = from;
      for (size_t meshDigit : sharedDigits)
        to.layout[meshDigit] = std::nullopt;
      to.localOrder = getNaturalLocalOrder(to.dims, to.layout);
      FailureOr<Value> gathered = buildRelayoutCollective(
          builder, loc, context.mesh, assignment.mesh, from, to, local,
          getLocalType(
              to, cast<RankedTensorType>(local.getType()).getElementType()));
      if (failed(gathered))
        return failure();
      local = *gathered;
      return success();
    };
    if (failed(replicate(count, indices)))
      return failure();
    for (auto [i, local] : llvm::enumerate(updates))
      if (failed(replicate(count + 1 + i, local)))
        return failure();
    for (size_t meshDigit : sharedDigits)
      update.layout[meshDigit] = std::nullopt;
  }

  // The mesh digits holding E, which the updates hold and the inputs don't
  // hold or hold N on, and the inputs as the local scatter writes them, with
  // the digits holding both widened.
  TensorAssignment input = assignment.inputs[0];
  SmallVector<size_t> reducedDigits;
  for (auto [meshDigit, place] : llvm::enumerate(update.layout)) {
    std::optional<DigitPlace> held = assignment.inputs[0].layout[meshDigit];
    if (!place || (held && !llvm::is_contained(numbers.getInsertedWindowDims(),
                                               held->dimension)))
      continue;
    reducedDigits.push_back(meshDigit);
    input.layout[meshDigit] = std::nullopt;
  }
  input.localOrder = getNaturalLocalOrder(input.dims, input.layout);
  SmallVector<Value> tiles(inputs);
  if (!reducedDigits.empty())
    for (Value &local : inputs) {
      Type elementType =
          cast<RankedTensorType>(local.getType()).getElementType();
      local = builder.create<stablehlo::ConstantOp>(
          loc, getReductionIdentity(getLocalType(input, elementType), kind));
    }

  ArrayRef<int64_t> indexMap = numbers.getScatterDimsToOperandDims();
  SmallVector<int64_t> heldPositions;
  for (int64_t position : getIndexedInsertedPositions(scatter))
    if (holdsDimension(input, indexMap[position]))
      heldPositions.push_back(position);
  if (!heldPositions.empty()) {
    SplitStartIndices split = splitStartIndices(
        context, input, inputShape, indexMap, heldPositions, indices,
        numbers.getIndexVectorDim(), /*ownsOnlyInRange=*/true);
    // One start out of range skips the whole update window.
    int64_t position = heldPositions.front();
    Value &start = split.positions[position];
    auto startType = cast<RankedTensorType>(start.getType());
    Value outOfRange = builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(
                 startType, builder.getIntegerAttr(
                                startType.getElementType(),
                                cast<RankedTensorType>(inputs.front().getType())
                                    .getDimSize(indexMap[position]))));
    start = builder.create<stablehlo::SelectOp>(loc, split.owned, start,
                                                outOfRange);
    indices = joinStartIndices(context, split);
  }

  // Splitting indices into device positions keeps them neither sorted nor
  // unique: the starts of other devices' rows all become one out-of-range
  // start.
  auto local = builder.create<stablehlo::ScatterOp>(
      loc, TypeRange(ValueRange(inputs)), inputs, indices, updates, numbers,
      scatter.getIndicesAreSorted() && heldPositions.empty(),
      scatter.getUniqueIndices() && heldPositions.empty());
  IRMapping mapping;
  scatter.getUpdateComputation().cloneInto(&local.getUpdateComputation(),
                                           mapping);
  if (reducedDigits.empty())
    return SmallVector<Value>(local.getResults());

  SmallVector<Value> results;
  for (auto [result, output, tile] :
       llvm::zip_equal(local.getResults(), assignment.outputs, tiles)) {
    auto tileType = cast<RankedTensorType>(tile.getType());
    std::shared_ptr<Region> body =
        buildReductionBody(kind, tileType.getElementType());
    FailureOr<Value> combined = buildRelayoutCollective(
        builder, loc, context.mesh, assignment.mesh, input, output, result,
        tileType, RelayoutReduction(reducedDigits, *body));
    if (failed(combined))
      return failure();
    results.push_back(stablehlo::CreateReductionOpGeneral(builder, loc, kind,
                                                          tile, *combined));
  }
  return results;
}

} // namespace

void registerScatterKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = scatterAdmits;
  entry.lower = scatterLower;
  // A held N reads each index's owner from the layout, where Shardy's lowering
  // assumes a contiguous one on a mesh numbered row-major. A held E reduces
  // over its mesh digits, which selects this entry too
  // (selectsLoweringOnlyBaseCase). Any other held dimension is the same local
  // scatter on every device, which Shardy lowers on any mesh.
  entry.needsBaseCase = [](Operation *op, ArrayRef<int64_t> heldDimensions) {
    auto scatter = cast<stablehlo::ScatterOp>(op);
    ArrayRef<int64_t> indexMap =
        scatter.getScatterDimensionNumbers().getScatterDimsToOperandDims();
    return llvm::any_of(
        getIndexedInsertedPositions(scatter), [&](int64_t position) {
          return llvm::is_contained(heldDimensions, indexMap[position]);
        });
  };
  // The index batch dimensions, the reduction factors on no input dimension,
  // which Shardy's rule makes reductions for a combiner it recognizes.
  entry.terminalFactors = [](Operation *, sdy::OpShardingRuleAttr rule) {
    ArrayRef<sdy::DimMappingAttr> input =
        rule.getOperandMapping(0).getDimMappings();
    SmallVector<int64_t> factors;
    for (int64_t factor : rule.getReductionFactors())
      if (llvm::none_of(input, [&](sdy::DimMappingAttr dimension) {
            return llvm::is_contained(dimension.getFactorIndices(), factor);
          }))
        factors.push_back(factor);
    return factors;
  };
  entry.admitsRejection =
      "this scatter holds a dimension its base case can't scatter on one "
      "device's tile: a sliced update window dimension, an inserted dimension "
      "the indices don't index, the index vector dimension, an index batch "
      "dimension whose combiner has no identity, or a dimension held "
      "differently on the tensors it spans";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::ScatterOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
