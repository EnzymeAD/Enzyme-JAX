#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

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
// - inserted window dimensions the indices index (N), on mesh digits that
//   hold nothing of the indices or the updates;
// - index batch dimensions that aren't explicit batch dimensions (E), on mesh
//   digits that hold nothing of the inputs, when the combiner is a reduction
//   with an identity on every input's element type. The op reduces over them.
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
    // A held E: every update must reach the leader's identity-filled tile, so
    // the inputs hold none of E's mesh digits. This also keeps N's mesh
    // digits apart from the indices and updates, since every other update
    // dimension is held as an input dimension is.
    for (auto [meshDigit, place] : llvm::enumerate(update.layout))
      if (place && place->dimension == updateDimension &&
          input.layout[meshDigit])
        return false;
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
// - Held E: the op reduces over E's mesh digits. The device at coordinate 0
//   on all of them (the leader) scatters into the inputs; every other device
//   scatters into the combiner's identity, so that combining the results
//   counts each input element once. The result is partial, of the combiner's
//   kind.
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
  const TensorAssignment &input = assignment.inputs[0];
  const TensorAssignment &update = assignment.inputs[count + 1];
  SmallVector<Value> inputs(localInputs.take_front(count));
  Value indices = localInputs[count];
  ValueRange updates = localInputs.drop_front(count + 1);
  ArrayRef<int64_t> inputShape =
      cast<RankedTensorType>(scatter.getInputs()[0].getType()).getShape();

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

  // The mesh digits the op reduces over: those holding E, which the updates
  // hold and the inputs don't.
  Value leader, zero;
  for (auto [meshDigit, place] : llvm::enumerate(update.layout)) {
    if (!place || input.layout[meshDigit])
      continue;
    if (!zero)
      zero = builder.create<stablehlo::ConstantOp>(
          loc, DenseElementsAttr::get(
                   RankedTensorType::get({}, builder.getI64Type()),
                   builder.getI64IntegerAttr(0)));
    Value first = builder.create<stablehlo::CompareOp>(
        loc, context.deviceCoordinates[meshDigit], zero,
        stablehlo::ComparisonDirection::EQ);
    leader =
        leader
            ? builder.create<stablehlo::AndOp>(loc, leader, first).getResult()
            : first;
  }
  if (leader) {
    stablehlo::ReduceOpKind kind = stablehlo::classifyReduceBlockKind(
        scatter.getUpdateComputation().front());
    for (Value &local : inputs) {
      Value identity = builder.create<stablehlo::ConstantOp>(
          loc,
          getReductionIdentity(cast<RankedTensorType>(local.getType()), kind));
      local = builder.create<stablehlo::SelectOp>(loc, leader, local, identity);
    }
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
  return SmallVector<Value>(local.getResults());
}

} // namespace

void registerScatterKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = scatterAdmits;
  entry.lower = scatterLower;
  // A held N reads each index's owner from the layout, where Shardy's lowering
  // assumes a contiguous one on a mesh numbered row-major. A held E reduces
  // over its mesh digits, which selects this entry instead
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
  entry.createsPartials = true;
  entry.admitsRejection =
      "this scatter holds a dimension its base case can't scatter on one "
      "device's tile: a sliced update window dimension, an inserted dimension "
      "the indices don't index or that shares its mesh digits with the "
      "updates, the index vector dimension, an index batch dimension whose "
      "combiner has no identity or that shares its mesh digits with the "
      "inputs, or a dimension held differently on the tensors it spans";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::ScatterOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
