#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

// Admits an assignment that holds only full-extent dimensions (slice size equal
// to the operand's size), each the same way on the operand and the result:
// every mesh digit sits at the same extent and stride on both sides, so a
// device's result tile is its whole operand tile there. Shardy's rule treats
// those dimensions as pass-through and the sliced ones as need-replication.
bool dynamicSliceAdmits(Operation *op, const TermAssignment &assignment) {
  auto slice = cast<stablehlo::DynamicSliceOp>(op);
  const TensorAssignment &operand = assignment.inputs[0];
  const TensorAssignment &result = assignment.outputs[0];
  ArrayRef<int64_t> operandShape = slice.getOperand().getType().getShape();
  // Per mesh digit, the extent and stride of the digit of `dimension` that
  // `tensor` holds it on. How the unheld digits split the rest doesn't matter,
  // since the local tile keeps them in natural order.
  auto heldOn = [](const TensorAssignment &tensor, int64_t dimension) {
    return llvm::map_to_vector(
        tensor.layout,
        [&](std::optional<DigitPlace> place)
            -> std::optional<std::pair<int64_t, int64_t>> {
          if (!place || place->dimension != dimension)
            return std::nullopt;
          return std::pair(getDigitExtent(tensor, *place),
                           getDigitWeight(tensor, *place));
        });
  };
  for (auto [dimension, size] : llvm::enumerate(slice.getSliceSizes())) {
    if (size != operandShape[dimension]) {
      if (holdsDimension(operand, dimension) ||
          holdsDimension(result, dimension))
        return false;
    } else if (heldOn(operand, dimension) != heldOn(result, dimension)) {
      return false;
    }
  }
  return true;
}

// The same dynamic_slice on the device's tile, with the local slice sizes. On a
// held full-extent dimension the start index clamps to 0 both globally and
// locally, so the slice keeps the whole tile there.
FailureOr<SmallVector<Value>>
dynamicSliceLower(LoweringContext &context, Operation *op,
                  const TermAssignment &assignment, ValueRange localInputs) {
  auto slice = cast<stablehlo::DynamicSliceOp>(op);
  RankedTensorType localType =
      getLocalType(assignment.outputs[0], slice.getType().getElementType());
  Value local = context.builder.create<stablehlo::DynamicSliceOp>(
      context.loc, localInputs.front(), localInputs.drop_front(),
      localType.getShape());
  return SmallVector<Value>{local};
}

} // namespace

void registerDynamicSliceKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = dynamicSliceAdmits;
  entry.lower = dynamicSliceLower;
  entry.admitsRejection =
      "this dynamic_slice holds a sliced dimension, or a full-extent dimension "
      "differently on its operand and result, which its base case can't slice "
      "on one device's tile; the search must keep sliced dimensions local";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::DynamicSliceOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
