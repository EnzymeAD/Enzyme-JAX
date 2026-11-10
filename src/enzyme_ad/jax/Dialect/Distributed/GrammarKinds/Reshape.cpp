#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

// One entry of a tensor's digit sequence: a digit's extent and the mesh digit
// that holds it, or nullopt for a digit that stays on the device.
using HeldDigit = std::pair<int64_t, std::optional<size_t>>;

// The digits of `tensor` in global order, flattened across its dimensions.
// Digits of extent 1 are dropped, and adjacent device-local digits are merged
// into one, since a device's local tile is a single block over them.
SmallVector<HeldDigit> getDigitSequence(const TensorAssignment &tensor) {
  SmallVector<HeldDigit> sequence;
  for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      if (extent == 1)
        continue;
      auto held = llvm::find(tensor.layout,
                             DigitPlace{(int64_t)dimension, (int64_t)digit});
      std::optional<size_t> meshDigit;
      if (held != tensor.layout.end())
        meshDigit = held - tensor.layout.begin();
      if (!meshDigit && !sequence.empty() && !sequence.back().second)
        sequence.back().first *= extent;
      else
        sequence.push_back({extent, meshDigit});
    }
  }
  return sequence;
}

// A reshape keeps the global row-major order of its elements, so a device's
// tile of the result is a reshape of its tile of the operand exactly when both
// sides place the same mesh digits at the same positions of that order.
bool reshapeAdmits(Operation *op, const TermAssignment &assignment) {
  return getDigitSequence(assignment.inputs[0]) ==
         getDigitSequence(assignment.outputs[0]);
}

FailureOr<SmallVector<Value>> reshapeLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  Type elementType =
      cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
  Value reshaped = context.builder.create<stablehlo::ReshapeOp>(
      context.loc, getLocalType(assignment.outputs[0], elementType),
      localInputs[0]);
  return SmallVector<Value>{reshaped};
}

} // namespace

void registerReshapeKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = reshapeAdmits;
  entry.lower = reshapeLower;
  entry.admitsRejection =
      "the digits of this reshape's operand and result don't line up, so one "
      "device's tile isn't a reshape of its operand's";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::ReshapeOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
