#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"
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
      std::optional<size_t> meshDigit = getHoldingMeshDigit(
          tensor, DigitPlace{(int64_t)dimension, (int64_t)digit});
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

// A reshape's sharding rule, read off the row-major order of elements that a
// reshape keeps. axis::alignExtents cuts that order into pieces, major first,
// and each piece gives factors:
// - a piece that is one digit of both shapes is one pass-through factor on
//   both tensors: a device's block along it reshapes to its block of the
//   result;
// - a piece the two shapes cut differently (5*2 against 2*5) gives one
//   need-replication factor per slice, on that slice's tensor only, since no
//   sharding of one side lines up with the other;
// - a size-1 dimension, which is in no piece, gets a size-1 need-replication
//   factor of its own.
// Factors are added piece by piece, major first, so each dimension's factors
// multiply to its size.
//
// The rule is built here because Shardy's registry rule for reshape gives a
// differently cut stretch one permutation factor sized from the operand, so a
// result dimension's factors would not multiply to its size.
//
// Null for a reshape of dynamic or empty shape, which is left undescribed.
sdy::OpShardingRuleAttr reshapeShardingRule(Operation *op) {
  auto reshape = cast<stablehlo::ReshapeOp>(op);
  RankedTensorType operandType = reshape.getOperand().getType();
  RankedTensorType resultType = reshape.getType();
  if (!operandType.hasStaticShape() || !resultType.hasStaticShape() ||
      operandType.getNumElements() == 0)
    return {};
  SmallVector<uint64_t> operandExtents(operandType.getShape());
  SmallVector<uint64_t> resultExtents(resultType.getShape());

  sdy::OpShardingRuleBuilder builder(op);
  for (const axis::ExtentPiece &piece :
       axis::alignExtents(operandExtents, resultExtents)) {
    if (piece.aligned()) {
      builder.addFactor({(int64_t)piece.lhs.front().extentIdx},
                        {(int64_t)piece.rhs.front().extentIdx}, piece.extent());
      continue;
    }
    for (const axis::SplitExtentSlice &slice : piece.lhs)
      builder.addFactor({(int64_t)slice.extentIdx}, {sdy::kNullDim},
                        slice.subExtent, sdy::FactorType::kNeedReplication);
    for (const axis::SplitExtentSlice &slice : piece.rhs)
      builder.addFactor({sdy::kNullDim}, {(int64_t)slice.extentIdx},
                        slice.subExtent, sdy::FactorType::kNeedReplication);
  }
  for (auto [dimension, extent] : llvm::enumerate(operandExtents))
    if (extent == 1)
      builder.addFactor({(int64_t)dimension}, {sdy::kNullDim}, 1,
                        sdy::FactorType::kNeedReplication);
  for (auto [dimension, extent] : llvm::enumerate(resultExtents))
    if (extent == 1)
      builder.addFactor({sdy::kNullDim}, {(int64_t)dimension}, 1,
                        sdy::FactorType::kNeedReplication);
  return builder.build();
}

} // namespace

void registerReshapeKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = reshapeAdmits;
  entry.lower = reshapeLower;
  entry.retypeOnContiguous = true;
  entry.shardingRule = reshapeShardingRule;
  entry.admitsRejection =
      "the digits of this reshape's operand and result don't line up, so one "
      "device's tile isn't a reshape of its operand's";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::ReshapeOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
