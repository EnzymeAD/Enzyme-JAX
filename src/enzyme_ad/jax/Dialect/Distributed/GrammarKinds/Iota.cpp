#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

bool isIotaDimensionHeld(Operation *op, ArrayRef<int64_t> heldDimensions) {
  return llvm::is_contained(
      heldDimensions, (int64_t)cast<stablehlo::IotaOp>(op).getIotaDimension());
}

namespace {

// Builds each element's index along the iota dimension from its digits of that
// dimension, reading the device's coordinates for the held ones. Shardy's
// offset is right only for a contiguous layout on a mesh numbered row-major,
// and this is right for any layout on any mesh.
FailureOr<SmallVector<Value>> iotaLower(LoweringContext &context, Operation *op,
                                        const TermAssignment &assignment,
                                        ValueRange) {
  OpBuilder &builder = context.builder;
  auto iota = cast<stablehlo::IotaOp>(op);
  const TensorAssignment &tensor = assignment.outputs[0];
  auto localType = getLocalType(tensor, iota.getType().getElementType());
  Value index = buildIndexFromDigits(
      context, tensor, localType.clone(builder.getI64Type()),
      getDimensionWeights(tensor, iota.getIotaDimension()));
  if (index.getType() != localType)
    index = builder.create<stablehlo::ConvertOp>(context.loc, localType, index);
  return SmallVector<Value>{index};
}

} // namespace

void registerIotaKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.lower = iotaLower;
  // An iota held only along other dimensions is the same local iota on every
  // device, which Shardy lowers on any mesh.
  entry.needsBaseCase = isIotaDimensionHeld;
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::IotaOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
