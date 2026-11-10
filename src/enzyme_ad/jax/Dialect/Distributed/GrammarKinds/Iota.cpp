#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

bool isIotaDimensionStrided(Operation *op,
                            ArrayRef<int64_t> stridedDimensions) {
  return llvm::is_contained(
      stridedDimensions,
      (int64_t)cast<stablehlo::IotaOp>(op).getIotaDimension());
}

namespace {

// Builds each element's index along the iota dimension from its digits of that
// dimension. Only strided layouts reach it: Shardy would offset each device's
// iota by a contiguous block, which gives wrong values there.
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
  // Shardy lowers an iota correctly unless it is strided along its own
  // dimension.
  entry.needsBaseCase = isIotaDimensionStrided;
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::IotaOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
