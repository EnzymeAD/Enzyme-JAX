#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

bool isNonSplatConstant(Operation *op) {
  auto constant = dyn_cast<stablehlo::ConstantOp>(op);
  return constant && !constant.getValue().isSplat();
}

// Lowers a dense literal whose device tile isn't one contiguous block of it,
// where a device-local digit is major to a held one.
//
// The literal is viewed with one dimension per digit of its tensor. Each held
// digit is sliced at the device's coordinate, and each device-local digit is
// taken whole. The literal stays one constant.
FailureOr<SmallVector<Value>> constantLower(LoweringContext &context,
                                            Operation *op,
                                            const TermAssignment &assignment,
                                            ValueRange) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto constant = cast<stablehlo::ConstantOp>(op);
  const TensorAssignment &tensor = assignment.outputs[0];
  assert(tensor.localOrder ==
             getNaturalLocalOrder(tensor.dims, tensor.layout) &&
         "the local tile's dimensions are the logical ones, in digit order");
  Type elementType =
      cast<RankedTensorType>(constant.getType()).getElementType();
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  Value zero = builder.create<stablehlo::ConstantOp>(
      loc, DenseElementsAttr::get(scalarType, builder.getI64IntegerAttr(0)));

  SmallVector<int64_t> digitShape, sliceShape;
  SmallVector<Value> starts;
  for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      digitShape.push_back(extent);
      if (std::optional<size_t> held = getHoldingMeshDigit(
              tensor, DigitPlace{(int64_t)dimension, (int64_t)digit})) {
        sliceShape.push_back(1);
        starts.push_back(context.deviceCoordinates[*held]);
      } else {
        sliceShape.push_back(extent);
        starts.push_back(zero);
      }
    }
  }

  Value literal =
      builder.create<stablehlo::ConstantOp>(loc, constant.getValue());
  Value digits = builder.create<stablehlo::ReshapeOp>(
      loc, RankedTensorType::get(digitShape, elementType), literal);
  Value slice = builder.create<stablehlo::DynamicSliceOp>(
      loc, RankedTensorType::get(sliceShape, elementType), digits, starts,
      builder.getDenseI64ArrayAttr(sliceShape));
  Value local = builder.create<stablehlo::ReshapeOp>(
      loc, getLocalType(tensor, elementType), slice);
  return SmallVector<Value>{local};
}

} // namespace

void registerConstantKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.lower = constantLower;
  registry.registerLoweringOnlyEntry(isNonSplatConstant, std::move(entry));
}

} // namespace mlir::enzyme::distributed
