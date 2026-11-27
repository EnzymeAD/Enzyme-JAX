#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"

#include "src/enzyme_ad/jax/Utils.h"

namespace mlir::enzyme::distributed {

Value buildSplat(OpBuilder &builder, Location loc, RankedTensorType type,
                 int64_t value) {
  return builder.create<stablehlo::ConstantOp>(
      loc, cast<ElementsAttr>(makeAttr(type, value)));
}

Value buildParityPredicate(OpBuilder &builder, Location loc, Value index,
                           int64_t expected) {
  auto indexType = cast<RankedTensorType>(index.getType());
  Value two = buildSplat(builder, loc, indexType, 2);
  Value parity = builder.create<stablehlo::RemOp>(loc, index, two);
  Value wanted = buildSplat(builder, loc, indexType, expected);
  return builder.create<stablehlo::CompareOp>(
      loc, parity, wanted, stablehlo::ComparisonDirection::EQ);
}

Value buildUnitSlice(OpBuilder &builder, Location loc, Value value,
                     int64_t dimension, int64_t start) {
  auto type = cast<RankedTensorType>(value.getType());
  int64_t rank = type.getRank();
  SmallVector<int64_t> starts(rank, 0), limits(type.getShape());
  starts[dimension] = start;
  limits[dimension] = start + 1;
  return builder.create<stablehlo::SliceOp>(
      loc, value, builder.getDenseI64ArrayAttr(starts),
      builder.getDenseI64ArrayAttr(limits),
      builder.getDenseI64ArrayAttr(SmallVector<int64_t>(rank, 1)));
}

TensorAssignment withDigitPerLocalDimension(const TensorAssignment &tensor) {
  TensorAssignment digits{tensor.dims, tensor.layout, {}};
  for (DigitPlace place : getLocalDigits(tensor))
    digits.localOrder.push_back({place});
  return digits;
}

SmallVector<int64_t> getLocalDigitShape(const TensorAssignment &tensor) {
  return llvm::map_to_vector(getLocalDigits(tensor), [&](DigitPlace place) {
    return getDigitExtent(tensor, place);
  });
}

} // namespace mlir::enzyme::distributed
