#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"

#include "src/enzyme_ad/jax/Utils.h"

namespace mlir::enzyme::distributed {

void LocalTile::transpose(ArrayRef<int64_t> permutation) {
  if (llvm::is_sorted(permutation))
    return;
  // The reshapes since the last transpose, latest first, each read only by the
  // next, and the tile itself unread.
  SmallVector<Operation *> reshapes;
  Value current = value;
  while (auto reshape = current.getDefiningOp<stablehlo::ReshapeOp>()) {
    if (reshapes.empty() ? !current.use_empty() : !current.hasOneUse())
      break;
    reshapes.push_back(reshape);
    current = reshape.getOperand();
  }
  auto previous = current.getDefiningOp<stablehlo::TransposeOp>();
  bool unread = reshapes.empty() ? current.use_empty() : current.hasOneUse();
  SmallVector<int64_t> composed(permutation);
  if (previous && unread &&
      llvm::equal(previous.getType().getShape(), getShape())) {
    // Result dimension i is dimension permutation[i] of the earlier result,
    // which is dimension previous[permutation[i]] of the earlier operand.
    ArrayRef<int64_t> earlier = previous.getPermutation();
    for (int64_t &source : composed)
      source = earlier[source];
    value = previous.getOperand();
    for (Operation *reshape : reshapes)
      reshape->erase();
    previous.erase();
    if (llvm::is_sorted(composed))
      return;
  }
  SmallVector<int64_t> shape;
  for (int64_t source : composed)
    shape.push_back(getShape()[source]);
  value = builder.create<stablehlo::TransposeOp>(
      loc, type().clone(shape), value, builder.getDenseI64ArrayAttr(composed));
}

bool movesOnlyUnitDimensions(ArrayRef<int64_t> shape,
                             ArrayRef<int64_t> permutation) {
  SmallVector<int64_t> moved;
  for (int64_t source : permutation)
    if (shape[source] != 1)
      moved.push_back(source);
  return llvm::is_sorted(moved);
}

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
