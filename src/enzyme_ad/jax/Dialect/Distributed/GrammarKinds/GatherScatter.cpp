#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::enzyme::distributed {

SlicePairs getSlicePairs(int64_t slicesRank, ArrayRef<int64_t> offsetDims,
                         ArrayRef<int64_t> collapsedDims,
                         ArrayRef<int64_t> operandBatchingDims,
                         int64_t indexVectorDim) {
  SlicePairs pairs;
  int64_t operandDimension = 0;
  int64_t indicesDimension = 0;
  for (int64_t slicesDimension : llvm::seq(slicesRank)) {
    if (llvm::is_contained(offsetDims, slicesDimension)) {
      while (llvm::is_contained(collapsedDims, operandDimension) ||
             llvm::is_contained(operandBatchingDims, operandDimension))
        ++operandDimension;
      pairs.offsets.push_back({operandDimension++, slicesDimension});
      continue;
    }
    if (indicesDimension == indexVectorDim)
      ++indicesDimension;
    pairs.batches.push_back({indicesDimension++, slicesDimension});
  }
  return pairs;
}

SplitStartIndices
splitStartIndices(LoweringContext &context, const TensorAssignment &operand,
                  ArrayRef<int64_t> operandShape, ArrayRef<int64_t> indexMap,
                  ArrayRef<int64_t> splitPositions, Value localIndices,
                  int64_t indexVectorDim, bool ownsOnlyInRange) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  SplitStartIndices split;
  split.indexVectorDim = indexVectorDim;
  split.indicesType = cast<RankedTensorType>(localIndices.getType());

  int64_t widest = 0;
  for (int64_t position : splitPositions)
    widest = std::max(widest, operandShape[indexMap[position]]);
  Type indexType = split.indicesType.getElementType();
  if (!llvm::isIntN(indexType.getIntOrFloatBitWidth(), widest)) {
    split.indicesType = split.indicesType.clone(builder.getI64Type());
    localIndices = builder.create<stablehlo::ConvertOp>(loc, split.indicesType,
                                                        localIndices);
  }
  bool implicitVector = indexVectorDim == split.indicesType.getRank();

  // The start indices, one index vector position at a time.
  for (int64_t position : llvm::seq<int64_t>(indexMap.size())) {
    if (implicitVector || indexMap.size() == 1) {
      split.positions.push_back(localIndices);
      continue;
    }
    SmallVector<int64_t> start(split.indicesType.getRank(), 0);
    SmallVector<int64_t> limit(split.indicesType.getShape());
    start[indexVectorDim] = position;
    limit[indexVectorDim] = position + 1;
    split.positions.push_back(builder.create<stablehlo::SliceOp>(
        loc, localIndices, start, limit,
        SmallVector<int64_t>(split.indicesType.getRank(), 1)));
  }

  auto scalarType =
      RankedTensorType::get({}, split.indicesType.getElementType());
  auto scalar = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(
                 scalarType, builder.getIntegerAttr(
                                 split.indicesType.getElementType(), value)));
  };
  auto conjoin = [&](Value lhs, Value rhs) -> Value {
    return lhs ? builder.create<stablehlo::AndOp>(loc, lhs, rhs).getResult()
               : rhs;
  };
  for (int64_t position : splitPositions) {
    int64_t dimension = indexMap[position];
    Value low = scalar(0);
    Value high = scalar(operandShape[dimension] - 1);
    Value global = split.positions[position];
    Value clamped = builder.create<stablehlo::ClampOp>(loc, low, global, high);
    if (ownsOnlyInRange)
      split.owned =
          conjoin(split.owned, builder.create<stablehlo::CompareOp>(
                                   loc, global, clamped,
                                   stablehlo::ComparisonDirection::EQ));
    OwnedPosition owned =
        buildOwnedPosition(context, operand, dimension, clamped);
    split.positions[position] = owned.local;
    split.owned = conjoin(split.owned, owned.owned);
  }
  return split;
}

bool movesIndexSide(TypeRange tableTiles, TypeRange indexTiles) {
  auto bytes = [](TypeRange tiles) {
    double sum = 0;
    for (Type tile : tiles) {
      std::optional<double> tileBytes = staticTensorBytes(tile);
      assert(tileBytes && "a device's tile has a static size");
      sum += *tileBytes;
    }
    return sum;
  };
  return bytes(indexTiles) < bytes(tableTiles);
}

Value joinStartIndices(LoweringContext &context,
                       const SplitStartIndices &split) {
  if (split.positions.size() == 1)
    return split.positions.front();
  return context.builder.create<stablehlo::ConcatenateOp>(
      context.loc, split.positions, split.indexVectorDim);
}

DenseElementsAttr getReductionIdentity(RankedTensorType type,
                                       stablehlo::ReduceOpKind kind) {
  using stablehlo::ReduceOpKind;
  Type elementType = type.getElementType();
  if (auto complex = dyn_cast<ComplexType>(elementType)) {
    const llvm::fltSemantics &semantics =
        cast<FloatType>(complex.getElementType()).getFloatSemantics();
    APFloat zero = APFloat::getZero(semantics, /*Negative=*/true);
    if (kind == ReduceOpKind::Add)
      return DenseElementsAttr::get(type,
                                    ArrayRef(Complex<APFloat>(zero, zero)));
    if (kind == ReduceOpKind::Mul)
      return DenseElementsAttr::get(
          type, ArrayRef(Complex<APFloat>(APFloat::getOne(semantics),
                                          APFloat::getZero(semantics))));
    return {};
  }
  if (auto floatType = dyn_cast<FloatType>(elementType)) {
    const llvm::fltSemantics &semantics = floatType.getFloatSemantics();
    bool hasZero = APFloat::semanticsHasZero(semantics);
    bool isSigned = APFloat::semanticsHasSignedRepr(semantics);
    switch (kind) {
    case ReduceOpKind::Add:
      if (!hasZero)
        return {};
      return DenseElementsAttr::get(
          type, APFloat::getZero(semantics, /*Negative=*/isSigned));
    case ReduceOpKind::Mul:
      return DenseElementsAttr::get(type, APFloat::getOne(semantics));
    case ReduceOpKind::Max:
      // An unsigned type's least value is its zero, or without one its
      // smallest positive value.
      if (!isSigned)
        return DenseElementsAttr::get(
            type, hasZero ? APFloat::getZero(semantics)
                          : APFloat::getSmallest(semantics));
      [[fallthrough]];
    case ReduceOpKind::Min: {
      // APFloat::getInf gives NaN on a type whose only special value is NaN,
      // and isn't defined on one without special values.
      bool negative = kind == ReduceOpKind::Max;
      return DenseElementsAttr::get(
          type, APFloat::semanticsHasInf(semantics)
                    ? APFloat::getInf(semantics, negative)
                    : APFloat::getLargest(semantics, negative));
    }
    default:
      return {};
    }
  }
  // StableHLO orders signless integers as signed, and booleans (i1) as
  // unsigned, false below true.
  auto integerType = cast<IntegerType>(elementType);
  unsigned width = integerType.getWidth();
  bool isSigned = !integerType.isUnsigned() && width != 1;
  switch (kind) {
  case ReduceOpKind::Add:
  case ReduceOpKind::Or:
  case ReduceOpKind::Xor:
    return DenseElementsAttr::get(type, APInt::getZero(width));
  case ReduceOpKind::Mul:
    return DenseElementsAttr::get(type, APInt(width, 1));
  case ReduceOpKind::And:
    return DenseElementsAttr::get(type, APInt::getAllOnes(width));
  case ReduceOpKind::Max:
    return DenseElementsAttr::get(type, isSigned
                                            ? APInt::getSignedMinValue(width)
                                            : APInt::getZero(width));
  case ReduceOpKind::Min:
    return DenseElementsAttr::get(type, isSigned
                                            ? APInt::getSignedMaxValue(width)
                                            : APInt::getAllOnes(width));
  case ReduceOpKind::Unknown:
    return {};
  }
  llvm_unreachable("unknown reduction kind");
}

bool hasReductionIdentity(TypeRange types, stablehlo::ReduceOpKind kind) {
  return llvm::all_of(types, [&](Type type) {
    return getReductionIdentity(cast<RankedTensorType>(type), kind) != nullptr;
  });
}

} // namespace mlir::enzyme::distributed
