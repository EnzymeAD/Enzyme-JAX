#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/BlockedTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

SmallVector<BlockedDimension>
getBlockedDimensions(const TensorAssignment &tensor, int64_t ownRank) {
  SmallVector<BlockedDimension> dimensions;
  for (auto [dimension, extents] :
       llvm::enumerate(ArrayRef(tensor.dims).take_front(ownRank))) {
    BlockedDimension &result = dimensions.emplace_back();
    for (int64_t digit = 0, count = extents.size(); digit < count; ++digit)
      if (getHoldingMeshDigit(tensor, {static_cast<int64_t>(dimension), digit}))
        result.blockDigits = digit + 1;
    result.held = result.blockDigits > 0;
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      bool local =
          !getHoldingMeshDigit(tensor, {static_cast<int64_t>(dimension),
                                        static_cast<int64_t>(digit)});
      if (static_cast<int64_t>(digit) >= result.blockDigits)
        result.runLength *= extent;
      else if (local)
        result.localBlocks *= extent;
      if (static_cast<int64_t>(digit) < result.blockDigits)
        result.blocks *= extent;
    }
  }
  return dimensions;
}

bool holdsConsecutiveBlocks(const TensorAssignment &tensor, int64_t dimension) {
  bool held = false, gap = false;
  for (int64_t digit = 0, count = tensor.dims[dimension].size(); digit < count;
       ++digit) {
    bool isHeld = getHoldingMeshDigit(tensor, {dimension, digit}).has_value();
    if (isHeld && gap)
      return false;
    gap |= held && !isHeld;
    held |= isHeld;
  }
  return true;
}

BlockedTile::BlockedTile(LoweringContext &context,
                         const TermAssignment &assignment,
                         const TensorAssignment &tensor, int64_t ownRank)
    : context(context), builder(context.builder), loc(context.loc),
      assignment(assignment), tensor(tensor), ownRank(ownRank),
      batchAxes(static_cast<int64_t>(tensor.dims.size()) > ownRank ? 1 : 0),
      dimensions(getBlockedDimensions(tensor, ownRank)) {}

int64_t BlockedTile::getLocalBatch() const {
  int64_t count = 1;
  for (DigitPlace place : getLocalDigits(tensor))
    if (place.dimension >= ownRank)
      count *= getDigitExtent(tensor, place);
  return count;
}

int64_t BlockedTile::getLocalBlockCount() const {
  int64_t count = 1;
  for (const BlockedDimension &dimension : dimensions)
    count *= dimension.localBlocks;
  return count;
}

// The local digits in blocked order: the batch digits, then every own
// dimension's block digits, then every own dimension's run digits, each in
// dimension and digit order.
SmallVector<int64_t> BlockedTile::getBlockedPermutation() const {
  SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
  SmallVector<int64_t> permutation;
  for (int64_t dimension = ownRank, count = tensor.dims.size();
       dimension < count; ++dimension)
    for (int64_t digit = 0, digits = tensor.dims[dimension].size();
         digit < digits; ++digit) {
      auto found = llvm::find(localDigits, DigitPlace{dimension, digit});
      if (found != localDigits.end())
        permutation.push_back(found - localDigits.begin());
    }
  for (bool blocks : {true, false})
    for (int64_t dimension = 0; dimension < ownRank; ++dimension)
      for (int64_t digit = 0, count = tensor.dims[dimension].size();
           digit < count; ++digit) {
        DigitPlace place{dimension, digit};
        auto found = llvm::find(localDigits, place);
        if (found != localDigits.end() && isBlockDigit(place) == blocks)
          permutation.push_back(found - localDigits.begin());
      }
  return permutation;
}

SmallVector<int64_t> BlockedTile::getBlockedShape() const {
  SmallVector<int64_t> shape;
  if (batchAxes)
    shape.push_back(getLocalBatch());
  for (const BlockedDimension &dimension : dimensions)
    shape.push_back(dimension.localBlocks);
  for (const BlockedDimension &dimension : dimensions)
    shape.push_back(dimension.runLength);
  return shape;
}

Value BlockedTile::toBlocked(Value local) {
  localShape.assign(cast<RankedTensorType>(local.getType()).getShape().begin(),
                    cast<RankedTensorType>(local.getType()).getShape().end());
  permutation = getBlockedPermutation();
  LocalTile tile(context, local);
  tile.reshape(getLocalDigitShape(tensor));
  tile.transpose(permutation);
  permutedShape.assign(tile.getShape().begin(), tile.getShape().end());
  tile.reshape(getBlockedShape());
  return tile.get();
}

Value BlockedTile::fromBlocked(Value blocked) {
  LocalTile tile(context, blocked);
  tile.reshape(permutedShape);
  tile.transpose(invertPermutationVector(permutation));
  tile.reshape(localShape);
  return tile.get();
}

Value BlockedTile::getBlockNumbers(int64_t dimension) {
  Value &numbers = blockNumbers[dimension];
  if (!numbers)
    numbers = buildBlockNumbers(dimension);
  return numbers;
}

Value BlockedTile::buildBlockNumbers(int64_t dimension) {
  const BlockedDimension &blockedDimension = dimensions[dimension];
  TensorAssignment blocks{tensor.dims, tensor.layout, {{}}};
  for (int64_t digit = 0; digit < blockedDimension.blockDigits; ++digit) {
    DigitPlace place{dimension, digit};
    if (!getHoldingMeshDigit(tensor, place))
      blocks.localOrder.front().push_back(place);
  }
  auto indexType = RankedTensorType::get({blockedDimension.localBlocks},
                                         builder.getI64Type());
  return buildIndexFromDigits(
      context, blocks, indexType, [&](DigitPlace place) -> int64_t {
        if (place.dimension != dimension || !isBlockDigit(place))
          return 0;
        return getDigitWeight(tensor, place) / blockedDimension.runLength;
      });
}

BlockedTile::HoldingGroup BlockedTile::getHoldingGroup(int64_t dimension) {
  HoldingGroup group;
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  for (int64_t digit = 0; digit < dimensions[dimension].blockDigits; ++digit) {
    std::optional<size_t> holder =
        getHoldingMeshDigit(tensor, {dimension, digit});
    if (!holder)
      continue;
    const MeshDigit &meshDigit = assignment.mesh.digits[*holder];
    group.digits.push_back(meshDigit);
    group.size *= meshDigit.extent;
    Value coordinate = context.deviceCoordinates[*holder];
    group.position =
        group.position
            ? builder.create<stablehlo::AddOp>(
                  loc,
                  builder.create<stablehlo::MulOp>(
                      loc, group.position,
                      buildSplat(builder, loc, scalarType, meshDigit.extent)),
                  coordinate)
            : coordinate;
  }
  return group;
}

Value BlockedTile::isAtPosition(const HoldingGroup &group, int64_t end) {
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  return builder.create<stablehlo::CompareOp>(
      loc, group.position, buildSplat(builder, loc, scalarType, end),
      stablehlo::ComparisonDirection::EQ);
}

Value BlockedTile::toStripArray(Value blocked, int64_t dimension, int64_t start,
                                int64_t width,
                                SmallVector<int64_t> &stripShape) {
  auto type = cast<RankedTensorType>(blocked.getType());
  int64_t blockedRank = type.getRank();
  int64_t runAxis = getRunAxis(dimension);
  SmallVector<int64_t> starts(blockedRank, 0), limits(type.getShape());
  starts[runAxis] = start;
  limits[runAxis] = start + width;
  Value strip = builder.create<stablehlo::SliceOp>(
      loc, blocked, builder.getDenseI64ArrayAttr(starts),
      builder.getDenseI64ArrayAttr(limits),
      builder.getDenseI64ArrayAttr(SmallVector<int64_t>(blockedRank, 1)));
  LocalTile tile(context, strip);
  tile.transpose(getStripPermutation(dimension, blockedRank));
  stripShape.assign(tile.getShape().begin(), tile.getShape().end());
  int64_t rest = 1;
  for (int64_t extent : ArrayRef(stripShape).drop_front(2))
    rest *= extent;
  tile.reshape({dimensions[dimension].localBlocks, width, rest});
  return tile.get();
}

Value BlockedTile::fromStripArray(Value array, int64_t dimension,
                                  ArrayRef<int64_t> stripShape) {
  LocalTile tile(context, array);
  tile.reshape(stripShape);
  tile.transpose(invertPermutationVector(
      getStripPermutation(dimension, stripShape.size())));
  return tile.get();
}

SmallVector<int64_t>
BlockedTile::getStripPermutation(int64_t dimension, int64_t blockedRank) const {
  int64_t blockAxis = getBlockAxis(dimension);
  int64_t runAxis = getRunAxis(dimension);
  SmallVector<int64_t> permutation{blockAxis, runAxis};
  for (int64_t axis = 0; axis < blockedRank; ++axis)
    if (axis != blockAxis && axis != runAxis)
      permutation.push_back(axis);
  return permutation;
}

Value BlockedTile::moveLocalBlocks(Value array, int64_t offset,
                                   Boundary boundary) {
  auto type = cast<RankedTensorType>(array.getType());
  Value zero = buildSplat(builder, loc,
                          RankedTensorType::get({}, type.getElementType()), 0);
  int64_t blocks = type.getDimSize(0);
  Value padded = builder.create<stablehlo::PadOp>(
      loc, array, zero,
      builder.getDenseI64ArrayAttr({offset > 0 ? 1 : 0, 0, 0}),
      builder.getDenseI64ArrayAttr({offset > 0 ? 0 : 1, 0, 0}),
      builder.getDenseI64ArrayAttr({0, 0, 0}));
  int64_t start = offset > 0 ? 0 : 1;
  return builder.create<stablehlo::SliceOp>(
      loc, padded, builder.getDenseI64ArrayAttr({start, 0, 0}),
      builder.getDenseI64ArrayAttr(
          {start + blocks, type.getDimSize(1), type.getDimSize(2)}),
      builder.getDenseI64ArrayAttr({1, 1, 1}));
}

std::pair<Value, Value>
BlockedTile::shiftBothWaysOnPair(Value first, Value last,
                                 ArrayRef<MeshDigit> group) {
  auto type = cast<RankedTensorType>(first.getType());
  int64_t blocks = type.getDimSize(0);
  Value stacked =
      builder.create<stablehlo::ConcatenateOp>(loc, ValueRange{first, last}, 0);
  Value received = buildShiftPermute(context, stacked, group, 1);
  auto rows = [&](int64_t start) -> Value {
    return builder.create<stablehlo::SliceOp>(
        loc, received, builder.getDenseI64ArrayAttr({start, 0, 0}),
        builder.getDenseI64ArrayAttr(
            {start + blocks, type.getDimSize(1), type.getDimSize(2)}),
        builder.getDenseI64ArrayAttr({1, 1, 1}));
  };
  Value otherFirst = rows(0);
  Value otherLast = rows(blocks);
  return {otherLast, otherFirst};
}

std::pair<Value, Value> BlockedTile::neighbourStrips(Value blocked,
                                                     int64_t dimension,
                                                     int64_t width,
                                                     Boundary boundary) {
  auto type = cast<RankedTensorType>(blocked.getType());
  int64_t runLength = type.getDimSize(getRunAxis(dimension));
  HoldingGroup group = getHoldingGroup(dimension);

  SmallVector<int64_t> stripShape;
  Value first = toStripArray(blocked, dimension, 0, width, stripShape);
  Value last =
      toStripArray(blocked, dimension, runLength - width, width, stripShape);
  // The strips before are the last strips of the device before in the group,
  // the ones after the first strips of the device after it. The first device
  // takes its blocks' strips before from the last device's previous local
  // blocks, and the last its strips after from the first's next.
  Value fromBefore, fromAfter;
  if (group.size == 2) {
    std::tie(fromBefore, fromAfter) =
        shiftBothWaysOnPair(first, last, group.digits);
  } else {
    fromBefore = buildShiftPermute(context, last, group.digits, 1);
    fromAfter = buildShiftPermute(context, first, group.digits, -1);
  }
  Value atStart = isAtPosition(group, 0);
  Value movedBefore = moveLocalBlocks(fromBefore, 1, boundary);
  Value before = builder.create<stablehlo::SelectOp>(loc, atStart, movedBefore,
                                                     fromBefore);
  Value atLast = isAtPosition(group, group.size - 1);
  Value movedAfter = moveLocalBlocks(fromAfter, -1, boundary);
  Value after =
      builder.create<stablehlo::SelectOp>(loc, atLast, movedAfter, fromAfter);
  Value beforeStrips = fromStripArray(before, dimension, stripShape);
  Value afterStrips = fromStripArray(after, dimension, stripShape);
  return {beforeStrips, afterStrips};
}

} // namespace mlir::enzyme::distributed
