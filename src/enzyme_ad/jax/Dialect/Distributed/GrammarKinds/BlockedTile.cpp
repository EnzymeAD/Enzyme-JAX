#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/BlockedTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

SmallVector<BlockedDimension>
getBlockedDimensions(const TensorAssignment &tensor, int64_t ownRank,
                     int64_t firstOwnDimension) {
  SmallVector<BlockedDimension> dimensions;
  for (int64_t dimension = firstOwnDimension;
       dimension < firstOwnDimension + ownRank; ++dimension) {
    ArrayRef<int64_t> extents = tensor.dims[dimension];
    BlockedDimension &result = dimensions.emplace_back();
    for (int64_t digit = 0, count = extents.size(); digit < count; ++digit)
      if (getHoldingMeshDigit(tensor, {dimension, digit}))
        result.blockDigits = digit + 1;
    result.held = result.blockDigits > 0;
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      bool local = !getHoldingMeshDigit(
          tensor, {dimension, static_cast<int64_t>(digit)});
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

BlockedTile::BlockedTile(LoweringContext &context,
                         const TermAssignment &assignment,
                         const TensorAssignment &tensor, int64_t ownRank,
                         BatchPlacement placement, int64_t firstOwnDimension)
    : context(context), builder(context.builder), loc(context.loc),
      assignment(assignment), tensor(tensor), ownRank(ownRank),
      placement(placement), firstOwnDimension(firstOwnDimension),
      dimensions(getBlockedDimensions(tensor, ownRank, firstOwnDimension)) {
  bool batchBefore = firstOwnDimension > 0;
  bool batchAfter =
      firstOwnDimension + ownRank < static_cast<int64_t>(tensor.dims.size());
  leadingBatchAxes = placement == BatchPlacement::Leading
                         ? batchBefore || batchAfter
                         : batchBefore;
  trailingBatchAxes = placement == BatchPlacement::InPlace && batchAfter;
}

int64_t BlockedTile::getLocalExtent(int64_t begin, int64_t end) const {
  int64_t count = 1;
  for (DigitPlace place : getLocalDigits(tensor))
    if (place.dimension >= begin && place.dimension < end)
      count *= getDigitExtent(tensor, place);
  return count;
}

int64_t BlockedTile::getLocalBatch() const {
  return getLocalExtent(0, firstOwnDimension) *
         getLocalExtent(firstOwnDimension + ownRank, tensor.dims.size());
}

int64_t BlockedTile::getLocalBlockCount() const {
  int64_t count = 1;
  for (const BlockedDimension &dimension : dimensions)
    count *= dimension.localBlocks;
  return count;
}

// The local digits in blocked order: every own dimension's block digits, then
// every own dimension's run digits, with the batch digits around them
// (BatchPlacement), each in dimension and digit order.
SmallVector<int64_t> BlockedTile::getBlockedPermutation() const {
  SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
  SmallVector<int64_t> permutation;
  auto appendDimensions = [&](int64_t begin, int64_t end) {
    for (int64_t dimension = begin; dimension < end; ++dimension)
      for (int64_t digit = 0, digits = tensor.dims[dimension].size();
           digit < digits; ++digit) {
        auto found = llvm::find(localDigits, DigitPlace{dimension, digit});
        if (found != localDigits.end())
          permutation.push_back(found - localDigits.begin());
      }
  };
  int64_t ownEnd = firstOwnDimension + ownRank, rank = tensor.dims.size();
  appendDimensions(0, firstOwnDimension);
  if (placement == BatchPlacement::Leading)
    appendDimensions(ownEnd, rank);
  for (bool blocks : {true, false})
    for (int64_t dimension = firstOwnDimension; dimension < ownEnd; ++dimension)
      for (int64_t digit = 0, count = tensor.dims[dimension].size();
           digit < count; ++digit) {
        DigitPlace place{dimension, digit};
        auto found = llvm::find(localDigits, place);
        if (found != localDigits.end() && isBlockDigit(place) == blocks)
          permutation.push_back(found - localDigits.begin());
      }
  if (placement == BatchPlacement::InPlace)
    appendDimensions(ownEnd, rank);
  return permutation;
}

SmallVector<int64_t> BlockedTile::getBlockedShape() const {
  SmallVector<int64_t> shape;
  int64_t ownEnd = firstOwnDimension + ownRank, rank = tensor.dims.size();
  if (leadingBatchAxes)
    shape.push_back(placement == BatchPlacement::Leading
                        ? getLocalBatch()
                        : getLocalExtent(0, firstOwnDimension));
  for (const BlockedDimension &dimension : dimensions)
    shape.push_back(dimension.localBlocks);
  for (const BlockedDimension &dimension : dimensions)
    shape.push_back(dimension.runLength);
  if (trailingBatchAxes)
    shape.push_back(getLocalExtent(ownEnd, rank));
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
  int64_t tensorDimension = getTensorDimension(dimension);
  for (int64_t digit = 0; digit < blockedDimension.blockDigits; ++digit) {
    DigitPlace place{tensorDimension, digit};
    if (!getHoldingMeshDigit(tensor, place))
      blocks.localOrder.front().push_back(place);
  }
  auto indexType = RankedTensorType::get({blockedDimension.localBlocks},
                                         builder.getI64Type());
  return buildIndexFromDigits(
      context, blocks, indexType, [&](DigitPlace place) -> int64_t {
        if (place.dimension != tensorDimension || !isBlockDigit(place))
          return 0;
        return getDigitWeight(tensor, place) / blockedDimension.runLength;
      });
}

SmallVector<BlockedTile::HeldSegment>
BlockedTile::getHeldSegments(int64_t dimension) const {
  SmallVector<HeldSegment> segments;
  int64_t below = 1;
  bool previousHeld = false;
  // The least significant block digit is held, so a segment is open before
  // the first local digit.
  for (int64_t digit = dimensions[dimension].blockDigits - 1; digit >= 0;
       --digit) {
    DigitPlace place{getTensorDimension(dimension), digit};
    std::optional<size_t> holder = getHoldingMeshDigit(tensor, place);
    if (holder) {
      if (!previousHeld)
        segments.emplace_back().localBelow = below;
      SmallVector<size_t> &meshDigits = segments.back().meshDigits;
      meshDigits.insert(meshDigits.begin(), *holder);
    } else {
      int64_t extent = getDigitExtent(tensor, place);
      segments.back().localAbove *= extent;
      below *= extent;
    }
    previousHeld = holder.has_value();
  }
  return segments;
}

Value BlockedTile::getPosition(const HeldSegment &segment) {
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  Value position;
  for (size_t meshDigit : segment.meshDigits) {
    Value coordinate = context.deviceCoordinates[meshDigit];
    if (!position) {
      position = coordinate;
      continue;
    }
    Value extent = buildSplat(builder, loc, scalarType,
                              assignment.mesh.digits[meshDigit].extent);
    Value scaled = builder.create<stablehlo::MulOp>(loc, position, extent);
    position = builder.create<stablehlo::AddOp>(loc, scaled, coordinate);
  }
  return position;
}

Value BlockedTile::sliceRun(Value blocked, int64_t dimension, int64_t start,
                            int64_t width) {
  auto type = cast<RankedTensorType>(blocked.getType());
  int64_t blockedRank = type.getRank();
  int64_t runAxis = getRunAxis(dimension);
  SmallVector<int64_t> starts(blockedRank, 0), limits(type.getShape());
  starts[runAxis] = start;
  limits[runAxis] = start + width;
  return builder.create<stablehlo::SliceOp>(
      loc, blocked, builder.getDenseI64ArrayAttr(starts),
      builder.getDenseI64ArrayAttr(limits),
      builder.getDenseI64ArrayAttr(SmallVector<int64_t>(blockedRank, 1)));
}

Value BlockedTile::toStripArray(Value blocked, int64_t dimension, int64_t start,
                                int64_t width,
                                SmallVector<int64_t> &stripShape) {
  int64_t blockedRank = cast<RankedTensorType>(blocked.getType()).getRank();
  LocalTile tile(context, sliceRun(blocked, dimension, start, width));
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

Value BlockedTile::moveLocalBlocks(Value array, int64_t count, int64_t offset,
                                   Boundary boundary, Value entering) {
  auto type = cast<RankedTensorType>(array.getType());
  if (count == 1) {
    if (entering)
      return entering;
    if (boundary == Boundary::Periodic)
      return array;
  }
  // Rows of blocks are a leading axis of their own only when there are
  // several, so that a single row keeps the array's shape.
  int64_t rows = type.getDimSize(0) / count;
  LocalTile view(context, array);
  if (rows > 1)
    view.reshape({rows, count, type.getDimSize(1), type.getDimSize(2)});
  auto viewType = cast<RankedTensorType>(view.get().getType());
  int64_t rank = viewType.getRank();
  int64_t axis = rows > 1 ? 1 : 0;
  auto blocks = [&](Value from, int64_t start, int64_t end) -> Value {
    SmallVector<int64_t> starts(rank, 0), limits(viewType.getShape());
    starts[axis] = start;
    limits[axis] = end;
    return builder.create<stablehlo::SliceOp>(
        loc, from, builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(limits),
        builder.getDenseI64ArrayAttr(SmallVector<int64_t>(rank, 1)));
  };
  // The free slot is the first when moving later, the last when moving
  // earlier.
  int64_t cut = offset > 0 ? count - 1 : 1;
  Value moved;
  if (entering) {
    Value kept = offset > 0 ? blocks(view.get(), 0, cut)
                            : blocks(view.get(), cut, count);
    SmallVector<int64_t> enteringShape(viewType.getShape());
    enteringShape[axis] = 1;
    LocalTile enteringTile(context, entering);
    enteringTile.reshape(enteringShape);
    SmallVector<Value> pieces{kept, enteringTile.get()};
    if (offset > 0)
      std::swap(pieces[0], pieces[1]);
    moved = builder.create<stablehlo::ConcatenateOp>(loc, pieces, axis);
  } else if (boundary == Boundary::Periodic) {
    // The block moved out at one end enters at the other.
    Value head = blocks(view.get(), cut, count);
    Value tail = blocks(view.get(), 0, cut);
    moved = builder.create<stablehlo::ConcatenateOp>(
        loc, ValueRange{head, tail}, axis);
  } else {
    Value zero = buildSplat(
        builder, loc, RankedTensorType::get({}, type.getElementType()), 0);
    SmallVector<int64_t> low(rank, 0), high(rank, 0);
    (offset > 0 ? low : high)[axis] = 1;
    Value padded = builder.create<stablehlo::PadOp>(
        loc, view.get(), zero, builder.getDenseI64ArrayAttr(low),
        builder.getDenseI64ArrayAttr(high),
        builder.getDenseI64ArrayAttr(SmallVector<int64_t>(rank, 0)));
    int64_t start = offset > 0 ? 0 : 1;
    moved = blocks(padded, start, start + count);
  }
  LocalTile result(context, moved);
  result.reshape(type.getShape());
  return result.get();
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

SmallVector<Value> BlockedTile::exchangeStrips(int64_t dimension,
                                               ArrayRef<Side> sides,
                                               ArrayRef<Value> sent,
                                               Boundary boundary) {
  int64_t localBlocks = dimensions[dimension].localBlocks;
  SmallVector<HeldSegment> segments = getHeldSegments(dimension);
  // With nothing held, the device's own blocks are the whole dimension.
  if (segments.empty())
    return llvm::map_to_vector(llvm::zip_equal(sides, sent), [&](auto pair) {
      auto [side, strips] = pair;
      return moveLocalBlocks(strips, localBlocks, side == Side::After ? -1 : 1,
                             boundary);
    });

  // received[i]: from the top level down, the strips of the local blocks
  // whose neighbour on sides[i] is found at this level or above, those with
  // L1..Lj at their end values.
  SmallVector<Value> received(sides.size());
  for (int64_t level = segments.size() - 1; level >= 0; --level) {
    const HeldSegment &segment = segments[level];
    SmallVector<MeshDigit> group;
    for (size_t meshDigit : segment.meshDigits)
      group.push_back(assignment.mesh.digits[meshDigit]);
    int64_t size = 1;
    for (const MeshDigit &digit : group)
      size *= digit.extent;
    // A shift at level j > 0 carries from T0..Tj-1, which follow Tj in the
    // shift's group, major first.
    int64_t carried = 0;
    for (const HeldSegment &lower :
         llvm::reverse(ArrayRef(segments).take_front(level)))
      for (size_t meshDigit : lower.meshDigits) {
        group.push_back(assignment.mesh.digits[meshDigit]);
        ++carried;
      }

    // What travels: the strips of the local blocks with L1..Lj at the end
    // the neighbour on that side reaches across, as [above x Lj+1, width,
    // rest].
    int64_t below = segment.localBelow;
    SmallVector<Value> parts;
    for (auto [side, strips] : llvm::zip_equal(sides, sent)) {
      if (below == 1) {
        parts.push_back(strips);
        continue;
      }
      // Not a LocalTile: it would fold away `strips`' own reshape while no
      // level has read it yet, and the next level reads it.
      auto type = cast<RankedTensorType>(strips.getType());
      int64_t width = type.getDimSize(1), rest = type.getDimSize(2);
      Value rows = builder.create<stablehlo::ReshapeOp>(
          loc, type.clone({localBlocks / below, below, width * rest}), strips);
      int64_t start = side == Side::After ? 0 : below - 1;
      LocalTile part(context, buildUnitSlice(builder, loc, rows, 1, start));
      part.reshape({localBlocks / below, width, rest});
      parts.push_back(part.get());
    }

    // The neighbour after is a step on, so its strips shift back (-1). Above
    // level 0 the two sides' shifts have disjoint sources and targets and
    // could share one permute, at the cost of a per-device choice of what to
    // send; they stay two.
    SmallVector<Value> arrived(sides.size());
    if (sides.size() == 2 && carried == 0 && size == 2) {
      assert(sides[0] == Side::Before && sides[1] == Side::After &&
             "two sides come as {Before, After}");
      std::tie(arrived[0], arrived[1]) =
          shiftBothWaysOnPair(/*first=*/parts[1], /*last=*/parts[0], group);
    } else {
      for (auto [index, side] : llvm::enumerate(sides))
        arrived[index] =
            buildShiftPermute(context, parts[index], group,
                              side == Side::After ? -1 : 1, carried);
    }

    // On the devices at Tj's end, what arrived comes from the start of Tj,
    // so it moves one local block along Lj+1, and the block past Lj+1's end
    // is the level above's. A periodic top level with a single block along
    // Lj+1 moves nothing.
    Value position;
    for (auto [index, side] : llvm::enumerate(sides)) {
      Value entering = received[index];
      if (!entering && boundary == Boundary::Periodic &&
          segment.localAbove == 1) {
        received[index] = arrived[index];
        continue;
      }
      bool after = side == Side::After;
      Value moved = moveLocalBlocks(arrived[index], segment.localAbove,
                                    after ? -1 : 1, boundary, entering);
      if (!position)
        position = getPosition(segment);
      Value end =
          buildSplat(builder, loc, cast<RankedTensorType>(position.getType()),
                     after ? size - 1 : 0);
      Value atEnd = builder.create<stablehlo::CompareOp>(
          loc, position, end, stablehlo::ComparisonDirection::EQ);
      received[index] = builder.create<stablehlo::SelectOp>(loc, atEnd, moved,
                                                            arrived[index]);
    }
  }
  return received;
}

std::pair<Value, Value> BlockedTile::neighbourStrips(Value blocked,
                                                     int64_t dimension,
                                                     int64_t width,
                                                     Boundary boundary) {
  auto type = cast<RankedTensorType>(blocked.getType());
  int64_t runLength = type.getDimSize(getRunAxis(dimension));
  // The block after sends its first strips, the block before its last.
  SmallVector<int64_t> stripShape;
  Value first = toStripArray(blocked, dimension, 0, width, stripShape);
  Value last =
      toStripArray(blocked, dimension, runLength - width, width, stripShape);
  SmallVector<Value> strips = exchangeStrips(
      dimension, {Side::Before, Side::After}, {last, first}, boundary);
  Value before = fromStripArray(strips[0], dimension, stripShape);
  Value after = fromStripArray(strips[1], dimension, stripShape);
  return {before, after};
}

Value BlockedTile::neighbourStrip(Value blocked, int64_t dimension, Side side,
                                  int64_t width, Boundary boundary) {
  auto type = cast<RankedTensorType>(blocked.getType());
  int64_t runLength = type.getDimSize(getRunAxis(dimension));
  bool after = side == Side::After;
  SmallVector<int64_t> stripShape;
  Value strips = toStripArray(blocked, dimension, after ? 0 : runLength - width,
                              width, stripShape);
  Value received =
      exchangeStrips(dimension, {side}, {strips}, boundary).front();
  return fromStripArray(received, dimension, stripShape);
}

} // namespace mlir::enzyme::distributed
