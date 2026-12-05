// The base case of `stablehlo.slice` along held sliced dimensions: each device
// slices its own tile, keeps what it owns and fills the rest with zeros, so the
// result is partial over the mesh digits that hold the dimension and the edge
// that follows sums it. Only the window moves, where Shardy's rule would gather
// the whole dimension to every device first.
//
// A sliced dimension is offered for holding only when it is narrow: its window
// is at most half of it. The edge's all-reduce of a window W over g devices
// moves at most 2·W·(g−1)/g per port and the all-gather of a dimension D moves
// D·(g−1)/g, so at 2·W ≤ D the masked form never moves more and holds W where
// the gather holds D. The rule is one per op, so the search has no second form
// to price against and the switch is static.

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

// The number of elements `slice` takes along `dimension`.
int64_t getWindow(stablehlo::SliceOp slice, int64_t dimension) {
  return llvm::divideCeil(slice.getLimitIndices()[dimension] -
                              slice.getStartIndices()[dimension],
                          slice.getStrides()[dimension]);
}

// The sliced dimensions of `slice` that a device may hold on the operand alone,
// reducing over them: those whose window is at most half of them. None when
// the slice is nested in a region of another op, where its base case can't
// read the device coordinates, or when addition has no identity on its
// element type to fill the elements a device doesn't own.
SmallVector<int64_t> getNarrowDimensions(stablehlo::SliceOp slice) {
  if (!isa<FunctionOpInterface, DistributedFunctionOp, DistributedKernelOp>(
          slice->getParentOp()) ||
      !hasReductionIdentity(slice->getResultTypes(),
                            stablehlo::ReduceOpKind::Add))
    return {};
  SmallVector<int64_t> narrow;
  ArrayRef<int64_t> shape = slice.getOperand().getType().getShape();
  for (auto [dimension, size] : llvm::enumerate(shape)) {
    int64_t window = getWindow(slice, dimension);
    if (window < size && 2 * window <= size)
      narrow.push_back(dimension);
  }
  return narrow;
}

// The slice's sharding rule, by dimension:
// - a whole dimension is one pass-through factor on the operand and result;
// - a narrow dimension (getNarrowDimensions) is an operand-only reduction
//   factor of the dimension's size and a result-only factor of the window's,
//   need-replication when the window is wider than 1, so holding it on the
//   operand leaves the result partial;
// - any other sliced dimension is Shardy's permutation factor, which the
//   distributed passes keep local.
// Shardy's own rule when no dimension is narrow.
sdy::OpShardingRuleAttr sliceShardingRule(Operation *op) {
  auto slice = cast<stablehlo::SliceOp>(op);
  SmallVector<int64_t> narrow = getNarrowDimensions(slice);
  if (narrow.empty())
    return sdy::getOrCreateShardingRule(op, /*conservativePropagation=*/false,
                                        /*setShardingRuleOnOp=*/false);
  ArrayRef<int64_t> operandShape = slice.getOperand().getType().getShape();
  ArrayRef<int64_t> resultShape = slice.getType().getShape();
  sdy::OpShardingRuleBuilder builder(op);
  for (auto [dimension, size] : llvm::enumerate(operandShape)) {
    int64_t window = resultShape[dimension];
    if (window == size) {
      builder.addFactor(dimension, size);
    } else if (llvm::is_contained(narrow, dimension)) {
      builder.addFactor({(int64_t)dimension}, {sdy::kNullDim}, size,
                        sdy::FactorType::kReduction);
      builder.addFactor({sdy::kNullDim}, {(int64_t)dimension}, window,
                        window > 1 ? sdy::FactorType::kNeedReplication
                                   : sdy::FactorType::kPassThrough);
    } else {
      builder.addFactor(dimension, size, sdy::FactorType::kPermutation);
    }
  }
  return builder.build();
}

// Admits an assignment that holds, as the rule allows:
// - a whole dimension the same way on the operand and the result;
// - a narrow dimension on the operand only. The op reduces over its mesh
//   digits, which hold nothing of the result: a mesh digit holding the result
//   holds a whole dimension, the same one on the operand.
// Every other sliced dimension stays unheld.
bool sliceAdmits(Operation *op, const TermAssignment &assignment) {
  auto slice = cast<stablehlo::SliceOp>(op);
  const TensorAssignment &operand = assignment.inputs[0];
  const TensorAssignment &result = assignment.outputs[0];
  SmallVector<int64_t> narrow = getNarrowDimensions(slice);
  ArrayRef<int64_t> operandShape = slice.getOperand().getType().getShape();
  ArrayRef<int64_t> resultShape = slice.getType().getShape();
  for (int64_t dimension : llvm::seq<int64_t>(operandShape.size())) {
    if (operandShape[dimension] == resultShape[dimension]) {
      if (getDimensionHolding(operand, dimension) !=
          getDimensionHolding(result, dimension))
        return false;
      continue;
    }
    if (holdsDimension(result, dimension) ||
        (!llvm::is_contained(narrow, dimension) &&
         holdsDimension(operand, dimension)))
      return false;
  }
  return true;
}

// Whether the window of `slice` along `dimension`, held on `operand`, lies
// within one device's tile: the stride is 1, the mesh digits hold the
// dimension's major digits, so each tile is one contiguous block of it, and
// the window starts and ends in the same block.
bool liesInOneBlock(stablehlo::SliceOp slice, const TensorAssignment &operand,
                    int64_t dimension, int64_t block) {
  if (slice.getStrides()[dimension] != 1)
    return false;
  bool unheldSeen = false;
  for (auto [digit, extent] : llvm::enumerate(operand.dims[dimension])) {
    bool held =
        getHoldingMeshDigit(operand, {dimension, (int64_t)digit}).has_value();
    if (held && unheldSeen)
      return false;
    unheldSeen |= !held && extent != 1;
  }
  int64_t start = slice.getStartIndices()[dimension];
  int64_t last = slice.getLimitIndices()[dimension] - 1;
  return start / block == last / block;
}

// A scalar i1: whether this device holds the block of `operand` along
// `dimension` that contains `position`, its coordinate matching the
// position's digit on every mesh digit that holds one.
Value buildOwnsBlock(LoweringContext &context, const TensorAssignment &operand,
                     int64_t dimension, int64_t position) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  ArrayRef<int64_t> extents = operand.dims[dimension];
  SmallVector<uint64_t> strides =
      axis::digitStrides(SmallVector<uint64_t>(extents.begin(), extents.end()));
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  Value owned;
  for (auto [digit, extent] : llvm::enumerate(extents)) {
    std::optional<size_t> meshDigit =
        getHoldingMeshDigit(operand, {dimension, (int64_t)digit});
    if (!meshDigit)
      continue;
    int64_t value = position / (int64_t)strides[digit] % extent;
    Value expected = builder.create<stablehlo::ConstantOp>(
        loc,
        DenseElementsAttr::get(scalarType, builder.getI64IntegerAttr(value)));
    Value match = builder.create<stablehlo::CompareOp>(
        loc, context.deviceCoordinates[*meshDigit], expected,
        stablehlo::ComparisonDirection::EQ);
    owned =
        owned ? builder.create<stablehlo::AndOp>(loc, owned, match).getResult()
              : match;
  }
  return owned;
}

// The positions of the window of `slice` along `dimension`, an i64 vector:
// start + stride·k for each k below the window.
Value buildWindowPositions(LoweringContext &context, stablehlo::SliceOp slice,
                           int64_t dimension) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto type = RankedTensorType::get({getWindow(slice, dimension)},
                                    builder.getI64Type());
  auto splat = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(type, builder.getI64IntegerAttr(value)));
  };
  Value positions = builder.create<stablehlo::IotaOp>(loc, type, 0);
  if (int64_t stride = slice.getStrides()[dimension]; stride != 1) {
    Value strideValue = splat(stride);
    positions = builder.create<stablehlo::MulOp>(loc, positions, strideValue);
  }
  if (int64_t start = slice.getStartIndices()[dimension]; start != 0) {
    Value startValue = splat(start);
    positions = builder.create<stablehlo::AddOp>(loc, positions, startValue);
  }
  return positions;
}

// The elements of `tensor` at `positions`, an integer vector, along
// `dimension`, as a gather whose one batch dimension takes that dimension's
// place.
Value takeAlong(LoweringContext &context, Value tensor, int64_t dimension,
                Value positions) {
  OpBuilder &builder = context.builder;
  auto type = cast<RankedTensorType>(tensor.getType());
  int64_t count = cast<RankedTensorType>(positions.getType()).getDimSize(0);
  SmallVector<int64_t> offsetDims;
  for (int64_t other : llvm::seq(type.getRank()))
    if (other != dimension)
      offsetDims.push_back(other);
  SmallVector<int64_t> sliceSizes(type.getShape());
  sliceSizes[dimension] = 1;
  SmallVector<int64_t> resultShape(type.getShape());
  resultShape[dimension] = count;
  auto numbers = stablehlo::GatherDimensionNumbersAttr::get(
      builder.getContext(), offsetDims, /*collapsedSliceDims=*/{dimension},
      /*operandBatchingDims=*/{}, /*startIndicesBatchingDims=*/{},
      /*startIndexMap=*/{dimension}, /*indexVectorDim=*/1);
  return builder.create<stablehlo::GatherOp>(
      context.loc, type.clone(resultShape), tensor, positions, numbers,
      builder.getDenseI64ArrayAttr(sliceSizes), /*indicesAreSorted=*/false);
}

// The slice of the device's tile, with every element the device doesn't own
// replaced by the additive identity. Per held narrow dimension, with the tile's
// extent along it as the block:
// - one-block form (liesInOneBlock): a static slice of the tile at the
//   window's offset in its block, owned as a whole when the device holds that
//   block (a scalar mask);
// - general form: the window's positions are split by buildOwnedPosition into
//   an owner and a position in its tile, which the device takes from its tile
//   and keeps where it owns them.
// Every other dimension is sliced as the op slices it, a whole one over the
// whole tile, with no slice where that keeps the whole tile. Selecting the
// identity, not multiplying by a mask, keeps a NaN or an infinity in an element
// another device owns out of the sum.
FailureOr<SmallVector<Value>> sliceLower(LoweringContext &context,
                                         Operation *op,
                                         const TermAssignment &assignment,
                                         ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto slice = cast<stablehlo::SliceOp>(op);
  const TensorAssignment &operand = assignment.inputs[0];
  Value tile = localInputs[0];
  auto tileType = cast<RankedTensorType>(tile.getType());
  RankedTensorType resultType =
      getLocalType(assignment.outputs[0], slice.getType().getElementType());
  ArrayRef<int64_t> operandShape = slice.getOperand().getType().getShape();

  auto conjoin = [&](Value lhs, Value rhs) -> Value {
    return lhs ? builder.create<stablehlo::AndOp>(loc, lhs, rhs).getResult()
               : rhs;
  };

  SmallVector<int64_t> start(slice.getStartIndices());
  SmallVector<int64_t> limit(slice.getLimitIndices());
  SmallVector<int64_t> strides(slice.getStrides());
  SmallVector<int64_t> generalDimensions;
  Value ownsBlocks;
  for (int64_t dimension : llvm::seq(tileType.getRank())) {
    if (!holdsDimension(operand, dimension))
      continue;
    int64_t block = tileType.getDimSize(dimension);
    start[dimension] = 0;
    limit[dimension] = block;
    strides[dimension] = 1;
    if (getWindow(slice, dimension) == operandShape[dimension])
      continue;
    if (!liesInOneBlock(slice, operand, dimension, block)) {
      generalDimensions.push_back(dimension);
      continue;
    }
    int64_t position = slice.getStartIndices()[dimension];
    start[dimension] = position % block;
    limit[dimension] = start[dimension] + getWindow(slice, dimension);
    ownsBlocks = conjoin(ownsBlocks,
                         buildOwnsBlock(context, operand, dimension, position));
  }
  Value local = tile;
  if (ArrayRef<int64_t>(limit) != tileType.getShape() ||
      llvm::any_of(start, [](int64_t index) { return index != 0; }) ||
      llvm::any_of(strides, [](int64_t stride) { return stride != 1; }))
    local =
        builder.create<stablehlo::SliceOp>(loc, tile, start, limit, strides);

  Value owned = ownsBlocks;
  auto maskType = resultType.clone(builder.getI1Type());
  if (!generalDimensions.empty() && owned)
    owned = builder.create<stablehlo::BroadcastInDimOp>(
        loc, maskType, owned, builder.getDenseI64ArrayAttr({}));
  for (int64_t dimension : generalDimensions) {
    Value positions = buildWindowPositions(context, slice, dimension);
    OwnedPosition split =
        buildOwnedPosition(context, operand, dimension, positions);
    local = takeAlong(context, local, dimension, split.local);
    Value ownsPositions = builder.create<stablehlo::BroadcastInDimOp>(
        loc, maskType, split.owned, builder.getDenseI64ArrayAttr({dimension}));
    owned = conjoin(owned, ownsPositions);
  }

  // The base case is chosen only for a slice that reduces over a mesh digit
  // (selectsLoweringOnlyBaseCase), and sliceAdmits allows that only on a narrow
  // dimension.
  assert(owned && "a slice lowered by its base case holds a narrow dimension");
  Value identity = builder.create<stablehlo::ConstantOp>(
      loc, getReductionIdentity(resultType, stablehlo::ReduceOpKind::Add));
  Value partial =
      builder.create<stablehlo::SelectOp>(loc, owned, local, identity);
  return SmallVector<Value>{partial};
}

} // namespace

void registerSliceKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.shardingRule = sliceShardingRule;
  entry.admits = sliceAdmits;
  entry.lower = sliceLower;
  // A slice that holds only whole dimensions is the same local slice on every
  // device, which Shardy lowers on any mesh. One that holds a narrow
  // dimension reduces over its mesh digits, which selects this entry
  // (selectsLoweringOnlyBaseCase).
  entry.needsBaseCase = [](Operation *, ArrayRef<int64_t>) { return false; };
  entry.createsPartials = true;
  entry.admitsRejection =
      "this slice holds a dimension its base case can't slice on one "
      "device's tile: a sliced dimension wider than half of it or of an "
      "element type with no zero, a sliced dimension on its result, or a whole "
      "dimension held differently on its operand and result";
  registry.registerLoweringOnlyEntry(llvm::IsaPred<stablehlo::SliceOp>,
                                     std::move(entry));
}

} // namespace mlir::enzyme::distributed
