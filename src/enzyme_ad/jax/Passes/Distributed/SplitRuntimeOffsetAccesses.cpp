// distributed-split-runtime-offset-accesses: splits each dynamic_slice,
// dynamic_update_slice, gather and scatter whose static offset span is over a
// target's limit into accesses under it. See the pass's description in
// Passes.td.
//
// A runtime-offset access is a DMA whose address is a runtime part, from the
// start indices, plus a static part: the offset, within the tensor addressed,
// of an element reached with every runtime start at 0. neuronx-cc encodes the
// static part in a 32-bit field and refuses an access whose static part passes
// 4 GiB (NCC_IEIL015, NCC_IBIR243). The static offset span bounds it:
//   element bytes * (1 + sum over d of (start_d + extent_d - 1) * stride_d)
// with extent_d the positions the access covers on dimension d, start_d its
// first one when known at compile time and 0 when it is a runtime value, and
// stride_d the tensor's row-major stride.
//
// An access over the limit is cut along one dimension into a run of pieces:
//   - a dimension with a runtime start (dynamic_slice, dynamic_update_slice):
//     each piece offsets the start, clamped first as the op clamps it, by the
//     piece's place in the run. The tensor is not cut.
//   - a dimension with a known start: the tensor is sliced statically into the
//     pieces, so each piece's offsets count from its own first element; each
//     is accessed at start 0 with the op's other starts unchanged, and the
//     results are concatenated.
// Clamping (dynamic_slice, dynamic_update_slice, gather) and the bounds check
// that skips a scatter update see the same starts and sizes on every other
// dimension, so each piece makes the same choice the whole op makes.

#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <limits>
#include <optional>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_SPLITRUNTIMEOFFSETACCESSESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// How an access addresses one dimension of the tensor it reads or writes.
struct AccessDim {
  // The first position covered, when known at compile time.
  std::optional<int64_t> start;
  // The number of positions covered.
  int64_t extent;
  // Whether the access can be cut along the dimension.
  bool splittable;
};

// A cut of an access along `dim` into pieces: piece i covers positions
// [bounds[i], bounds[i + 1]) of the run the access covers on `dim`, counted
// from its start.
struct Split {
  int64_t dim;
  SmallVector<int64_t> bounds;
};

int64_t staticOffsetSpan(ArrayRef<int64_t> shape, ArrayRef<AccessDim> dims,
                         int64_t elementBytes) {
  int64_t stride = 1, lastOffset = 0;
  for (int64_t d = shape.size() - 1; d >= 0; --d) {
    lastOffset += (dims[d].start.value_or(0) + dims[d].extent - 1) * stride;
    stride *= shape[d];
  }
  return (lastOffset + 1) * elementBytes;
}

// The cut into the fewest pieces whose spans are each at most `limit`, or
// none when no one dimension can be cut so.
//
// A cut along a dimension with a runtime start keeps the tensor whole, so it
// is taken over one that slices the tensor whenever either works; among cuts
// of one kind, the fewest pieces wins. Pieces are as equal as the extent
// allows.
std::optional<Split> planSplit(ArrayRef<int64_t> shape,
                               ArrayRef<AccessDim> dims, int64_t elementBytes,
                               int64_t limit) {
  std::optional<Split> best;
  bool bestKeepsTensor = false;
  for (auto [d, dim] : llvm::enumerate(dims)) {
    if (!dim.splittable || dim.extent < 2)
      continue;
    bool keepsTensor = !dim.start;
    auto pieceFits = [&](int64_t size) {
      SmallVector<int64_t> pieceShape(shape);
      SmallVector<AccessDim> pieceDims(dims);
      pieceDims[d].extent = size;
      if (!keepsTensor) {
        pieceShape[d] = size;
        pieceDims[d].start = 0;
      }
      return staticOffsetSpan(pieceShape, pieceDims, elementBytes) <= limit;
    };
    if (!pieceFits(1))
      continue;
    // The span grows with the piece size: find the largest size that fits.
    int64_t low = 1, high = dim.extent;
    while (low < high) {
      int64_t middle = low + (high - low + 1) / 2;
      if (pieceFits(middle))
        low = middle;
      else
        high = middle - 1;
    }
    int64_t count = llvm::divideCeil(dim.extent, low);
    if (best && (bestKeepsTensor > keepsTensor ||
                 (bestKeepsTensor == keepsTensor &&
                  static_cast<int64_t>(best->bounds.size()) - 1 <= count)))
      continue;
    Split split{static_cast<int64_t>(d), {0}};
    for (int64_t piece = 0; piece < count; ++piece)
      split.bounds.push_back(split.bounds.back() + dim.extent / count +
                             (piece < dim.extent % count ? 1 : 0));
    best = std::move(split);
    bestKeepsTensor = keepsTensor;
  }
  return best;
}

// The value of a constant start index, read with the index type's signedness.
// An unsigned value past int64_t's range reads as int64_t's maximum, which
// clamps to the same position.
std::optional<int64_t> constantIndex(Value index) {
  APInt value;
  if (!matchPattern(index, m_ConstantInt(&value)))
    return std::nullopt;
  if (getElementTypeOrSelf(index.getType()).isUnsignedInteger())
    return value.getLimitedValue(std::numeric_limits<int64_t>::max());
  return value.getSExtValue();
}

// Whether every position of a dimension of `size` is a value of the start
// index type `type`, so a runtime start can be moved to any piece without
// overflowing.
bool startTypeReaches(Type type, int64_t size) {
  auto integer = cast<IntegerType>(getElementTypeOrSelf(type));
  unsigned valueBits = integer.getWidth() - (integer.isUnsigned() ? 0 : 1);
  return valueBits >= 63 || size - 1 <= (int64_t{1} << valueBits) - 1;
}

// How a dynamic_slice or dynamic_update_slice of `operandType` covering
// `sizes` addresses each dimension. A start is known when it is a constant,
// clamped as the op clamps it, or when the access covers the whole
// dimension, which clamps any start to 0. A runtime start is cut only when
// its type holds every position of the dimension.
SmallVector<AccessDim> clampedSliceDims(RankedTensorType operandType,
                                        ArrayRef<int64_t> sizes,
                                        ValueRange starts) {
  SmallVector<AccessDim> dims;
  for (auto [extent, size, start] :
       llvm::zip_equal(operandType.getShape(), sizes, starts)) {
    std::optional<int64_t> known = constantIndex(start);
    if (known)
      known = std::clamp<int64_t>(*known, 0, extent - size);
    if (size == extent)
      known = 0;
    bool splittable = known || startTypeReaches(start.getType(), extent);
    dims.push_back({known, size, splittable});
  }
  return dims;
}

// How a gather addresses its operand. A dimension it indexes is addressed at
// a runtime start unless the slice covers it whole; a batching dimension is
// addressed at the batch's position, also a runtime value to the access.
// Neither is cut: that would need arithmetic on the indices.
SmallVector<AccessDim> gatherDims(stablehlo::GatherOp gather) {
  auto numbers = gather.getDimensionNumbers();
  ArrayRef<int64_t> shape = gather.getOperand().getType().getShape();
  SmallVector<AccessDim> dims;
  for (auto [d, size] : llvm::enumerate(gather.getSliceSizes())) {
    if (llvm::is_contained(numbers.getOperandBatchingDims(), d))
      dims.push_back({std::nullopt, 1, false});
    else if (llvm::is_contained(numbers.getStartIndexMap(), d) &&
             size != shape[d])
      dims.push_back({std::nullopt, size, false});
    else
      dims.push_back({0, size, true});
  }
  return dims;
}

// The extent of a scatter's update window on each dimension of its inputs.
SmallVector<int64_t> scatterWindow(stablehlo::ScatterOp scatter) {
  auto numbers = scatter.getScatterDimensionNumbers();
  ArrayRef<int64_t> updateShape =
      cast<RankedTensorType>(scatter.getUpdates().front().getType()).getShape();
  int64_t rank =
      cast<RankedTensorType>(scatter.getInputs().front().getType()).getRank();
  SmallVector<int64_t> window;
  auto windowDim = numbers.getUpdateWindowDims().begin();
  for (int64_t d = 0; d < rank; ++d) {
    if (llvm::is_contained(numbers.getInsertedWindowDims(), d) ||
        llvm::is_contained(numbers.getInputBatchingDims(), d))
      window.push_back(1);
    else
      window.push_back(updateShape[*windowDim++]);
  }
  return window;
}

// How a scatter addresses its inputs. A dimension it indexes keeps a runtime
// start, and a batching dimension the batch's position; neither is cut, as in
// gatherDims. Every other dimension is covered from 0 over the window.
SmallVector<AccessDim> scatterDims(stablehlo::ScatterOp scatter) {
  auto numbers = scatter.getScatterDimensionNumbers();
  SmallVector<AccessDim> dims;
  for (auto [d, extent] : llvm::enumerate(scatterWindow(scatter))) {
    if (llvm::is_contained(numbers.getScatterDimsToOperandDims(), d) ||
        llvm::is_contained(numbers.getInputBatchingDims(), d))
      dims.push_back({std::nullopt, extent, false});
    else
      dims.push_back({0, extent, true});
  }
  return dims;
}

// The position, among an op's dimensions, that operand dimension `dim` takes
// when the op lists only the operand dimensions outside `dropped` (a gather's
// offset dimensions, a scatter's update window dimensions).
int64_t listedDim(ArrayRef<int64_t> listed, int64_t dim,
                  ArrayRef<int64_t> dropped) {
  int64_t position = 0;
  for (int64_t d = 0; d < dim; ++d)
    if (!llvm::is_contained(dropped, d))
      ++position;
  return listed[position];
}

Value sliceAlong(OpBuilder &builder, Location loc, Value tensor, int64_t dim,
                 int64_t low, int64_t high) {
  auto type = cast<RankedTensorType>(tensor.getType());
  if (low == 0 && high == type.getDimSize(dim))
    return tensor;
  SmallVector<int64_t> starts(type.getRank(), 0);
  SmallVector<int64_t> limits(type.getShape());
  SmallVector<int64_t> strides(type.getRank(), 1);
  starts[dim] = low;
  limits[dim] = high;
  return stablehlo::SliceOp::create(builder, loc, tensor, starts, limits,
                                    strides);
}

Value concatenateAlong(OpBuilder &builder, Location loc, ValueRange parts,
                       int64_t dim) {
  if (parts.size() == 1)
    return parts.front();
  return stablehlo::ConcatenateOp::create(builder, loc, parts, dim);
}

Value indexConstant(OpBuilder &builder, Location loc, Type type,
                    int64_t value) {
  auto tensorType = cast<RankedTensorType>(type);
  return stablehlo::ConstantOp::create(
      builder, loc,
      DenseElementsAttr::get(
          tensorType,
          builder.getIntegerAttr(tensorType.getElementType(), value)));
}

// The starts of a piece of a dynamic_slice or dynamic_update_slice cut along
// `dim`, at `offset` in the run: a cut tensor's piece starts at 0, and a
// runtime start, already clamped, moves by the offset.
SmallVector<Value> pieceStarts(OpBuilder &builder, Location loc,
                               ValueRange starts, int64_t dim, bool cutsTensor,
                               Value clampedStart, int64_t offset) {
  SmallVector<Value> pieceStarts(starts);
  Type type = starts[dim].getType();
  if (cutsTensor) {
    pieceStarts[dim] = indexConstant(builder, loc, type, 0);
  } else if (offset == 0) {
    pieceStarts[dim] = clampedStart;
  } else {
    Value offsetValue = indexConstant(builder, loc, type, offset);
    pieceStarts[dim] =
        stablehlo::AddOp::create(builder, loc, clampedStart, offsetValue);
  }
  return pieceStarts;
}

// `start` clamped to [0, limit] as a dynamic_slice or dynamic_update_slice
// clamps it, so that offsets added per piece don't clamp again.
Value clampStart(OpBuilder &builder, Location loc, Value start, int64_t limit) {
  Value zero = indexConstant(builder, loc, start.getType(), 0);
  Value high = indexConstant(builder, loc, start.getType(), limit);
  return stablehlo::ClampOp::create(builder, loc, zero, start, high);
}

Value splitDynamicSlice(OpBuilder &builder, stablehlo::DynamicSliceOp slice,
                        const AccessDim &dim, const Split &split) {
  Location loc = slice.getLoc();
  int64_t d = split.dim;
  bool cutsTensor = dim.start.has_value();
  Value clamped =
      cutsTensor
          ? Value()
          : clampStart(builder, loc, slice.getStartIndices()[d],
                       slice.getOperand().getType().getDimSize(d) - dim.extent);
  SmallVector<Value> pieces;
  for (auto [low, high] : llvm::zip(split.bounds, drop_begin(split.bounds))) {
    Value operand = slice.getOperand();
    if (cutsTensor)
      operand = sliceAlong(builder, loc, operand, d, *dim.start + low,
                           *dim.start + high);
    SmallVector<Value> starts = pieceStarts(
        builder, loc, slice.getStartIndices(), d, cutsTensor, clamped, low);
    SmallVector<int64_t> sizes(slice.getSliceSizes());
    sizes[d] = high - low;
    pieces.push_back(stablehlo::DynamicSliceOp::create(builder, loc, operand,
                                                       starts, sizes));
  }
  return concatenateAlong(builder, loc, pieces, d);
}

// A cut along a known start slices the operand into the positions before the
// update, one piece per run of the update, and those after, and concatenates
// them; a runtime start updates the whole operand once per piece.
Value splitDynamicUpdateSlice(OpBuilder &builder,
                              stablehlo::DynamicUpdateSliceOp update,
                              const AccessDim &dim, const Split &split) {
  Location loc = update.getLoc();
  int64_t d = split.dim;
  Value operand = update.getOperand();
  int64_t size = update.getOperand().getType().getDimSize(d);
  if (!dim.start) {
    Value clamped = clampStart(builder, loc, update.getStartIndices()[d],
                               size - dim.extent);
    for (auto [low, high] : llvm::zip(split.bounds, drop_begin(split.bounds))) {
      Value piece = sliceAlong(builder, loc, update.getUpdate(), d, low, high);
      SmallVector<Value> starts = pieceStarts(
          builder, loc, update.getStartIndices(), d, false, clamped, low);
      operand = stablehlo::DynamicUpdateSliceOp::create(builder, loc, operand,
                                                        piece, starts);
    }
    return operand;
  }
  int64_t start = *dim.start;
  SmallVector<Value> parts;
  if (start > 0)
    parts.push_back(sliceAlong(builder, loc, operand, d, 0, start));
  for (auto [low, high] : llvm::zip(split.bounds, drop_begin(split.bounds))) {
    Value target =
        sliceAlong(builder, loc, operand, d, start + low, start + high);
    Value piece = sliceAlong(builder, loc, update.getUpdate(), d, low, high);
    SmallVector<Value> starts = pieceStarts(
        builder, loc, update.getStartIndices(), d, true, Value(), low);
    parts.push_back(stablehlo::DynamicUpdateSliceOp::create(
        builder, loc, target, piece, starts));
  }
  if (start + dim.extent < size)
    parts.push_back(
        sliceAlong(builder, loc, operand, d, start + dim.extent, size));
  return concatenateAlong(builder, loc, parts, d);
}

Value splitGather(OpBuilder &builder, stablehlo::GatherOp gather,
                  const Split &split) {
  Location loc = gather.getLoc();
  int64_t d = split.dim;
  auto numbers = gather.getDimensionNumbers();
  SmallVector<int64_t> dropped(numbers.getCollapsedSliceDims());
  llvm::append_range(dropped, numbers.getOperandBatchingDims());
  int64_t resultDim = listedDim(numbers.getOffsetDims(), d, dropped);
  SmallVector<Value> pieces;
  for (auto [low, high] : llvm::zip(split.bounds, drop_begin(split.bounds))) {
    Value operand = sliceAlong(builder, loc, gather.getOperand(), d, low, high);
    SmallVector<int64_t> sizes(gather.getSliceSizes());
    sizes[d] = high - low;
    SmallVector<int64_t> resultShape(gather.getType().getShape());
    resultShape[resultDim] = high - low;
    auto piece = cast<stablehlo::GatherOp>(builder.clone(*gather));
    piece.getOperandMutable().assign(operand);
    piece.setSliceSizes(sizes);
    piece.getResult().setType(gather.getType().clone(resultShape));
    pieces.push_back(piece);
  }
  return concatenateAlong(builder, loc, pieces, resultDim);
}

// Every input is cut alike: the window's run is scattered piece by piece, and
// positions past the window are kept as they are.
SmallVector<Value> splitScatter(OpBuilder &builder,
                                stablehlo::ScatterOp scatter,
                                const AccessDim &dim, const Split &split) {
  Location loc = scatter.getLoc();
  int64_t d = split.dim;
  auto numbers = scatter.getScatterDimensionNumbers();
  SmallVector<int64_t> dropped(numbers.getInsertedWindowDims());
  llvm::append_range(dropped, numbers.getInputBatchingDims());
  int64_t updateDim = listedDim(numbers.getUpdateWindowDims(), d, dropped);
  size_t count = scatter.getInputs().size();
  SmallVector<SmallVector<Value>> parts(count);
  for (auto [low, high] : llvm::zip(split.bounds, drop_begin(split.bounds))) {
    SmallVector<Value> operands;
    for (Value input : scatter.getInputs())
      operands.push_back(sliceAlong(builder, loc, input, d, low, high));
    operands.push_back(scatter.getScatterIndices());
    for (Value update : scatter.getUpdates())
      operands.push_back(
          sliceAlong(builder, loc, update, updateDim, low, high));
    Operation *piece = builder.clone(*scatter);
    piece->setOperands(operands);
    for (size_t i = 0; i < count; ++i) {
      piece->getResult(i).setType(operands[i].getType());
      parts[i].push_back(piece->getResult(i));
    }
  }
  int64_t size = cast<RankedTensorType>(scatter.getInputs().front().getType())
                     .getDimSize(d);
  SmallVector<Value> results;
  for (auto [input, inputParts] : llvm::zip_equal(scatter.getInputs(), parts)) {
    if (dim.extent < size)
      inputParts.push_back(
          sliceAlong(builder, loc, input, d, dim.extent, size));
    results.push_back(concatenateAlong(builder, loc, inputParts, d));
  }
  return results;
}

struct SplitRuntimeOffsetAccessesPass
    : public impl::SplitRuntimeOffsetAccessesPassBase<
          SplitRuntimeOffsetAccessesPass> {
  using SplitRuntimeOffsetAccessesPassBase::SplitRuntimeOffsetAccessesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    int64_t limit = staticOffsetLimit;
    if (limit < 0) {
      emitError(module.getLoc())
          << "static-offset-limit must be at least 0, got " << limit;
      return signalPassFailure();
    }

    // Only accesses with fully static shapes are considered: the span needs
    // every dimension's size.
    auto isStatic = [](Type type) {
      return cast<RankedTensorType>(type).hasStaticShape();
    };
    SmallVector<Operation *> accesses;
    if (limit > 0)
      module.walk([&](Operation *op) {
        if (isa<stablehlo::DynamicSliceOp, stablehlo::DynamicUpdateSliceOp,
                stablehlo::GatherOp, stablehlo::ScatterOp>(op) &&
            llvm::all_of(op->getOperandTypes(), isStatic) &&
            llvm::all_of(op->getResultTypes(), isStatic))
          accesses.push_back(op);
      });

    int64_t splitCount = 0, left = 0;
    OpBuilder builder(&getContext());
    for (Operation *op : accesses) {
      RankedTensorType type =
          cast<RankedTensorType>(op->getOperand(0).getType());
      SmallVector<AccessDim> dims =
          llvm::TypeSwitch<Operation *, SmallVector<AccessDim>>(op)
              .Case([](stablehlo::DynamicSliceOp slice) {
                return clampedSliceDims(slice.getOperand().getType(),
                                        slice.getSliceSizes(),
                                        slice.getStartIndices());
              })
              .Case([](stablehlo::DynamicUpdateSliceOp update) {
                return clampedSliceDims(update.getOperand().getType(),
                                        update.getUpdate().getType().getShape(),
                                        update.getStartIndices());
              })
              .Case(gatherDims)
              .Case(scatterDims);
      // A variadic scatter's inputs share a shape; the widest element bounds
      // every input's span.
      int64_t elementBytes = 0;
      for (Value result : op->getResults())
        elementBytes = std::max(
            elementBytes,
            elementBytesOf(
                cast<RankedTensorType>(result.getType()).getElementType()));
      int64_t span = staticOffsetSpan(type.getShape(), dims, elementBytes);
      if (span <= limit)
        continue;
      std::optional<Split> split =
          planSplit(type.getShape(), dims, elementBytes, limit);
      if (!split) {
        // Emit at the location: a diagnostic on the op would print the whole
        // op.
        emitWarning(op->getLoc())
            << "distributed-split-runtime-offset-accesses: left "
            << op->getName() << " whose static offset span of " << span
            << " bytes is over the limit of " << limit
            << ": no one dimension can be cut to bring it under";
        ++left;
        continue;
      }
      builder.setInsertionPoint(op);
      const AccessDim &dim = dims[split->dim];
      SmallVector<Value> replacements =
          llvm::TypeSwitch<Operation *, SmallVector<Value>>(op)
              .Case([&](stablehlo::DynamicSliceOp slice) {
                return SmallVector<Value>{
                    splitDynamicSlice(builder, slice, dim, *split)};
              })
              .Case([&](stablehlo::DynamicUpdateSliceOp update) {
                return SmallVector<Value>{
                    splitDynamicUpdateSlice(builder, update, dim, *split)};
              })
              .Case([&](stablehlo::GatherOp gather) {
                return SmallVector<Value>{splitGather(builder, gather, *split)};
              })
              .Case([&](stablehlo::ScatterOp scatter) {
                return splitScatter(builder, scatter, dim, *split);
              });
      op->replaceAllUsesWith(replacements);
      op->erase();
      ++splitCount;
    }

    if (summary)
      emitRemark(module.getLoc())
          << "distributed-split-runtime-offset-accesses: split " << splitCount
          << ", left " << left;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
