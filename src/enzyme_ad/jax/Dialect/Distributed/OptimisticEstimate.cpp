#include "OptimisticEstimate.h"

#include "ComputeCost.h"
#include "GrammarKinds/LocalTile.h"
#include "GrammarKinds/Solver.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <algorithm>
#include <optional>

namespace mlir::enzyme::distributed {

namespace {

using LayoutDims = llvm::SmallVector<llvm::SmallVector<LayoutDigit, 2>>;

// The static, non-empty shape of `type`, if it has one.
std::optional<ArrayRef<int64_t>> knownShape(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || tensor.getNumElements() == 0)
    return std::nullopt;
  return tensor.getShape();
}

// A buffer's own layout: one digit per extent over 1, in row-major order.
BufferLayout bufferLayout(Value buffer) {
  BufferLayout layout;
  layout.buffer = buffer;
  std::optional<ArrayRef<int64_t>> shape = knownShape(buffer.getType());
  if (!shape) {
    layout.known = false;
    return layout;
  }
  SmallVector<uint64_t> strides =
      axis::digitStrides(SmallVector<uint64_t>(shape->begin(), shape->end()));
  for (auto [extent, stride] : llvm::zip_equal(*shape, strides)) {
    layout.dims.emplace_back();
    if (extent != 1)
      layout.dims.back().push_back({static_cast<int64_t>(stride), extent});
  }
  return layout;
}

// `dims` cut again into dimensions of `shape`, major first, or nullopt when a
// dimension of `shape` ends inside a digit it does not divide.
std::optional<LayoutDims> recutDigits(const LayoutDims &dims,
                                      ArrayRef<int64_t> shape) {
  SmallVector<const LayoutDigit *> digits;
  SmallVector<uint64_t> digitExtents;
  uint64_t digitProduct = 1;
  for (const auto &dim : dims)
    for (const LayoutDigit &digit : dim) {
      digits.push_back(&digit);
      digitExtents.push_back(digit.extent);
      digitProduct *= digit.extent;
    }
  SmallVector<uint64_t> newExtents(shape.begin(), shape.end());
  uint64_t newProduct = 1;
  for (uint64_t extent : newExtents)
    newProduct *= extent;
  // A bitcast_convert between element widths changes the element count.
  if (digitProduct != newProduct)
    return std::nullopt;

  LayoutDims result(shape.size());
  for (const axis::ExtentPiece &piece :
       axis::alignExtents(digitExtents, newExtents)) {
    if (!piece.aligned())
      return std::nullopt;
    // The slice's stride is within the digit it cuts.
    const axis::SplitExtentSlice &slice = piece.lhs.front();
    const LayoutDigit &digit = *digits[slice.extentIdx];
    result[piece.rhs.front().extentIdx].push_back(
        {digit.stride * static_cast<int64_t>(slice.stride),
         static_cast<int64_t>(slice.subExtent)});
  }
  return result;
}

// The digits of `dims` major first, with each run of digits that is
// contiguous in the buffer merged into one: a canonical form of the order of
// the elements.
SmallVector<LayoutDigit> mergedDigits(const LayoutDims &dims) {
  SmallVector<LayoutDigit> merged;
  for (const auto &dim : dims)
    for (const LayoutDigit &digit : dim) {
      if (!merged.empty() &&
          merged.back().stride == digit.stride * digit.extent) {
        merged.back() = {digit.stride, merged.back().extent * digit.extent};
        continue;
      }
      merged.push_back(digit);
    }
  return merged;
}

// A broadcast_in_dim that only inserts extents of 1 and keeps the order of
// the operand's dimensions, so it moves nothing.
bool isUnitBroadcast(stablehlo::BroadcastInDimOp broadcast) {
  auto operand = cast<RankedTensorType>(broadcast.getOperand().getType());
  auto result = cast<RankedTensorType>(broadcast.getType());
  return operand.hasStaticShape() && result.hasStaticShape() &&
         operand.getNumElements() == result.getNumElements() &&
         llvm::is_sorted(broadcast.getBroadcastDimensions());
}

// Bytes of values, counting each value without a static size once.
class ValueBytes {
public:
  std::optional<double> known(Value value) {
    std::optional<double> bytes = staticTensorBytes(value.getType());
    if (!bytes)
      skipped.insert(value);
    return bytes;
  }
  double of(Value value) { return known(value).value_or(0); }
  size_t numSkipped() const { return skipped.size(); }

private:
  llvm::DenseSet<Value> skipped;
};

bool readsSlice(const LayoutReader &reader) {
  return reader.operandIndex == 0 &&
         isa<stablehlo::SliceOp, stablehlo::DynamicSliceOp,
             stablehlo::RealDynamicSliceOp, stablehlo::GatherOp>(reader.user);
}

// The bytes `readers` read of `buffer`: what they return when they are all
// slices and gathers, at most the whole buffer; else the whole buffer. Where
// a size is unknown, the known one stands.
double bytesRead(ArrayRef<LayoutReader> readers, Value buffer,
                 ValueBytes &bytes) {
  if (readers.empty())
    return 0;
  std::optional<double> whole = bytes.known(buffer);
  if (!llvm::all_of(readers, readsSlice))
    return whole.value_or(0);
  std::optional<double> sliced = 0;
  for (const LayoutReader &reader : readers) {
    std::optional<double> result = bytes.known(reader.user->getResult(0));
    sliced = sliced && result ? std::optional<double>(*sliced + *result)
                              : std::nullopt;
  }
  if (whole && sliced)
    return std::min(*whole, *sliced);
  return whole.value_or(sliced.value_or(0));
}

// Whether `reader` is a routine of its own, which reads its operand itself: a
// library call reading a view, or a contraction reading a view or a relayout
// (its dimension numbers absorb the relayout).
bool isCallRead(const KernelLayouts &layouts, const LayoutReader &reader) {
  if (reader.isReturn())
    return false;
  if (isContraction(reader.user))
    return true;
  return isLibraryCall(reader.user) && layouts.of(reader.read).isView();
}

// The bytes an input is read for: once by each library call or contraction
// that reads it (isCallRead), and once by all its other readers together,
// which read only what slices keep. Returning a view of it reads nothing.
double inputReadBytes(const KernelLayouts &layouts, Value input,
                      ValueBytes &bytes) {
  SmallVector<LayoutReader> otherReaders;
  size_t numCallReads = 0;
  for (const LayoutReader &reader : layouts.readers(input)) {
    if (isCallRead(layouts, reader))
      ++numCallReads;
    else if (!reader.isReturn() || !layouts.of(reader.read).isView())
      otherReaders.push_back(reader);
  }
  return numCallReads * bytes.of(input) + bytesRead(otherReaders, input, bytes);
}

// The bytes the results are written for: each distinct identity once. A view
// of an input writes nothing. A view of a dynamic_update_slice that writes in
// place (KernelLayouts::writesInPlace) writes the update; any other such
// view writes the result whole as well.
double resultWriteBytes(const KernelLayouts &layouts, Operation *terminator,
                        ValueBytes &bytes) {
  SmallVector<ElementIdentity> written;
  double total = 0;
  for (Value result : terminator->getOperands()) {
    ElementIdentity identity = layouts.identity(result);
    if (llvm::is_contained(written, identity))
      continue;
    written.push_back(std::move(identity));
    const BufferLayout &layout = layouts.of(result);
    if (layout.isView() && layouts.isInput(layout.buffer))
      continue;
    if (auto update =
            layout.buffer.getDefiningOp<stablehlo::DynamicUpdateSliceOp>();
        update && layout.isView()) {
      if (!layouts.writesInPlace(update))
        total += bytes.of(result);
      total += bytes.of(update.getUpdate());
      continue;
    }
    total += bytes.of(result);
  }
  return total;
}

// Whether a library call reading a view of `buffer` makes it a pass of its
// own: `buffer` is computed in the body, by an op that fuses (an input is the
// boundary's, a library call's result is that call's, a constant or an iota
// is free, and an update in place is the input's storage).
bool isFusedBuffer(const KernelLayouts &layouts, Value buffer) {
  if (layouts.isInput(buffer))
    return false;
  Operation *producer = buffer.getDefiningOp();
  return !matchPattern(producer, m_Constant()) &&
         !isa<stablehlo::IotaOp>(producer) && !isLibraryCall(producer) &&
         !layouts.writesInPlace(producer);
}

// The bytes moved at the boundaries of library call `call`, which runs as a
// pass of its own:
// - Each operand that is a relayout, or a view of a buffer a fusing op
//   computes (a pad feeding an fft), is written by that pass and read by the
//   call. `written` holds the identities already written, so a buffer shared
//   by several calls is written once and read by each. When the buffer is
//   also returned (`returned`), the boundary has counted the write already.
// - Each result is written by the call and read once by each library call or
//   contraction reading it (isCallRead), and once by all its other readers
//   together (a relayout pass, an elementwise op), which read only what
//   slices keep, as an input's readers do. When the result is also returned
//   as a view, the boundary has counted the write already.
double callPassBytes(const KernelLayouts &layouts, Operation *call,
                     ArrayRef<ElementIdentity> returned,
                     SmallVectorImpl<ElementIdentity> &written,
                     ValueBytes &bytes) {
  double total = 0;
  for (Value operand : call->getOperands()) {
    const BufferLayout &layout = layouts.of(operand);
    if (layout.isView() && !isFusedBuffer(layouts, layout.buffer))
      continue;
    total += bytes.of(operand);
    ElementIdentity identity = layouts.identity(operand);
    if (llvm::is_contained(written, identity))
      continue;
    if (!llvm::is_contained(returned, identity))
      total += bytes.of(operand);
    written.push_back(std::move(identity));
  }
  for (Value result : call->getResults()) {
    SmallVector<LayoutReader> otherReaders;
    size_t numCallReads = 0;
    bool returnedAsView = false;
    for (const LayoutReader &reader : layouts.readers(result)) {
      if (isCallRead(layouts, reader))
        ++numCallReads;
      else if (reader.isReturn() && layouts.of(reader.read).isView())
        returnedAsView = true;
      else
        otherReaders.push_back(reader);
    }
    if (numCallReads == 0 && otherReaders.empty())
      continue;
    total += numCallReads * bytes.of(result) +
             bytesRead(otherReaders, result, bytes);
    if (!returnedAsView)
      total += bytes.of(result);
  }
  return total;
}

} // namespace

bool isLibraryCall(Operation *op) {
  return isa<stablehlo::FftOp, stablehlo::SortOp, stablehlo::CholeskyOp,
             stablehlo::TriangularSolveOp>(op) ||
         isBatchedCustomCall(op) || getSolverRoutine(op);
}

bool isContraction(Operation *op) {
  return isa<stablehlo::DotGeneralOp, stablehlo::DotOp,
             stablehlo::ConvolutionOp>(op);
}

bool LayoutReader::isReturn() const {
  return user->hasTrait<OpTrait::IsTerminator>();
}

KernelLayouts::KernelLayouts(Block &body) : body(body) {
  for (BlockArgument argument : body.getArguments()) {
    inputValues.push_back(argument);
    placeBuffer(argument);
  }
  // A kernel body is not isolated from above, and canonicalization hoists
  // constants out of it.
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(*body.getParent(), captured);
  for (Value value : captured) {
    if (!matchPattern(value, m_Constant()))
      inputValues.push_back(value);
    placeBuffer(value);
  }
  for (Operation &op : body.without_terminator())
    placeOp(op);
  // In reverse block order: of two updates of one input, one must copy it,
  // and the later one writes in place when it can.
  auto updates =
      llvm::to_vector(body.getOps<stablehlo::DynamicUpdateSliceOp>());
  llvm::DenseSet<Value> updatedInPlace;
  for (stablehlo::DynamicUpdateSliceOp update : llvm::reverse(updates)) {
    const BufferLayout &into = of(update.getOperand());
    if (!into.isView() || !isInput(into.buffer) ||
        updatedInPlace.contains(into.buffer))
      continue;
    SmallVector<Operation *> otherReaders;
    for (const LayoutReader &reader : readers(into.buffer))
      if (reader.user != update)
        otherReaders.push_back(reader.user);
    if (readersCanRunBefore(otherReaders, update)) {
      inPlaceUpdates.insert(update);
      updatedInPlace.insert(into.buffer);
    }
  }
}

const BufferLayout &KernelLayouts::of(Value value) const {
  auto it = layouts.find(value);
  assert(it != layouts.end() && "value is not of this kernel body");
  return it->second;
}

ElementIdentity KernelLayouts::identity(Value value) const {
  const BufferLayout &layout = of(value);
  if (layout.isView())
    return {layout.buffer, {}};
  if (!layout.known)
    return layout.unknownOrder;
  ElementIdentity identity = {layout.buffer, {}};
  for (const LayoutDigit &digit : mergedDigits(layout.dims))
    identity.order.append({digit.stride, digit.extent});
  return identity;
}

void KernelLayouts::placeBuffer(Value value) {
  layouts[value] = bufferLayout(value);
}

void KernelLayouts::placeOp(Operation &op) {
  if (isa<stablehlo::OptimizationBarrierOp>(op)) {
    for (auto [operand, result] :
         llvm::zip_equal(op.getOperands(), op.getResults())) {
      BufferLayout layout = of(operand);
      layouts[result] = std::move(layout);
    }
    movementOps.insert(&op);
    return;
  }

  auto broadcast = dyn_cast<stablehlo::BroadcastInDimOp>(op);
  bool recuts = isa<stablehlo::ReshapeOp, stablehlo::BitcastConvertOp>(op) ||
                (broadcast && isUnitBroadcast(broadcast));
  auto transpose = dyn_cast<stablehlo::TransposeOp>(op);
  if (!recuts && !transpose) {
    for (Value result : op.getResults())
      placeBuffer(result);
    return;
  }

  Value result = op.getResult(0);
  BufferLayout layout = of(op.getOperand(0));
  if (transpose && !layout.known) {
    // The new order can't be followed, so it is identified by this value.
    // Moving only extents of 1 keeps the order.
    if (!movesOnlyUnitDimensions(
            cast<RankedTensorType>(transpose.getOperand().getType()).getShape(),
            transpose.getPermutation())) {
      layout.inBufferOrder = false;
      layout.unknownOrder = {result, {}};
    }
  } else if (transpose) {
    LayoutDims permuted;
    for (int64_t dim : transpose.getPermutation())
      permuted.push_back(layout.dims[dim]);
    layout.dims = std::move(permuted);
    // The digits cover the whole buffer, so they are in its order exactly
    // when they merge into one.
    layout.inBufferOrder = mergedDigits(layout.dims).size() <= 1;
  } else if (layout.known) {
    std::optional<ArrayRef<int64_t>> shape = knownShape(result.getType());
    std::optional<LayoutDims> recut =
        shape ? recutDigits(layout.dims, *shape) : std::nullopt;
    if (recut) {
      layout.dims = std::move(*recut);
    } else {
      // The order stays the operand's.
      if (!layout.isView())
        layout.unknownOrder = identity(op.getOperand(0));
      layout.dims.clear();
      layout.known = false;
    }
  }
  layouts[result] = std::move(layout);
  movementOps.insert(&op);
}

SmallVector<LayoutReader> KernelLayouts::readers(Value buffer) const {
  SmallVector<LayoutReader> readers;
  SmallVector<Value> pending = {buffer};
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      // A captured value is also used outside the body.
      Operation *user = body.findAncestorOpInBlock(*use.getOwner());
      if (!user)
        continue;
      if (use.getOperandNumber() == 0 && inPlaceUpdates.contains(user)) {
        // An update in place reads none of the buffer, and its result is the
        // buffer.
        pending.push_back(user->getResult(0));
        continue;
      }
      if (movementOps.contains(user)) {
        // An optimization_barrier passes each operand to its own result.
        pending.push_back(user->getResult(
            isa<stablehlo::OptimizationBarrierOp>(user) ? use.getOperandNumber()
                                                        : 0));
        continue;
      }
      readers.push_back({user, use.getOperandNumber(), value});
    }
  }
  return readers;
}

OptimisticMemory optimisticKernelMemory(Block &body) {
  KernelLayouts layouts(body);
  ValueBytes bytes;
  OptimisticMemory memory;
  for (Value input : layouts.inputs())
    memory.boundaryBytes += inputReadBytes(layouts, input, bytes);
  memory.boundaryBytes +=
      resultWriteBytes(layouts, body.getTerminator(), bytes);
  SmallVector<ElementIdentity> returned = llvm::map_to_vector(
      body.getTerminator()->getOperands(),
      [&](Value result) { return layouts.identity(result); });
  SmallVector<ElementIdentity> written;
  for (Operation &op : body.without_terminator())
    if (isLibraryCall(&op))
      memory.intermediateBytes +=
          callPassBytes(layouts, &op, returned, written, bytes);
  memory.numSkipped = bytes.numSkipped();
  return memory;
}

} // namespace mlir::enzyme::distributed
