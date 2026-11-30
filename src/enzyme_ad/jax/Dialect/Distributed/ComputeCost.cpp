#include "ComputeCost.h"

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

#include <algorithm>
#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

enum class Kind { Arithmetic, Transcendental, Movement, Free, Collective };

// The op kinds of the table in ComputeCost.h, by name without the dialect
// prefix. costOp prices some ops before consulting this table, and they are
// not listed here:
// - dot_general, dot, convolution, fft, sort, reduce and reduce_window,
//   whose flops are not a function of the result size;
// - slice, dynamic_slice, real_dynamic_slice, gather and
//   dynamic_update_slice, whose bytes are not their operands' (R3).
const llvm::StringMap<Kind> &kindTable() {
  static const llvm::StringMap<Kind> table = [] {
    llvm::StringMap<Kind> t;
    for (const char *name : {"add",
                             "subtract",
                             "multiply",
                             "divide",
                             "remainder",
                             "negate",
                             "abs",
                             "sign",
                             "floor",
                             "ceil",
                             "maximum",
                             "minimum",
                             "and",
                             "or",
                             "xor",
                             "not",
                             "shift_left",
                             "shift_right_arithmetic",
                             "shift_right_logical",
                             "popcnt",
                             "compare",
                             "select",
                             "clamp",
                             "is_finite",
                             "real",
                             "imag",
                             "complex",
                             "round_nearest_afz",
                             "round_nearest_even"})
      t[name] = Kind::Arithmetic;
    for (const char *name :
         {"exponential", "exponential_minus_one", "log", "log_plus_one", "tanh",
          "logistic", "sqrt", "rsqrt", "cbrt", "power", "sine", "cosine", "tan",
          "atan2"})
      t[name] = Kind::Transcendental;
    for (const char *name : {"transpose", "broadcast_in_dim", "concatenate",
                             "pad", "scatter", "convert", "reverse", "copy"})
      t[name] = Kind::Movement;
    for (const char *name :
         {"reshape", "bitcast_convert", "constant", "iota", "tuple",
          "get_tuple_element", "optimization_barrier"})
      t[name] = Kind::Free;
    for (const char *name :
         {"all_reduce", "all_gather", "reduce_scatter", "all_to_all",
          "collective_permute", "collective_broadcast"})
      t[name] = Kind::Collective;
    return t;
  }();
  return table;
}

// Whether `update` can write its operand's buffer in place: an op in the same
// block materializes the buffer and nothing else reads it.
// - A kernel argument or a value captured from outside the block can't be
//   overwritten without donation.
// - Free ops with one operand (reshape, bitcast_convert, ...) alias their
//   operand's buffer, so the walk looks through them, and every value on the
//   way must have no other reader.
// - A free op that makes a buffer (constant, iota) is never charged for
//   writing it, so updating it in place would leave that write unpaid.
bool updatesInPlace(stablehlo::DynamicUpdateSliceOp update) {
  Value buffer = update.getOperand();
  while (true) {
    Operation *producer = buffer.getDefiningOp();
    if (!producer || producer->getBlock() != update->getBlock() ||
        !buffer.hasOneUse())
      return false;
    StringRef name = producer->getName().getStringRef();
    if (!name.consume_front("stablehlo."))
      return true;
    auto it = kindTable().find(name);
    if (it == kindTable().end() || it->second != Kind::Free)
      return true;
    if (producer->getNumOperands() != 1)
      return false;
    buffer = producer->getOperand(0);
  }
}

double numelOf(Type type) {
  return static_cast<double>(cast<RankedTensorType>(type).getNumElements());
}

bool hasComplexElement(Operation *op) {
  return llvm::any_of(
      llvm::concat<const Type>(op->getOperandTypes(), op->getResultTypes()),
      [](Type type) {
        return isa<ComplexType>(cast<RankedTensorType>(type).getElementType());
      });
}

// Real flops per complex element of an elementwise arithmetic op:
// (a+bi)(c+di) takes 4 multiplies and 2 adds, a division also needs |c+di|^2
// and 2 more divides, and the rest (add, subtract, negate, ...) act on both
// components.
double complexArithmeticFlops(StringRef name) {
  if (name == "multiply")
    return 6;
  if (name == "divide")
    return 11;
  return 2;
}

} // namespace

std::optional<double> staticTensorBytes(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape())
    return std::nullopt;
  Type element = tensor.getElementType();
  unsigned bits;
  if (auto complex = dyn_cast<ComplexType>(element))
    bits = 2 * complex.getElementType().getIntOrFloatBitWidth();
  else if (element.isIntOrFloat())
    bits = element.getIntOrFloatBitWidth();
  else if (element.isIndex())
    bits = 64;
  else
    return std::nullopt;
  return static_cast<double>(tensor.getNumElements()) * ((bits + 7) / 8);
}

double OpCost::time(const DeviceCostParams &device) const {
  return std::max(flops / device.flops, bytes / device.memBandwidth);
}

std::optional<OpCost> costOp(Operation *op) {
  OpCost cost;
  for (Type type :
       llvm::concat<const Type>(op->getOperandTypes(), op->getResultTypes())) {
    std::optional<double> bytes = staticTensorBytes(type);
    if (!bytes)
      return std::nullopt;
    cost.bytes += *bytes;
  }

  StringRef name = op->getName().getStringRef();
  if (!name.consume_front("stablehlo.")) {
    cost.unknown = true;
    return cost;
  }

  double resultNumel =
      op->getNumResults() ? numelOf(op->getResult(0).getType()) : 0;
  bool complex = hasComplexElement(op);
  // A complex multiply-add is 8 real flops, against a real one's 2.
  double contractionFactor = complex ? 4 : 1;

  if (auto dot = dyn_cast<stablehlo::DotGeneralOp>(op)) {
    auto lhs = cast<RankedTensorType>(dot.getLhs().getType());
    double contracting = 1;
    for (int64_t dim :
         dot.getDotDimensionNumbers().getLhsContractingDimensions())
      contracting *= lhs.getDimSize(dim);
    cost.flops = contractionFactor * 2 * resultNumel * contracting;
    return cost;
  }
  if (auto dot = dyn_cast<stablehlo::DotOp>(op)) {
    // Legacy dot (vector or matrix operands) contracts the lhs's last
    // dimension with the rhs's first.
    auto lhs = cast<RankedTensorType>(dot.getLhs().getType());
    cost.flops =
        contractionFactor * 2 * resultNumel * lhs.getDimSize(lhs.getRank() - 1);
    return cost;
  }
  if (auto conv = dyn_cast<stablehlo::ConvolutionOp>(op)) {
    auto kernel = cast<RankedTensorType>(conv.getRhs().getType());
    int64_t outFeatures = kernel.getDimSize(
        conv.getDimensionNumbers().getKernelOutputFeatureDimension());
    cost.flops = contractionFactor * 2 * resultNumel *
                 (numelOf(kernel) / static_cast<double>(outFeatures));
    return cost;
  }
  if (auto fft = dyn_cast<stablehlo::FftOp>(op)) {
    // A transform along an axis of size n over the whole tensor runs
    // (elements / n) transforms of 5 n log2(n) flops each, so
    // 5 * elements * log2(n) per fft axis, summed over the axes of
    // fft_length. A real transform (RFFT input, IRFFT result) does about
    // half the work of a complex one over the same number of real elements.
    bool real = fft.getFftType() == stablehlo::FftType::RFFT ||
                fft.getFftType() == stablehlo::FftType::IRFFT;
    Type transformed = fft.getFftType() == stablehlo::FftType::IRFFT
                           ? fft.getResult().getType()
                           : fft.getOperand().getType();
    double logSum = 0;
    for (int64_t length : fft.getFftLength())
      logSum += std::log2(static_cast<double>(length));
    cost.flops = (real ? 2.5 : 5.0) * numelOf(transformed) * logSum;
    return cost;
  }
  if (auto sort = dyn_cast<stablehlo::SortOp>(op)) {
    // Each row along the sorted dimension takes n log2(n) compares; a
    // comparison sort can't do with fewer. The comparator body isn't entered.
    auto type = cast<RankedTensorType>(sort.getInputs().front().getType());
    int64_t dimension = sort.getDimension();
    if (dimension < 0)
      dimension += type.getRank();
    double length = type.getDimSize(dimension);
    if (length > 1)
      cost.flops = numelOf(type) * std::log2(length);
    return cost;
  }
  if (isa<stablehlo::SliceOp, stablehlo::DynamicSliceOp,
          stablehlo::RealDynamicSliceOp>(op)) {
    // A slice reads only the elements it keeps, so it is charged a read and a
    // write of its result rather than its whole operand (R3's exception).
    cost.bytes = 2 * *staticTensorBytes(op->getResult(0).getType());
    return cost;
  }
  if (auto gather = dyn_cast<stablehlo::GatherOp>(op)) {
    // A gather reads at most what it returns, plus its indices.
    cost.bytes = 2 * *staticTensorBytes(gather.getType()) +
                 *staticTensorBytes(gather.getStartIndices().getType());
    return cost;
  }
  if (auto update = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op)) {
    // In place, only the update is read and written; otherwise the operand is
    // copied too, so every operand and the result count.
    if (updatesInPlace(update))
      cost.bytes = 2 * *staticTensorBytes(update.getUpdate().getType());
    return cost;
  }
  if (isa<stablehlo::ReduceOp, stablehlo::ReduceWindowOp>(op)) {
    for (Type type : op->getOperandTypes())
      cost.flops += (complex ? 2 : 1) * numelOf(type);
    return cost;
  }

  auto it = kindTable().find(name);
  if (it == kindTable().end()) {
    cost.unknown = true;
    return cost;
  }
  switch (it->second) {
  case Kind::Arithmetic:
    cost.flops = (complex ? complexArithmeticFlops(name) : 1) * resultNumel;
    break;
  case Kind::Transcendental:
    cost.flops = (complex ? 4 : 1) * kTranscendentalWeight * resultNumel;
    break;
  case Kind::Movement:
    break;
  case Kind::Free:
    cost.bytes = 0;
    break;
  case Kind::Collective:
    cost.unknown = true;
    cost.collective = true;
    break;
  }
  return cost;
}

ComputeCostSummary summarizeKernelCompute(
    ModuleOp module, const DeviceCostParams &device,
    llvm::function_ref<void(Operation *, const OpCost &)> visitor) {
  ComputeCostSummary summary;
  module.walk([&](DistributedKernelOp kernel) {
    ++summary.numKernels;
    assert(kernel.getPartitioningAxes().empty() &&
           "kernel bodies are costed at local shapes");
    for (Operation &op : kernel.getBody().front()) {
      if (isa<DistributedYieldOp>(op))
        continue;
      std::optional<OpCost> cost = costOp(&op);
      if (!cost) {
        ++summary.numSkippedOps;
        continue;
      }
      ++summary.numOps;
      summary.numUnknownOps += cost->unknown;
      summary.numCollectiveOps += cost->collective;
      summary.total += cost->time(device);
      if (visitor)
        visitor(&op, *cost);
    }
  });
  return summary;
}

} // namespace mlir::enzyme::distributed
