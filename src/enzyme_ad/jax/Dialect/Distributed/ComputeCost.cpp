#include "ComputeCost.h"

#include "GrammarKinds/Solver.h"

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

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

bool isFree(Operation *op) {
  StringRef name = op->getName().getStringRef();
  if (!name.consume_front("stablehlo."))
    return false;
  auto it = kindTable().find(name);
  return it != kindTable().end() && it->second == Kind::Free;
}

// A free op with one operand (reshape, bitcast_convert, ...) aliases its
// operand's buffer.
bool isAlias(Operation *op) { return isFree(op) && op->getNumOperands() == 1; }

bool updatesInPlace(stablehlo::DynamicUpdateSliceOp update);

// The ops of `update`'s block, other than `update`, that read `buffer`. The
// search goes through the free ops that pass a buffer on (reshape,
// bitcast_convert, optimization_barrier, tuple, get_tuple_element), which
// read nothing themselves; a tuple passes on all its operands, so a reader of
// another of its elements counts too. nullopt when a later update overwrites
// the buffer in place: one of two updates of a buffer must copy it, and the
// later one is taken to write in place when it can.
std::optional<SmallVector<Operation *>>
otherReaders(Value buffer, stablehlo::DynamicUpdateSliceOp update) {
  Block *block = update->getBlock();
  SmallVector<Operation *> readers;
  SmallVector<Value> pending = {buffer};
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      Operation *reader = block->findAncestorOpInBlock(*user);
      assert(reader && "a kernel body is one block");
      if (reader == update)
        continue;
      if (reader == user && isFree(user)) {
        pending.push_back(user->getResult(
            isa<stablehlo::OptimizationBarrierOp>(user) ? use.getOperandNumber()
                                                        : 0));
        continue;
      }
      auto later = dyn_cast<stablehlo::DynamicUpdateSliceOp>(user);
      if (later && reader == user && use.getOperandNumber() == 0 &&
          update->isBeforeInBlock(later) && updatesInPlace(later))
        return std::nullopt;
      readers.push_back(reader);
    }
  }
  return readers;
}

// Whether every op in `readers`, ops of `update`'s block, can be ordered
// before `update`, so that `update` may overwrite the buffer they read. A
// reader can't when it is the block's terminator or uses `update`'s result
// (directly, through other ops, or inside its regions).
//
// Each update is judged alone: two updates, each of whose buffers is read
// after the other update, can both pass, though their orders form a cycle and
// XLA would copy one of the buffers.
bool readersCanRunBefore(ArrayRef<Operation *> readers,
                         stablehlo::DynamicUpdateSliceOp update) {
  Operation *terminator = update->getBlock()->getTerminator();
  // Only a reader after `update` can depend on it, through the ops between
  // them, so the walk below ends at the last such reader.
  Operation *lastReader = nullptr;
  for (Operation *reader : readers) {
    if (reader == terminator)
      return false;
    if (update->isBeforeInBlock(reader) &&
        (!lastReader || lastReader->isBeforeInBlock(reader)))
      lastReader = reader;
  }
  if (!lastReader)
    return true;
  llvm::SmallPtrSet<Operation *, 8> dependents = {update};
  for (Operation *op = update->getNextNode(); op != lastReader->getNextNode();
       op = op->getNextNode()) {
    WalkResult uses = op->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        if (dependents.contains(operand.getDefiningOp()))
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (uses.wasInterrupted())
      dependents.insert(op);
  }
  return llvm::none_of(
      readers, [&](Operation *reader) { return dependents.contains(reader); });
}

// Whether `update` can write its operand's buffer in place, as XLA's copy
// insertion would decide: an op in the same block materializes the buffer,
// and every other reader of it can run before the update.
// - A kernel argument or a value captured from outside the block can't be
//   overwritten without donation, so its first update copies it. Updates of
//   that copy are then in place under the same rule.
// - Free ops pass a buffer on, so the walk back to the producer (through
//   those with one operand and optimization_barrier) and the search for
//   readers look through them.
// - A free op that makes a buffer (constant, iota) is never charged for
//   writing it, so updating it in place would leave that write unpaid.
bool updatesInPlace(stablehlo::DynamicUpdateSliceOp update) {
  Value buffer = update.getOperand();
  while (true) {
    Operation *producer = buffer.getDefiningOp();
    if (!producer || producer->getBlock() != update->getBlock())
      return false;
    if (!isFree(producer))
      break;
    if (isa<stablehlo::OptimizationBarrierOp>(producer))
      buffer = producer->getOperand(cast<OpResult>(buffer).getResultNumber());
    else if (isAlias(producer))
      buffer = producer->getOperand(0);
    else
      return false;
  }
  std::optional<SmallVector<Operation *>> readers =
      otherReaders(buffer, update);
  return readers && readersCanRunBefore(*readers, update);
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

// Flops of a solver call on real elements, for its whole batch, by the table
// in ComputeCost.h. The dense counts are LAPACK's (multiplies plus adds,
// leading terms) from LAWN 41 (Blackford and Dongarra, "Installation Guide for
// LAPACK", appendix on operation counts); the symmetric eigensolver's and the
// tridiagonal solve's are explained at their cases.
double solverFlops(Operation *call, SolverRoutine routine) {
  ArrayRef<int64_t> shape =
      cast<RankedTensorType>(call->getOperand(0).getType()).getShape();
  if (routine == SolverRoutine::TriangularSolve)
    return numelOf(call->getOperand(1).getType()) * shape.back();
  if (routine == SolverRoutine::TridiagonalSolve) {
    // A coarse count: 8 flops per row and right-hand side column, which
    // lumps the pivoted elimination (a few flops per row) and the
    // substitutions into each column.
    return 8 * numelOf(call->getOperand(3).getType());
  }
  double m = shape[shape.size() - 2], n = shape.back();
  double batch = 1;
  for (int64_t size : shape.drop_back(2))
    batch *= size;
  double p = std::max(m, n), q = std::min(m, n);
  double perProblem = 0;
  switch (routine) {
  case SolverRoutine::SymmetricEigen:
    // Divide and conquer (syevd, heevd):
    // - reduction to tridiagonal form: 4 n^3 / 3, the whole count without
    //   eigenvectors;
    // - with eigenvectors, also applying the reduction's reflectors (2 n^3)
    //   and the tridiagonal solver's merges (at most 4 n^3 / 3, usually much
    //   less because of deflation; Demmel, "Applied Numerical Linear
    //   Algebra", SIAM 1997, ch. 5).
    // 4 n^3 is a round figure for the with-eigenvectors total. Jacobi
    // solvers do several sweeps of a few n^3 flops each, so the figure
    // underestimates TPU Eigh and cuSolver's syevj, which JAX's cuSolver
    // eigensolver uses for small matrices.
    perProblem = computesEigenvectors(call) ? 4 * n * n * n : 4 * n * n * n / 3;
    break;
  case SolverRoutine::Cholesky:
    perProblem = n * n * n / 3;
    break;
  case SolverRoutine::LU:
    perProblem = p * q * q - q * q * q / 3;
    break;
  case SolverRoutine::QR:
    perProblem = 2 * p * q * q - 2 * q * q * q / 3;
    break;
  case SolverRoutine::HouseholderProduct: {
    auto taus = cast<RankedTensorType>(call->getOperand(1).getType());
    double k = taus.getShape().back();
    perProblem = 4 * m * n * k - 2 * (m + n) * k * k + 4 * k * k * k / 3;
    break;
  }
  case SolverRoutine::TriangularSolve:
  case SolverRoutine::TridiagonalSolve:
    llvm_unreachable("priced above");
  }
  return batch * perProblem;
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

llvm::StringRef harnessOpClass(Operation *op) {
  return llvm::StringSwitch<StringRef>(op->getName().getStringRef())
      .Cases({"stablehlo.dot_general", "stablehlo.dot"}, "dot")
      .Case("stablehlo.convolution", "convolution")
      .Case("stablehlo.fft", "fft")
      .Case("stablehlo.sort", "sort")
      .Cases({"stablehlo.gather", "stablehlo.scatter",
              "stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice"},
             "gather_scatter")
      .Cases({"stablehlo.reduce", "stablehlo.reduce_window",
              "stablehlo.select_and_scatter"},
             "reduce")
      .Cases({"stablehlo.transpose", "stablehlo.reshape",
              "stablehlo.broadcast_in_dim", "stablehlo.slice",
              "stablehlo.concatenate", "stablehlo.pad", "stablehlo.reverse",
              "stablehlo.iota", "stablehlo.constant"},
             "movement")
      .Default("elementwise");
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

  if (std::optional<SolverRoutine> routine = getSolverRoutine(op)) {
    cost.flops = contractionFactor * solverFlops(op, *routine);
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
