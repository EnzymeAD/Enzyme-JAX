#include "src/enzyme_ad/jax/Passes/Distributed/FusionViews.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <limits>

namespace mlir::enzyme::distributed {

bool isFusedView(Operation *op) {
  if (isa<stablehlo::BroadcastInDimOp, stablehlo::BroadcastOp,
          stablehlo::ReshapeOp, stablehlo::TransposeOp,
          stablehlo::BitcastConvertOp>(op))
    return true;
  // select and clamp are elementwise too, though StableHLO marks them only as
  // broadcasting elementwise, as their scalar operands may broadcast.
  return isa<stablehlo::StablehloDialect>(op->getDialect()) &&
         (op->hasTrait<OpTrait::Elementwise>() ||
          op->hasTrait<hlo::OpTrait::BroadcastingElementwise>()) &&
         op->getNumOperands() >= 1 && op->getNumResults() == 1;
}

bool isAliasView(Operation *op) {
  return isa<stablehlo::ReshapeOp, stablehlo::BitcastConvertOp>(op);
}

// Whether `read` reads its value through a view: its reader is a fused view in
// the value's block, so its own readers read the value.
static bool readsThroughView(OpOperand &read) {
  Operation *reader = read.getOwner();
  return isFusedView(reader) &&
         reader->getBlock() == read.get().getParentBlock();
}

bool materializesView(OpOperand &read, const BoundaryReads &boundary) {
  Operation *reader = read.getOwner();
  if (reader->getBlock() != read.get().getParentBlock())
    return true;
  if (readsThroughView(read))
    return false;
  if (isa<DistributedDialect>(reader->getDialect()))
    return boundary && boundary(read);
  if (!isa<stablehlo::StablehloDialect>(reader->getDialect()))
    return true;
  if (auto update = dyn_cast<stablehlo::DynamicUpdateSliceOp>(reader))
    return read.get() == update.getOperand();
  if (auto scatter = dyn_cast<stablehlo::ScatterOp>(reader))
    return read.getOperandNumber() < scatter.getInputs().size();
  if (isa<stablehlo::ReturnOp>(reader))
    return isa_and_present<stablehlo::WhileOp, stablehlo::IfOp,
                           stablehlo::CaseOp>(reader->getParentOp());
  return isHloCommunication(reader) ||
         isa<stablehlo::DotOp, stablehlo::DotGeneralOp,
             stablehlo::ConvolutionOp, stablehlo::CustomCallOp,
             stablehlo::FftOp, stablehlo::SortOp, stablehlo::CholeskyOp,
             stablehlo::TriangularSolveOp, stablehlo::OptimizationBarrierOp,
             stablehlo::SelectAndScatterOp, stablehlo::TupleOp,
             stablehlo::WhileOp, stablehlo::IfOp, stablehlo::CaseOp>(reader);
}

// Whether some read of `value`, directly or through aliases of it, can't fuse
// it.
static bool hasMaterializingRead(Value value, const BoundaryReads &boundary) {
  return llvm::any_of(value.getUses(), [&](OpOperand &use) {
    if (!readsThroughView(use))
      return materializesView(use, boundary);
    Operation *view = use.getOwner();
    return isAliasView(view) &&
           hasMaterializingRead(view->getResult(0), boundary);
  });
}

// Whether a dynamic_update_slice that writes in place (updatesInPlace) may
// overwrite the buffer `value` reads, so that a view of it read after the
// update must have been made before it. The buffer is followed through the ops
// that pass it on without reading it (aliases and optimization_barrier), back
// to the value that makes it and forward to every update of it. Whether the
// view's readers run after the update is not checked.
static bool mayBeOverwritten(Value value) {
  auto passedOn = [](OpOperand &use) -> Value {
    Operation *user = use.getOwner();
    if (isa<stablehlo::OptimizationBarrierOp>(user))
      return user->getResult(use.getOperandNumber());
    if (isAliasView(user))
      return user->getResult(0);
    return {};
  };
  while (Operation *op = value.getDefiningOp()) {
    if (isa<stablehlo::OptimizationBarrierOp>(op))
      value = op->getOperand(cast<OpResult>(value).getResultNumber());
    else if (isAliasView(op))
      value = op->getOperand(0);
    else
      break;
  }
  llvm::SmallVector<Value> pending = {value};
  llvm::SmallPtrSet<void *, 4> seen = {value.getAsOpaquePointer()};
  while (!pending.empty()) {
    Value buffer = pending.pop_back_val();
    for (OpOperand &use : buffer.getUses()) {
      auto update = dyn_cast<stablehlo::DynamicUpdateSliceOp>(use.getOwner());
      if (update && use.getOperandNumber() == 0 && updatesInPlace(update))
        return true;
      if (Value passed = passedOn(use);
          passed && seen.insert(passed.getAsOpaquePointer()).second)
        pending.push_back(passed);
    }
  }
  return false;
}

bool FusedViews::isMaterialized(Value view) {
  Operation *op = view.getDefiningOp();
  if (op && isAliasView(op))
    return false;
  if (hasMaterializingRead(view, boundary))
    return true;
  return op && isFusedView(op) &&
         llvm::any_of(op->getOperands(), mayBeOverwritten);
}

bool FusedViews::isUnmaterializedView(Operation *op) {
  if (!isFusedView(op) || isMaterialized(op->getResult(0)))
    return false;
  if (op->getNumOperands() == 1)
    return true;
  decideBlock(op->getBlock());
  return decided.lookup(op);
}

void FusedViews::decideBlock(Block *block) {
  if (!decidedBlocks.insert(block).second)
    return;
  for (Operation &op : *block)
    if (op.getNumOperands() > 1 && isFusedView(&op) &&
        !isMaterialized(op.getResult(0)))
      decided[&op] = extendsLessThanItHolds(&op);
}

llvm::SmallVector<OpOperand *> FusedViews::viewedReads(Value value) {
  llvm::SmallVector<OpOperand *> reads;
  llvm::SmallVector<Value> pending = {value};
  while (!pending.empty()) {
    Value next = pending.pop_back_val();
    for (OpOperand &use : next.getUses()) {
      if (readsThroughView(use) && isUnmaterializedView(use.getOwner()))
        pending.push_back(use.getOwner()->getResult(0));
      else
        reads.push_back(&use);
    }
  }
  return reads;
}

bool FusedViews::extendsLessThanItHolds(Operation *op) {
  std::optional<double> holds = staticTensorBytes(op->getResult(0).getType());
  if (!holds)
    return false;
  unsigned last = lastRead(op->getResult(0), nullptr);
  // The bytes held longer if `input` is held to `last`: none when it is held
  // that long anyway, or already charged for another input; for a view of
  // several inputs, those its inputs add in turn; otherwise its own. None
  // when a size is unknown, which keeps the buffer.
  llvm::DenseSet<Value> charged;
  auto cost = [&](auto &self, Value input) -> std::optional<double> {
    // A view of one input is held as long as that input.
    while (Operation *producer = input.getDefiningOp()) {
      if (producer->getNumOperands() != 1 || !isUnmaterializedView(producer))
        break;
      input = producer->getOperand(0);
    }
    if (!charged.insert(input).second || lastRead(input, op) >= last)
      return 0.0;
    Operation *producer = input.getDefiningOp();
    if (!producer || !isUnmaterializedView(producer))
      return staticTensorBytes(input.getType());
    double through = 0;
    for (Value operand : producer->getOperands()) {
      std::optional<double> bytes = self(self, operand);
      if (!bytes)
        return std::nullopt;
      through += *bytes;
    }
    return through;
  };
  double extended = 0;
  for (Value input : op->getOperands()) {
    std::optional<double> bytes = cost(cost, input);
    if (!bytes)
      return false;
    extended += *bytes;
  }
  return extended == 0 || extended < *holds;
}

unsigned FusedViews::lastRead(Value value, Operation *skip) {
  constexpr unsigned throughout = std::numeric_limits<unsigned>::max();
  Operation *maker = value.getDefiningOp();
  if (!maker || isa<stablehlo::ConstantOp>(maker))
    return throughout;
  Block *block = maker->getBlock();
  unsigned last = positionOf(maker);
  for (OpOperand *read : viewedReads(value)) {
    Operation *reader = block->findAncestorOpInBlock(*read->getOwner());
    if (!reader)
      return throughout;
    if (reader != skip)
      last = std::max(last, positionOf(reader));
  }
  return last;
}

unsigned FusedViews::positionOf(Operation *op) {
  if (auto found = positions.find(op); found != positions.end())
    return found->second;
  for (auto [position, member] : llvm::enumerate(*op->getBlock()))
    positions[&member] = position;
  return positions.at(op);
}

} // namespace mlir::enzyme::distributed
