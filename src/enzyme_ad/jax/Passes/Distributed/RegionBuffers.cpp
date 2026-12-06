#include "src/enzyme_ad/jax/Passes/Distributed/RegionBuffers.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <optional>

namespace mlir::enzyme::distributed {

llvm::SmallVector<RegionBuffer> regionBuffers(llvm::ArrayRef<Operation *> ops) {
  llvm::SmallVector<RegionBuffer> buffers;
  if (ops.empty())
    return buffers;
  Block *block = ops.front()->getBlock();
  llvm::DenseMap<Operation *, unsigned> positionOf;
  for (auto [position, op] : llvm::enumerate(ops)) {
    assert(op->getBlock() == block && "a region's ops share one block");
    positionOf[op] = position;
  }
  // An in-place update's result, like a barrier's, is the buffer it passes
  // on (RegionBuffers.h).
  auto passedOn = [](OpOperand &use) -> Value {
    Operation *user = use.getOwner();
    if (isa<stablehlo::OptimizationBarrierOp>(user))
      return user->getResult(use.getOperandNumber());
    auto update = dyn_cast<stablehlo::DynamicUpdateSliceOp>(user);
    if (update && use.getOperandNumber() == 0 && updatesInPlace(update))
      return update.getResult();
    return {};
  };
  // The last position reading `value`, at least `last`, following the results
  // that pass it on; none when an op outside the region reads it.
  auto lastReader = [&](auto &self, Value value,
                        unsigned last) -> std::optional<unsigned> {
    for (OpOperand &use : value.getUses()) {
      Operation *reader = block->findAncestorOpInBlock(*use.getOwner());
      auto found = reader ? positionOf.find(reader) : positionOf.end();
      if (found == positionOf.end())
        return std::nullopt;
      last = std::max(last, found->second);
      if (Value result = passedOn(use)) {
        std::optional<unsigned> passed = self(self, result, last);
        if (!passed)
          return std::nullopt;
        last = *passed;
      }
    }
    return last;
  };
  for (auto [position, op] : llvm::enumerate(ops)) {
    if (isa<stablehlo::ConstantOp, stablehlo::OptimizationBarrierOp>(op))
      continue;
    if (auto update = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op);
        update && updatesInPlace(update))
      continue;
    for (OpResult result : op->getResults())
      if (std::optional<unsigned> last =
              lastReader(lastReader, result, position))
        buffers.push_back({result, unsigned(position), *last});
  }
  return buffers;
}

} // namespace mlir::enzyme::distributed
