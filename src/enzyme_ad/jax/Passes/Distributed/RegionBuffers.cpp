#include "src/enzyme_ad/jax/Passes/Distributed/RegionBuffers.h"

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
  // The last position reading `value`, at least `last`, following barrier
  // results; none when an op outside the region reads it.
  auto lastReader = [&](auto &self, Value value,
                        unsigned last) -> std::optional<unsigned> {
    for (OpOperand &use : value.getUses()) {
      Operation *reader = block->findAncestorOpInBlock(*use.getOwner());
      auto found = reader ? positionOf.find(reader) : positionOf.end();
      if (found == positionOf.end())
        return std::nullopt;
      last = std::max(last, found->second);
      if (auto barrier =
              dyn_cast<stablehlo::OptimizationBarrierOp>(use.getOwner())) {
        std::optional<unsigned> passed =
            self(self, barrier->getResult(use.getOperandNumber()), last);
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
    for (OpResult result : op->getResults())
      if (std::optional<unsigned> last =
              lastReader(lastReader, result, position))
        buffers.push_back({result, unsigned(position), *last});
  }
  return buffers;
}

} // namespace mlir::enzyme::distributed
