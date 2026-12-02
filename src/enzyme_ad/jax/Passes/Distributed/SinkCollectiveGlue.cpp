// Moves the glue on a lowered collective's result (a reshape, a transpose) to
// just before its first consumer, so that an executor running the program in
// order waits for the collective where the result is used rather than where
// it was issued.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"

#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/DenseSet.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_SINKCOLLECTIVEGLUEPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Whether `op` only rearranges data, as a collective lowering's glue does,
// rather than computing: inlined kernel compute carries distributed.latency
// and stays where the kernel was.
bool isLayoutGlue(Operation *op) {
  return isa<stablehlo::ReshapeOp, stablehlo::TransposeOp,
             stablehlo::BitcastConvertOp, stablehlo::SliceOp,
             stablehlo::DynamicSliceOp, stablehlo::ConcatenateOp>(op) &&
         !op->hasAttr(kLatencyAttrName);
}

// Sinks the result-side glue of `block`'s collectives: a layout op reading
// a collective's result or such glue in the block; its other operands (a
// slice's indices) are defined earlier, so moving it later keeps them.
// Glue is visited last first, so a chain lands in order before its consumer.
void sinkGlue(Block &block) {
  llvm::DenseSet<Operation *> resultSide;
  SmallVector<Operation *> glue;
  for (Operation &op : block) {
    if (isHloCommunication(&op)) {
      resultSide.insert(&op);
      continue;
    }
    if (isLayoutGlue(&op) && llvm::any_of(op.getOperands(), [&](Value operand) {
          Operation *definition = operand.getDefiningOp();
          return definition && resultSide.contains(definition);
        })) {
      resultSide.insert(&op);
      glue.push_back(&op);
    }
  }
  // isBeforeInBlock renumbers the block after each move, so this costs the
  // block's size per glue op; a lowered program has a few glue ops per
  // collective.
  for (Operation *op : llvm::reverse(glue)) {
    Operation *firstUser = nullptr;
    for (Operation *user : op->getUsers()) {
      Operation *inBlock = block.findAncestorOpInBlock(*user);
      if (inBlock && (!firstUser || inBlock->isBeforeInBlock(firstUser)))
        firstUser = inBlock;
    }
    if (firstUser && firstUser != op->getNextNode())
      op->moveBefore(firstUser);
  }
}

struct SinkCollectiveGluePass
    : public impl::SinkCollectiveGluePassBase<SinkCollectiveGluePass> {
  using SinkCollectiveGluePassBase::SinkCollectiveGluePassBase;

  void runOnOperation() override {
    getOperation()->walk([](Block *block) { sinkGlue(*block); });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
