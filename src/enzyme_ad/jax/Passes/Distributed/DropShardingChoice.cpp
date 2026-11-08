#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_DROPSHARDINGCHOICEPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct DropShardingChoicePass
    : public impl::DropShardingChoicePassBase<DropShardingChoicePass> {
  using DropShardingChoicePassBase::DropShardingChoicePassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    module->removeAttr(kDeriveOperatorsAttr);
    module->removeAttr(kLocalEdgeBreaksAttr);
    module->removeAttr(kMeshPrimesAttr);
    module->walk(
        [](Operation *op) { op->removeAttr(kShardingChoiceAttrName); });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
