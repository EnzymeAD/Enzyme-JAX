// Checks that the lowering kept the order the plan search wrote: the kernels
// and collectives tagged with their place in their body's order
// (applyBodyOrder's distributed.order) still come in that order.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_CHECKORDERPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct CheckOrderPass : public impl::CheckOrderPassBase<CheckOrderPass> {
  using CheckOrderPassBase::CheckOrderPassBase;

  void runOnOperation() override {
    bool ordered = true;
    getOperation()->walk([&](DistributedFunctionOp function) {
      std::optional<int64_t> previous;
      unsigned tagged = 0;
      for (Operation &op : function.getBody().front()) {
        auto position = op.getAttrOfType<IntegerAttr>(kOrderAttrName);
        if (!position)
          continue;
        ++tagged;
        int64_t value = position.getInt();
        if (previous && value <= *previous) {
          op.emitError() << "distributed-check-order: at place " << value
                         << " of its body's order, after place " << *previous;
          ordered = false;
        }
        previous = value;
      }
      if (tagged > 0)
        function.emitRemark()
            << "check-order: " << tagged << " tagged ops in order";
    });
    if (!ordered)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
