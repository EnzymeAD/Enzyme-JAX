#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"

#include "llvm/ADT/StringExtras.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTCOSTBACKENDSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct PrintCostBackendsPass
    : public impl::PrintCostBackendsPassBase<PrintCostBackendsPass> {
  void runOnOperation() override {
    getOperation().emitRemark()
        << "cost backends: " << llvm::join(registeredCostBackendNames(), ", ");
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
