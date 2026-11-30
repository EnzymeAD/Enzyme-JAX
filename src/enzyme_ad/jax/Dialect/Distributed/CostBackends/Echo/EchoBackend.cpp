// A test-only optional cost backend, registered as "echo", that prices every
// top-level op of a kernel at 1 ns. It exists to show that a backend linked
// in from its own library, behind a build flag, is found by device_target.

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::enzyme::distributed {
namespace {

class EchoBackend : public CostBackend {
public:
  llvm::StringRef name() const override { return "echo"; }

  LogicalResult annotate(ModuleOp kernelModule,
                         const CostTarget &target) override {
    auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
    assert(kernel && "a kernel module holds func.func @kernel");
    for (Operation &op : kernel.getBody().front().without_terminator())
      setLatency(&op, 1.0);
    return success();
  }
};

const CostBackendRegistrar registrar("echo", [] {
  return std::make_unique<EchoBackend>();
});

} // namespace
} // namespace mlir::enzyme::distributed
