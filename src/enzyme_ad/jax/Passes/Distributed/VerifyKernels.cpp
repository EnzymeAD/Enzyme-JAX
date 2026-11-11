#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_DISTRIBUTEDVERIFYKERNELSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

// The per-op invariants (slot disjointness, except between the slots a
// derivation unit's distributed.slot_conflicts does not list; per-tensor
// sharding-axis uniqueness) live in the op verifiers. Calling them here makes
// them hold at the entry of search and the exit of the frontend regardless of
// whether the surrounding PassManager or the CLI has the verifier enabled.
LogicalResult verifyDistributedOps(Operation *root) {
  WalkResult result = root->walk([](Operation *op) {
    if (isa<DistributedKernelOp, DistributedFunctionOp, DistributedCallOp>(
            op) &&
        failed(mlir::verify(op, /*verifyRecursively=*/false)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// Fails on a kernel whose partitioning_axes hold a factor of a physical mesh
// axis. Before the search, kernel axes are logical, device-local or
// replicated: the search binds only logical axes to the mesh, and a physical
// factor on a kernel makes MakeReplicationsExplicit loop. After the search
// kernels do hold physical factors, so this checks the pipeline's output
// rather than being an op verifier.
//
// Kernels may be hand-written, so a slot whose group is not an axis.product
// (a block argument, say) is reported. The axis.product verifier requires its
// factors to come from axis.factor, whose axis must implement
// AxisTypeInterface, which axis.segment results do not; so each factor's
// provenance axis exists and is a root axis.
static LogicalResult verifyNoPhysicalKernelFactors(Operation *root) {
  WalkResult result = root->walk([](DistributedKernelOp kernel) {
    for (auto [slot, group] : llvm::enumerate(kernel.getPartitioningAxes())) {
      auto factors = axis::getProductProvenanceFactors(
          cast<TypedValue<axis::FactorGroupType>>(group));
      if (failed(factors)) {
        kernel.emitError() << "partitioning_axes slot " << slot
                           << " is not defined by an axis.product";
        return WalkResult::interrupt();
      }
      for (TypedValue<axis::AxisFactorType> factor : *factors) {
        auto provenance = axis::getFactorProvenanceAxis(factor);
        assert(succeeded(provenance) && "axis.product factors are axis.factor");
        if (isa<PhysicalCommAxisType>(provenance->getType())) {
          kernel.emitError()
              << "partitioning_axes slot " << slot
              << " holds a factor of the physical axis "
              << provenance->getType()
              << "; only the search binds kernels to physical axes";
          return WalkResult::interrupt();
        }
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

namespace {
struct DistributedVerifyKernelsPass
    : public impl::DistributedVerifyKernelsPassBase<
          DistributedVerifyKernelsPass> {
  using DistributedVerifyKernelsPassBase::DistributedVerifyKernelsPassBase;

  void runOnOperation() override {
    if (failed(verifyDistributedOps(getOperation())) ||
        failed(verifyNoPhysicalKernelFactors(getOperation())))
      signalPassFailure();
  }
};
} // namespace

} // namespace mlir::enzyme::distributed
