#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Support/DebugStringHelper.h"
#include "llvm/Support/FormatVariadic.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTUNITPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  return llvm::formatv("{0:f3}", latency).str();
}

// The shape of a device's local tensor, `2x1x4`: the priced local type's shape.
std::string formatLocalShape(const TensorAssignment &tensor, Type elementType) {
  return llvm::join(
      llvm::map_range(getLocalType(tensor, elementType).getShape(),
                      [](int64_t extent) { return std::to_string(extent); }),
      "x");
}

struct PrintUnitPlansPass
    : public impl::PrintUnitPlansPassBase<PrintUnitPlansPass> {
  using PrintUnitPlansPassBase::PrintUnitPlansPassBase;

  void runOnOperation() override {
    SmallVector<DistributedKernelOp> units;
    getOperation()->walk([&](DistributedKernelOp kernel) {
      if (kernel->hasAttr(kDerivationUnitAttrName))
        units.push_back(kernel);
    });
    if (units.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure();
    KernelCostQuery query(*setup);

    bool ok = true;
    for (DistributedKernelOp unit : units)
      ok &= succeeded(printPlan(unit, query));
    if (!ok)
      signalPassFailure();
  }

  // The terms and their prices are the cached entry's, as the search sees
  // them. The contract, the chosen string and the derivation come from
  // choosePlan, which is deterministic, so they describe the same plan.
  LogicalResult printPlan(DistributedKernelOp unit, KernelCostQuery &query) {
    FailureOr<KernelReading> reading = meshFromKernel(unit);
    if (failed(reading))
      return failure();
    Operation *op = &unit.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
    if (failed(contract))
      return failure();
    FailureOr<MaterializedPlan> plan = choosePlan(op, *contract);
    if (failed(plan))
      return failure();
    KernelCost cost = query.price(unit, *reading);
    if (!cost.latency)
      return unit.emitError() << "unit can't be priced: " << cost.rejection;
    assert(cost.unit->frontierIndex == plan->plan.frontierIndex &&
           "the cached plan is the printed one");

    Type elementType = Float32Type::get(unit.getContext());
    InFlightDiagnostic remark = unit.emitRemark();
    remark << "unit plan: contract " << mlir::debugString(plan->contract)
           << " chose "
           << (plan->plan.frontierIndex
                   ? std::to_string(*plan->plan.frontierIndex)
                   : "base")
           << ": " << mlir::debugString(plan->chosen) << " by "
           << plan->derivationText << " cost " << formatLatency(*cost.latency);
    for (auto [index, term, assignment] :
         llvm::enumerate(cost.unit->terms, plan->plan.assignments))
      remark << "\n  term " << index << " " << term.kind << ": "
             << term.placement << " local "
             << formatLocalShape(assignment.inputs.front(), elementType)
             << " -> "
             << formatLocalShape(assignment.outputs.front(), elementType)
             << " cost " << formatLatency(term.latency);
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
