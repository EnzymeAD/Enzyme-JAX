#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTKERNELCOSTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct PrintKernelCostsPass
    : public impl::PrintKernelCostsPassBase<PrintKernelCostsPass> {
  using PrintKernelCostsPassBase::PrintKernelCostsPassBase;

  void runOnOperation() override {
    std::optional<UnitPlans> source = parseUnitPlans(unitPlans);
    if (!source) {
      getOperation().emitError() << "unknown unit-plans '" << unitPlans
                                 << "' (known: fixed, explored, guide)";
      return signalPassFailure();
    }
    if (*source == UnitPlans::Guide) {
      getOperation().emitError()
          << "not yet implemented: unit-plans=guide outside the plan search";
      return signalPassFailure();
    }
    SmallVector<DistributedKernelOp> kernels;
    getOperation()->walk(
        [&](DistributedKernelOp kernel) { kernels.push_back(kernel); });
    if (kernels.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure();

    KernelCostQuery query(*setup, "", *source, checkUnitPrices);
    bool ok = true;
    for (DistributedKernelOp kernel : kernels) {
      FailureOr<KernelReading> reading = meshFromKernel(kernel);
      if (failed(reading)) {
        ok = false;
        continue;
      }
      KernelCost cost = query.price(kernel, *reading);
      ++(cost.cached ? numKernelQueryHits : numKernelQueryMisses);
      if (!cost.latency) {
        kernel.emitError() << "kernel can't be priced: " << cost.rejection;
        ok = false;
        continue;
      }
      kernel.emitRemark()
          << "kernel cost " << llvm::formatv("{0:f3}", *cost.latency).str()
          << " slots " << canonicalSlots(*reading)
          << (cost.unit
                  ? (cost.unit->source == CostCache::UnitEntry::Source::Explored
                         ? " plan explored"
                         : " plan fixed")
                  : "")
          << (cost.cached ? " cached" : "");
    }
    if (!ok)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
