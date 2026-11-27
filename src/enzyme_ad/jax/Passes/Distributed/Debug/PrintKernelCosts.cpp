#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTKERNELCOSTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// How the cost remark names a unit's plan.
std::string planText(const CostCache::UnitEntry &unit) {
  switch (unit.source) {
  case CostCache::UnitEntry::Source::Fixed:
    return " plan fixed";
  case CostCache::UnitEntry::Source::Explored:
    return " plan explored";
  case CostCache::UnitEntry::Source::Guide:
    return " plan guide level " + std::to_string(*unit.level) + " " +
           lns::formatPlan(*unit.flatPlan);
  case CostCache::UnitEntry::Source::Sparse:
    return " plan sparse " + *unit.segmentPlan;
  }
  llvm_unreachable("unknown unit plan source");
}

struct PrintKernelCostsPass
    : public impl::PrintKernelCostsPassBase<PrintKernelCostsPass> {
  using PrintKernelCostsPassBase::PrintKernelCostsPassBase;

  void runOnOperation() override {
    std::optional<UnitPlans> source = parseUnitPlans(unitPlans);
    if (!source) {
      getOperation().emitError() << "unknown unit-plans '" << unitPlans
                                 << "' (known: fixed, explored, guide, sparse)";
      return signalPassFailure();
    }
    // Solve mode: no frontiers, no archive.
    GuideUnitOptions guide{unitBudgetDoublings, finishLevel};
    SparseUnitOptions sparse{unitBudgetDoublings};
    std::optional<std::string> optionsError =
        *source == UnitPlans::Guide    ? guideUnitOptionsError(guide)
        : *source == UnitPlans::Sparse ? sparseUnitOptionsError(sparse)
                                       : std::nullopt;
    if (optionsError) {
      getOperation().emitError() << *optionsError;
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

    KernelCostQuery query(*setup, "", *source, checkUnitPrices, guide, sparse);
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
      kernel.emitRemark() << "kernel cost "
                          << llvm::formatv("{0:f3}", *cost.latency).str()
                          << " slots " << canonicalSlots(*reading)
                          << (cost.unit ? planText(*cost.unit) : "")
                          << (cost.cached ? " cached" : "");
    }
    if (!ok)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
