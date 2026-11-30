#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTEXPORTEDREGIONSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Compact decimal, so hand-computed values can be matched textually.
std::string shortest(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%g", value);
  return text;
}

struct PrintExportedRegionsPass
    : public impl::PrintExportedRegionsPassBase<PrintExportedRegionsPass> {
  using PrintExportedRegionsPassBase::PrintExportedRegionsPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.
    FailureOr<func::FuncOp> function = findScoringEntry(module, entry);
    if (failed(function))
      return signalPassFailure();

    // The scoring pass inlines calls before cutting; this pass reads the
    // entry as given, so it checks what cutRegions assumes.
    if (!function->getBody().hasOneBlock()) {
      function->emitError() << "the entry must be one block";
      return signalPassFailure();
    }
    WalkResult calls = function->walk([](func::CallOp call) {
      call.emitError() << "the entry must have no calls; the scoring pass "
                          "inlines them first";
      return WalkResult::interrupt();
    });
    if (calls.wasInterrupted())
      return signalPassFailure();
    RegionCut cut = cutRegions(*function);
    FailureOr<RegionPricingStats> stats =
        priceRegions(cut, *setup, normalizeOffsets);
    if (failed(stats))
      return signalPassFailure();

    for (auto [index, region] : llvm::enumerate(cut.regions))
      // At the location alone: emitting on the op would print it, and
      // printing verifies it, per remark.
      emitRemark(region.ops.front()->getLoc())
          << "region " << index << " depth " << region.depth << " ops "
          << region.ops.size() << " inputs " << region.inputs.size()
          << " outputs " << region.outputs.size() << " latency "
          << shortest(region.latency) << " representative "
          << region.representative << " multiplicity " << region.multiplicity;
    module.emitRemark() << "regions " << cut.regions.size() << " unique text "
                        << stats->uniqueText << " normalized "
                        << stats->uniqueNormalized << " invocations "
                        << stats->invocations << " cache hits "
                        << stats->cacheHits;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
