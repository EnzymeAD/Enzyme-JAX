// distributed-schedule-exported-program: orders an exported per-device
// program as XLA's latency-hiding scheduler would, before
// distributed-score-exported-program prices it in program order. See the
// pass's description in Passes.td.
//
// The pass's steps are those of the description: prepare the entry
// (ExportedRegions.h), convert it to HLO with async collectives and set its
// own order as the base schedule, order it, and write the order back
// (HloRoundTrip.h).

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/HloRoundTrip.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DECL_SCHEDULEEXPORTEDPROGRAMPASS
#define GEN_PASS_DEF_SCHEDULEEXPORTEDPROGRAMPASS
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/Passes.h.inc"

namespace {

enum class ScheduleMode { Identity, Sync };

struct ScheduleExportedProgramPass
    : public impl::ScheduleExportedProgramPassBase<
          ScheduleExportedProgramPass> {
  using ScheduleExportedProgramPassBase::ScheduleExportedProgramPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::optional<ScheduleMode> mode =
        llvm::StringSwitch<std::optional<ScheduleMode>>(schedule)
            .Case("identity", ScheduleMode::Identity)
            .Case("sync", ScheduleMode::Sync)
            .Default(std::nullopt);
    if (!mode) {
      module.emitError() << "unknown schedule '" << schedule
                         << "': expected identity or sync";
      return signalPassFailure();
    }
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.
    FailureOr<func::FuncOp> found = findScoringEntry(module, entry);
    if (failed(found))
      return signalPassFailure();
    func::FuncOp prepared = *found;
    makeScoringEntryPublic(module, prepared);
    OpPassManager preparation(ModuleOp::getOperationName());
    addScoringPreparationPasses(preparation);
    if (failed(runPipeline(preparation, module)) ||
        failed(diagnoseUnpriceable(prepared)))
      return signalPassFailure();
    SmallVector<Operation *> ops = taggedOps(prepared);
    if (ops.empty())
      return;

    unsigned devices = getDenseDeviceCount(getPhysicalAxes(setup->mesh));
    FailureOr<std::unique_ptr<xla::HloModule>> hlo =
        convertToAsyncHlo(prepared, devices);
    if (failed(hlo))
      return signalPassFailure();
    std::vector<xla::HloInstruction *> base = baseSequence(
        **hlo, *mode == ScheduleMode::Sync ? DonePlacement::AfterStart
                                           : DonePlacement::BeforeFirstReader);
    if (failed(setSchedule(**hlo, base, prepared)))
      return signalPassFailure();
    const xla::HloInstructionSequence &scheduled =
        (*hlo)->schedule().sequence((*hlo)->entry_computation());
    if (failed(writeBackOrder(ops, scheduled.instructions())))
      return signalPassFailure();
  }
};

} // namespace

// The pass is registered here rather than with the distributed passes, so
// that only binaries linking this library carry it and its XLA dependencies.
static PassRegistration<ScheduleExportedProgramPass> registration;

} // namespace mlir::enzyme::distributed
