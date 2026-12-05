// distributed-schedule-exported-program: orders an exported per-device
// program as XLA's latency-hiding scheduler would, before
// distributed-score-exported-program prices it in program order. See the
// pass's description in Passes.td.
//
// The steps are those of the pass's description, each implemented in the
// header named there: ExportedRegions.h (prepare), HloRoundTrip.h (HLO
// conversion, base order, write-back) and ExportedSchedulerModel.h (cost
// model and scheduler).

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/ExportedSchedulerModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/HloRoundTrip.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Timer.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DECL_SCHEDULEEXPORTEDPROGRAMPASS
#define GEN_PASS_DEF_SCHEDULEEXPORTEDPROGRAMPASS
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kSchema = "enzymexla.exported-schedule/1";

enum class ScheduleMode { Identity, Sync, LatencyHiding };

// The wall seconds each named step took, as a JSON object keyed by step.
class StepClock {
public:
  void lap(llvm::StringRef step) {
    double now = llvm::TimeRecord::getCurrentTime(true).getWallTime();
    steps.push_back({step.str(), now - last});
    last = now;
  }
  llvm::json::Object json() const {
    llvm::json::Object object;
    for (const auto &[step, seconds] : steps)
      object[step] = seconds;
    return object;
  }

private:
  double last = llvm::TimeRecord::getCurrentTime(true).getWallTime();
  std::vector<std::pair<std::string, double>> steps;
};

// The number of collectives `scheduled` issues after a different number of
// other ops than `base` does, each op placed as writeBackOrder places it.
size_t movedCollectives(ArrayRef<Operation *> ops,
                        ArrayRef<xla::HloInstruction *> base,
                        ArrayRef<xla::HloInstruction *> scheduled) {
  auto issuePoints = [&](ArrayRef<xla::HloInstruction *> sequence) {
    std::vector<std::optional<size_t>> representative =
        representativeInstructions(ops.size(), sequence);
    DenseMap<unsigned, unsigned> issuedAfter;
    unsigned placed = 0;
    for (auto [index, instruction] : llvm::enumerate(sequence)) {
      std::optional<unsigned> tag = tagOf(instruction);
      if (!tag || representative[*tag] != index || isProgramLeaf(ops[*tag]))
        continue;
      if (isHloCommunication(ops[*tag]))
        issuedAfter[*tag] = placed;
      ++placed;
    }
    return issuedAfter;
  };
  DenseMap<unsigned, unsigned> before = issuePoints(base);
  DenseMap<unsigned, unsigned> after = issuePoints(scheduled);
  return llvm::count_if(before, [&](const auto &entry) {
    return after.lookup(entry.first) != entry.second;
  });
}

// Writes `report` to `path`; nothing when it is empty.
LogicalResult writeReport(const llvm::json::Value &report, StringRef path,
                          Operation *errorAt) {
  if (path.empty())
    return success();
  std::error_code error;
  llvm::raw_fd_ostream os(path, error);
  if (error)
    return errorAt->emitError()
           << "can't write the report to " << path << ": " << error.message();
  os << llvm::formatv("{0:2}", report) << "\n";
  return success();
}

// Emits an error at each op of `entry` this pass can't schedule:
//   - send and recv, which XLA's exporter already makes asynchronous, so they
//     would not get the start and done this pass's cost model and write-back
//     expect;
//   - composite, which the exporter emits as a call without the op's
//     metadata, so no instruction would carry its tag. Inlining the
//     decomposition instead would schedule ops the entry doesn't have.
LogicalResult diagnoseUnschedulable(func::FuncOp entry) {
  bool failed = false;
  entry.walk([&](Operation *op) {
    if (!isa<stablehlo::SendOp, stablehlo::RecvOp, stablehlo::CompositeOp>(op))
      return;
    op->emitError() << "distributed-schedule-exported-program doesn't support "
                    << op->getName();
    failed = true;
  });
  return success(!failed);
}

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
            .Case("latency-hiding", ScheduleMode::LatencyHiding)
            .Default(std::nullopt);
    if (!mode) {
      module.emitError() << "unknown schedule '" << schedule
                         << "': expected latency-hiding, identity or sync";
      return signalPassFailure();
    }
    for (llvm::StringRef option :
         {refineRounds != 1 ? "refine-rounds" : "",
          depthMemoryReduction ? "depth-memory-reduction" : ""})
      if (!option.empty() && *mode != ScheduleMode::LatencyHiding) {
        module.emitError() << option
                           << " applies only to schedule=latency-hiding, not "
                           << schedule;
        return signalPassFailure();
      }
    StepClock clock;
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
        failed(diagnoseUnpriceable(prepared, /*devices=*/std::nullopt)) ||
        failed(diagnoseUnschedulable(prepared)))
      return signalPassFailure();
    SmallVector<Operation *> ops = taggedOps(prepared);
    llvm::json::Object reportJson{{"schema", kSchema}, {"schedule", schedule}};
    // writeBackOrder needs at least one op; an empty entry has nothing to
    // order.
    if (ops.empty()) {
      if (failed(writeReport(std::move(reportJson), report, module)))
        signalPassFailure();
      return;
    }
    clock.lap("prepare");

    unsigned devices = getDenseDeviceCount(getPhysicalAxes(setup->mesh));
    FailureOr<std::unique_ptr<xla::HloModule>> hlo =
        convertToAsyncHlo(prepared, devices);
    if (failed(hlo))
      return signalPassFailure();
    std::vector<xla::HloInstruction *> base = baseSequence(
        **hlo, *mode == ScheduleMode::Sync ? DonePlacement::AfterStart
                                           : DonePlacement::BeforeFirstReader);
    // Setting the base as the module's schedule checks that it is one.
    setSchedule(**hlo, base);
    clock.lap("convert");

    std::vector<xla::HloInstruction *> sequence = base;
    if (*mode == ScheduleMode::LatencyHiding) {
      FailureOr<std::vector<xla::HloInstruction *>> scheduled =
          scheduleEntry(prepared, ops, *setup, **hlo, base, reportJson, clock);
      if (failed(scheduled))
        return signalPassFailure();
      sequence = std::move(*scheduled);
      reportJson["moved_collectives"] =
          (int64_t)movedCollectives(ops, base, sequence);
    }

    unsigned barriers = writeBackOrder(ops, sequence);
    clock.lap("write_back");
    reportJson["barriers"] = (int64_t)barriers;
    reportJson["seconds"] = clock.json();
    if (failed(writeReport(std::move(reportJson), report, module)))
      signalPassFailure();
  }

private:
  // Schedules `entry` from `base` under the scorer's cost model, with the
  // mesh's per-axis overlap limits and device memory capacity, and returns the
  // entry computation's sequence. Round 0 prices compute op by op; each
  // refinement round spreads the region prices of the previous round's order
  // over its ops (spreadRegionPrices) and schedules again from `base`. Each
  // round's statistics go to the report's "rounds".
  FailureOr<std::vector<xla::HloInstruction *>>
  scheduleEntry(func::FuncOp entry, ArrayRef<Operation *> ops,
                const CostSetup &setup, xla::HloModule &hlo,
                ArrayRef<xla::HloInstruction *> base,
                llvm::json::Object &reportJson, StepClock &clock) {
    lns::Machine machine = lns::Machine::build(setup.mesh, {});
    FailureOr<CollectiveCosts> collectives =
        priceCollectives(ops, setup, machine);
    if (failed(collectives))
      return failure();
    std::vector<double> perOp = perOpPrices(ops, setup);
    llvm::json::Array rounds;
    std::vector<xla::HloInstruction *> sequence;
    for (uint64_t round = 0; round <= uint64_t(refineRounds); ++round) {
      std::vector<double> prices = perOp;
      if (round > 0) {
        FailureOr<std::vector<double>> spread =
            spreadRegionPrices(entry, sequence, perOp, setup);
        if (failed(spread))
          return failure();
        prices = std::move(*spread);
      }
      auto costs = std::make_shared<const InstructionCosts>(
          instructionCosts(base, prices, *collectives));
      SchedulerRun run = runLatencyHidingScheduler(
          hlo, base, costs, axisOverlapLimits(setup.mesh), machine.capacity,
          depthMemoryReduction);
      sequence = std::move(run.sequence);
      rounds.push_back(schedulerJson(run));
      clock.lap(round == 0 ? "schedule" : "refine_" + std::to_string(round));
    }
    reportJson["rounds"] = std::move(rounds);
    return sequence;
  }

  static llvm::json::Object schedulerJson(const SchedulerRun &run) {
    auto seconds = [](double nanoseconds) { return nanoseconds * 1e-9; };
    return llvm::json::Object{
        {"estimate_before", seconds(run.timeBefore)},
        {"estimate_after", seconds(run.timeAfter)},
        {"memory_peak_before", run.peakBefore},
        {"memory_peak_after", run.peakAfter},
        {"memory_limit", run.memoryLimit
                             ? llvm::json::Value((int64_t)*run.memoryLimit)
                             : llvm::json::Value(nullptr)},
        {"memory_limit_source", run.limitSource},
        {"memory_limit_exceeded",
         run.memoryLimit && uint64_t(run.peakAfter) > *run.memoryLimit},
        {"memory_input_output", (int64_t)run.inputOutputBytes}};
  }
};

} // namespace

// The pass is registered here rather than with the distributed passes, so
// that only binaries linking this library carry it and its XLA dependencies.
static PassRegistration<ScheduleExportedProgramPass> registration;

} // namespace mlir::enzyme::distributed
