// distributed-schedule-exported-program: orders an exported per-device
// program as XLA's latency-hiding scheduler would, before
// distributed-score-exported-program prices it in program order. See the
// pass's description in Passes.td.
//
// The steps are those of the pass's description, each implemented in the
// header named there: ExportedRegions.h (prepare), HloRoundTrip.h (HLO
// conversion, base order, write-back) and ExportedSchedulerModel.h (cost
// model and scheduler).
//
// A program that branches on partition_id (a merged pipeline program) is
// scheduled as XLA and a pipeline runtime would run it: each branch of each
// case is its own entry, scheduled on its own, and the order around the cases
// is kept.

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/ExportedSchedulerModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/HloRoundTrip.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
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

// The wall seconds each named step took, as a JSON object keyed by step. A
// step taken more than once (once per scheduled branch) sums its laps.
class StepClock {
public:
  void lap(llvm::StringRef step) {
    double now = llvm::TimeRecord::getCurrentTime(true).getWallTime();
    steps[step] += now - last;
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
  llvm::StringMap<double> steps;
};

// A branch of a case as an entry function of its own, as a pipeline runtime
// compiles each stage. The values the branch reads from outside become
// parameters, except program leaves (constants and partition_id), which are
// cloned in, so that they stay constants as in the stage's executable.
struct BranchEntry {
  func::FuncOp function;
  // Maps the function's parameters and cloned leaves to the outside values
  // they stand for.
  IRMapping outside;
  llvm::SmallPtrSet<Operation *, 4> clonedLeaves;
};

// Clones `branch` into a new private function of `module`.
BranchEntry extractBranch(Region &branch, ModuleOp module) {
  SetVector<Value> captured;
  getUsedValuesDefinedAbove(branch, captured);
  SmallVector<Value> parameters, leaves;
  for (Value value : captured) {
    Operation *producer = value.getDefiningOp();
    (producer && isProgramLeaf(producer) ? leaves : parameters)
        .push_back(value);
  }
  Operation *terminator = branch.front().getTerminator();
  OpBuilder builder(module.getContext());
  auto function = func::FuncOp::create(
      builder, branch.getParentOp()->getLoc(), "branch",
      builder.getFunctionType(ValueRange(parameters).getTypes(),
                              terminator->getOperandTypes()));
  function.setPrivate();
  SymbolTable(module).insert(function);

  BranchEntry entry{function, {}};
  IRMapping inside;
  builder.setInsertionPointToStart(function.addEntryBlock());
  for (auto [value, parameter] :
       llvm::zip_equal(parameters, function.getArguments())) {
    inside.map(value, parameter);
    entry.outside.map(parameter, value);
  }
  for (Value value : leaves) {
    Operation *leaf = builder.clone(*value.getDefiningOp());
    entry.clonedLeaves.insert(leaf);
    Value clone = leaf->getResult(cast<OpResult>(value).getResultNumber());
    inside.map(value, clone);
    entry.outside.map(clone, value);
  }
  for (Operation &op : branch.front().without_terminator())
    builder.clone(op, inside);
  func::ReturnOp::create(
      builder, terminator->getLoc(),
      llvm::map_to_vector(terminator->getOperands(),
                          [&](Value value) { return inside.lookup(value); }));
  return entry;
}

// Replaces the ops of `branch` with those of `entry`, the branch extracted by
// extractBranch and since reordered, and erases the function.
void restoreBranch(Region &branch, BranchEntry &entry) {
  Block &block = branch.front();
  block.clear();
  OpBuilder builder = OpBuilder::atBlockEnd(&block);
  Block &body = entry.function.getBody().front();
  for (Operation &op : body.without_terminator())
    // A cloned leaf stands for the outside value it was cloned from.
    if (!entry.clonedLeaves.contains(&op))
      builder.clone(op, entry.outside);
  auto ret = cast<func::ReturnOp>(body.getTerminator());
  stablehlo::ReturnOp::create(
      builder, ret.getLoc(),
      llvm::map_to_vector(ret.getOperands(), [&](Value value) {
        return entry.outside.lookup(value);
      }));
  entry.function.erase();
}

// Writes a wait (a stablehlo.optimization_barrier, as writeBackOrder writes)
// right before `caseOp` on each collective of its block that a branch reads
// and nothing before the case has read, and returns how many it wrote. A
// conditional, like a pipeline stage's executable, takes what its branches
// read as operands, so it starts only once those collectives are done; the
// scorer, which inlines a device class's branch, would otherwise take the
// first reader inside the branch as the receive. The case and every later
// use read the barrier.
unsigned waitBeforeCase(stablehlo::CaseOp caseOp) {
  Block &block = *caseOp->getBlock();
  SetVector<Value> captured;
  getUsedValuesDefinedAbove(caseOp->getRegions(), captured);
  SetVector<Operation *> collectives;
  for (Value value : captured)
    if (Operation *producer = value.getDefiningOp();
        producer && producer->getBlock() == &block &&
        isHloCommunication(producer) &&
        llvm::none_of(producer->getUsers(), [&](Operation *user) {
          Operation *reader = block.findAncestorOpInBlock(*user);
          return reader != caseOp && reader->isBeforeInBlock(caseOp);
        }))
      collectives.insert(producer);
  OpBuilder builder(caseOp);
  for (Operation *collective : collectives) {
    auto barrier = stablehlo::OptimizationBarrierOp::create(
        builder, collective->getLoc(), collective->getResultTypes(),
        collective->getResults());
    barrier->setAttr(kScheduleWaitAttrName, builder.getUnitAttr());
    for (auto [result, waited] :
         llvm::zip_equal(collective->getResults(), barrier.getResults()))
      result.replaceAllUsesExcept(waited, barrier);
  }
  return collectives.size();
}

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

  void getDependentDialects(DialectRegistry &registry) const override {
    ScheduleExportedProgramPassBase::getDependentDialects(registry);
    addScoringPreparationDialects(registry);
  }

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
    unsigned devices = getDenseDeviceCount(getPhysicalAxes(setup->mesh));
    FailureOr<func::FuncOp> found = findScoringEntry(module, entry);
    if (failed(found))
      return signalPassFailure();
    func::FuncOp prepared = *found;
    makeScoringEntryPublic(module, prepared);
    OpPassManager preparation(ModuleOp::getOperationName());
    addScoringPreparationPasses(preparation);
    if (failed(runPipeline(preparation, module)) ||
        failed(diagnoseUnpriceable(prepared, devices)) ||
        failed(diagnoseUnschedulable(prepared)))
      return signalPassFailure();
    clock.lap("prepare");
    FailureOr<llvm::json::Object> scheduled = scheduleBody(
        module, prepared, /*programEntry=*/true, *mode, *setup, devices, clock);
    if (failed(scheduled))
      return signalPassFailure();
    llvm::json::Object reportJson = std::move(*scheduled);
    reportJson["schema"] = kSchema;
    reportJson["schedule"] = schedule;
    reportJson["seconds"] = clock.json();
    if (failed(writeReport(std::move(reportJson), report, module)))
      signalPassFailure();
  }

private:
  // Schedules `entry`, a function of `module`, by `mode` and returns its
  // report. An entry whose body has cases is scheduled branch by branch
  // (scheduleBranches), else as a whole (scheduleFunction). `programEntry`
  // says whether `entry` is the program's entry rather than a branch.
  FailureOr<llvm::json::Object>
  scheduleBody(ModuleOp module, func::FuncOp entry, bool programEntry,
               ScheduleMode mode, const CostSetup &setup, unsigned devices,
               StepClock &clock) {
    SmallVector<stablehlo::CaseOp> cases =
        llvm::to_vector(entry.getBody().front().getOps<stablehlo::CaseOp>());
    if (cases.empty())
      return scheduleFunction(entry, programEntry, mode, setup, devices, clock);
    return scheduleBranches(module, entry, programEntry, cases, mode, setup,
                            devices, clock);
  }

  // Schedules each branch of `cases`, the cases of `entry`'s body, as an
  // entry of its own, as a pipeline runtime runs each stage's executable and
  // XLA schedules each branch computation of a conditional on its own.
  // diagnoseUnpriceable has checked that every case branches on partition_id,
  // so the device classes the scorer splits take each branch's order as
  // scheduled here.
  //
  // The ops around the cases keep their program order under every schedule:
  // the scorer reads each collective there as waited for at its first
  // reader.
  //  - Under schedule=sync the body is written back with each case as one
  //    op, so that those collectives are waited for where issued.
  //  - Under both latency-hiding and sync, a collective a branch reads is
  //    waited for no later than right before its case (waitBeforeCase).
  //
  // The report lists each branch's own report under "branches". Its
  // "barriers" counts those of the branches and those written around the
  // cases; its "moved_collectives" sums the branches'.
  FailureOr<llvm::json::Object>
  scheduleBranches(ModuleOp module, func::FuncOp entry, bool programEntry,
                   ArrayRef<stablehlo::CaseOp> cases, ScheduleMode mode,
                   const CostSetup &setup, unsigned devices, StepClock &clock) {
    llvm::json::Array branches;
    int64_t barriers = 0, moved = 0;
    for (size_t caseIndex = 0; caseIndex < cases.size(); ++caseIndex) {
      stablehlo::CaseOp caseOp = cases[caseIndex];
      for (auto [branchIndex, branch] : llvm::enumerate(caseOp.getBranches())) {
        BranchEntry branchEntry = extractBranch(branch, module);
        clock.lap("branch_copies");
        FailureOr<llvm::json::Object> branchReport =
            scheduleBody(module, branchEntry.function, /*programEntry=*/false,
                         mode, setup, devices, clock);
        restoreBranch(branch, branchEntry);
        clock.lap("branch_copies");
        if (failed(branchReport))
          return failure();
        barriers += *branchReport->getInteger("barriers");
        moved += branchReport->getInteger("moved_collectives").value_or(0);
        branchReport->insert({"case", int64_t(caseIndex)});
        branchReport->insert({"branch", int64_t(branchIndex)});
        branches.push_back(std::move(*branchReport));
      }
    }
    if (mode == ScheduleMode::Sync) {
      FailureOr<llvm::json::Object> around =
          scheduleFunction(entry, programEntry, mode, setup, devices, clock);
      if (failed(around))
        return failure();
      barriers += *around->getInteger("barriers");
    }
    if (mode != ScheduleMode::Identity)
      for (stablehlo::CaseOp caseOp : cases)
        barriers += waitBeforeCase(caseOp);
    llvm::json::Object reportJson{{"branches", std::move(branches)},
                                  {"barriers", barriers}};
    if (mode == ScheduleMode::LatencyHiding)
      reportJson["moved_collectives"] = moved;
    return reportJson;
  }

  // Schedules `entry` as a whole, steps 2 to 5 of the pass's description, and
  // returns its report. Each case in `entry` is ordered as one op; only
  // scheduleBranches's schedule=sync call reaches an entry that has cases.
  // Only the program's entry donates arguments (donations); a branch's
  // parameters are its case's operands, which the case doesn't give up.
  FailureOr<llvm::json::Object>
  scheduleFunction(func::FuncOp entry, bool programEntry, ScheduleMode mode,
                   const CostSetup &setup, unsigned devices, StepClock &clock) {
    SmallVector<Operation *> ops = taggedOps(entry);
    llvm::json::Object reportJson{{"barriers", 0}};
    // writeBackOrder needs at least one op; an empty entry has nothing to
    // order.
    if (ops.empty())
      return reportJson;

    FailureOr<std::unique_ptr<xla::HloModule>> hlo =
        convertToAsyncHlo(entry, devices);
    if (failed(hlo))
      return failure();
    std::vector<xla::HloInstruction *> base = baseSequence(
        **hlo, mode == ScheduleMode::Sync ? DonePlacement::AfterStart
                                          : DonePlacement::BeforeFirstReader);
    // Setting the base as the module's schedule checks that it is one.
    setSchedule(**hlo, base);
    clock.lap("convert");

    std::vector<xla::HloInstruction *> sequence = base;
    if (mode == ScheduleMode::LatencyHiding) {
      SmallVector<unsigned> donatedResults;
      if (programEntry)
        for (std::optional<unsigned> result : donations(entry))
          if (result)
            donatedResults.push_back(*result);
      FailureOr<std::vector<xla::HloInstruction *>> scheduled = scheduleEntry(
          entry, ops, setup, **hlo, base, donatedResults, reportJson, clock);
      if (failed(scheduled))
        return failure();
      sequence = std::move(*scheduled);
      reportJson["moved_collectives"] =
          (int64_t)movedCollectives(ops, base, sequence);
    }

    reportJson["barriers"] = (int64_t)writeBackOrder(ops, sequence);
    clock.lap("write_back");
    return reportJson;
  }

  // Schedules `entry` from `base` under the scorer's cost model, with the
  // mesh's per-axis overlap limits and device memory capacity, and returns the
  // entry computation's sequence. `donatedResults` are the entry's results
  // the memory limit counts once with the arguments they replace.
  //
  // Round 0 prices compute op by op; each refinement round spreads the region
  // prices of the previous round's order over its ops (spreadRegionPrices)
  // and schedules again from `base`. A round's schedule replaces the order it
  // started with (`base` for round 0, else the previous round's) unless its
  // peak exceeds the memory limit. The scheduler treats the limit only as a
  // preference: greedy choices made while well under it can hold values live
  // that later push the peak far past it. The order a round started with is
  // within the limit, as the limit is at least `base`'s peak. Each round's
  // statistics and outcome go to the report's "rounds".
  FailureOr<std::vector<xla::HloInstruction *>>
  scheduleEntry(func::FuncOp entry, ArrayRef<Operation *> ops,
                const CostSetup &setup, xla::HloModule &hlo,
                ArrayRef<xla::HloInstruction *> base,
                ArrayRef<unsigned> donatedResults,
                llvm::json::Object &reportJson, StepClock &clock) {
    lns::Machine machine = lns::Machine::build(setup.mesh, {});
    FailureOr<CollectiveCosts> collectives =
        priceCollectives(ops, setup, machine);
    if (failed(collectives))
      return failure();
    std::vector<double> perOp = perOpPrices(ops, setup);
    llvm::json::Array rounds;
    std::vector<xla::HloInstruction *> sequence(base.begin(), base.end());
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
          donatedResults, depthMemoryReduction);
      rounds.push_back(schedulerJson(run));
      if (!run.exceedsMemoryLimit())
        sequence = std::move(run.sequence);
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
        {"memory_limit_exceeded", run.exceedsMemoryLimit()},
        {"memory_input_output", (int64_t)run.inputOutputBytes},
        {"kept", run.exceedsMemoryLimit() ? "input" : "schedule"}};
  }
};

} // namespace

// The pass is registered here rather than with the distributed passes, so
// that only binaries linking this library carry it and its XLA dependencies.
static PassRegistration<ScheduleExportedProgramPass> registration;

} // namespace mlir::enzyme::distributed
