#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TestEventLists.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_TESTCHUNKRUNSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kEventsAttrName = "distributed.test_chunk_runs";

std::string formatNumber(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%g", value);
  return text;
}

struct TestChunkRunsPass
    : public impl::TestChunkRunsPassBase<TestChunkRunsPass> {
  using TestChunkRunsPassBase::TestChunkRunsPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto text = module->getAttrOfType<StringAttr>(kEventsAttrName);
    if (!text) {
      module.emitError() << "expects a '" << kEventsAttrName
                         << "' string attribute";
      return signalPassFailure();
    }
    if (maxChunks < 2) {
      module.emitError() << "max-chunks must be at least 2, got "
                         << unsigned(maxChunks);
      return signalPassFailure();
    }
    if (runReach == 0) {
      module.emitError("run-reach must be at least 1");
      return signalPassFailure();
    }
    if (judge && !model) {
      module.emitError("judge needs model");
      return signalPassFailure();
    }
    if (holdEdges == 0) {
      module.emitError("hold-edges must be at least 1");
      return signalPassFailure();
    }
    std::optional<lns::SplitJoinCharge> charge =
        lns::parseSplitJoinCharge(splitJoin);
    if (!charge) {
      module.emitError() << "unknown split-join '" << splitJoin
                         << "' (known: free, pass)";
      return signalPassFailure();
    }
    if (!(stallCoverage >= 0 && stallCoverage < 1)) {
      module.emitError() << "stall-coverage must be in [0, 1), got "
                         << formatNumber(stallCoverage);
      return signalPassFailure();
    }
    EventListParser parser(module, /*issuePoints=*/true);
    if (failed(parser.parse(text.getValue())))
      return signalPassFailure();
    const lns::EventList &events = parser.events;
    const lns::Machine &machine = parser.machine;
    eventNames = parser.names;
    axisNames = parser.axisNames;

    if (std::optional<StringRef> name = module.getSymName())
      module.emitRemark() << "chunk runs @" << *name;
    FailureOr<lns::CostRecord> record = lns::rollout(
        events, machine, [&] { return module.emitError(); },
        momentsPerActivity);
    if (failed(record))
      return signalPassFailure();
    module.emitRemark() << "time " << formatNumber(record->time);

    lns::ChunkRunOptions options;
    options.maxChunks = maxChunks;
    options.runReach = runReach;
    options.holdEdges = holdEdges;
    options.windowEvents = windowEvents;
    options.splitJoin = *charge;
    lns::FrozenTimes times = lns::frozenTimes(*record, events.events.size());
    SmallVector<lns::Stall> stalls = lns::findStalls(
        events, times, machine, /*carriedOnly=*/true, options.holdEdges);
    for (const lns::Stall &stall : stalls) {
      InFlightDiagnostic remark = module.emitRemark();
      remark << "stall " << nameOf(stall.op) << " on " << nameOf(stall.input)
             << ": E " << formatNumber(stall.seconds) << " dependencies "
             << formatNumber(stall.waitOnDependencies);
      if (stall.holder)
        remark << " "
               << lns::describeWaitOnResources(stall, [&](unsigned event) {
                    return nameOf(event).str();
                  });
      if (stall.coStall)
        remark << " co-stall " << nameOf(*stall.coStall);
    }

    lns::FixedChunkPrices prices(events);
    for (auto [index, chunk] : llvm::enumerate(parser.largestChunk))
      if (chunk)
        prices.setLargestChunk(index, *chunk);
    for (auto [index, digits] : llvm::enumerate(parser.refused))
      for (const lns::CarriedDigit &digit : digits)
        prices.setRefusedAtCount(index, digit);
    for (auto [index, bytes] : llvm::enumerate(parser.outputBytes))
      prices.setOutputBytes(index, bytes);
    if (credits && !model)
      printCredits(module,
                   lns::stallCredits(events, times, stalls, prices, machine,
                                     options, parser.sections));
    if (credits && model) {
      lns::ChunkRolloutOptions creditOptions;
      creditOptions.runs = options;
      creditOptions.sections = parser.sections;
      lns::CreditedRollout credited =
          lns::creditedRollout(events, *record, machine, prices, creditOptions);
      printCredits(module, credited.credits);
      if (credited.plainModel)
        module.emitRemark()
            << "credit models without " << formatNumber(*credited.plainModel)
            << " with " << formatNumber(*credited.creditedModel);
      else
        module.emitRemark() << "credit models none";
      module.emitRemark() << "credited time " << formatNumber(credited.time);
    }
    lns::HeldMemory memory;
    if (machine.capacity) {
      memory.held = parser.held;
      memory.capacity = *machine.capacity;
    }
    lns::RunPlan plan;
    std::optional<lns::ChunkedRollout> estimated;
    std::optional<lns::ScreenedStalls> screened;
    lns::ChunkRolloutOptions rolloutOptions;
    rolloutOptions.runs = options;
    rolloutOptions.model = modelOptions();
    rolloutOptions.sections = parser.sections;
    rolloutOptions.memory = memory;
    rolloutOptions.momentsPerActivity = momentsPerActivity;
    rolloutOptions.largestStall = judge;
    if (screen)
      rolloutOptions.stallCoverage = stallCoverage;
    if (model) {
      FailureOr<lns::ChunkedRollout> result =
          lns::chunkedRollout(events, machine, prices, rolloutOptions,
                              [&] { return module.emitError(); });
      if (failed(result))
        return signalPassFailure();
      estimated = std::move(*result);
      plan = estimated->plan;
      if (screen)
        screened = estimated->screen;
    } else {
      if (screen)
        screened = lns::screenStalls(
            stalls, record->time, stallCoverage, [&](const lns::Stall &stall) {
              return lns::leastRunCost(events, stall, prices, machine, options,
                                       parser.sections);
            });
      plan = lns::planRuns(events, times, screened ? screened->served : stalls,
                           prices, machine, options, parser.sections, memory);
    }
    if (screened)
      for (auto [stall, outcome] : llvm::zip_equal(stalls, screened->outcomes))
        module.emitRemark() << "screen " << nameOf(stall.op) << ": "
                            << lns::describeOutcome(outcome);

    for (const lns::StallPlan &served : plan.stalls) {
      StringRef op = nameOf(served.stall.op);
      for (const lns::RunCandidate &candidate : served.candidates)
        printCandidate(module, op, candidate);
      InFlightDiagnostic remark = module.emitRemark();
      remark << "at " << op << ": ";
      switch (served.outcome) {
      case lns::StallPlan::Outcome::NoRun:
        remark << "no run";
        break;
      case lns::StallPlan::Outcome::Kept:
        remark << "run " << *served.run << " kept";
        break;
      case lns::StallPlan::Outcome::Merged:
        remark << "merged into run " << *served.run;
        break;
      }
    }
    for (auto [index, run] : llvm::enumerate(plan.runs))
      printRun(module.emitRemark() << "run " << index << " ", run);
    module.emitRemark() << "queries " << prices.queries();
    if (estimated && failed(printModel(module, events, machine, prices,
                                       *estimated, record->time)))
      return signalPassFailure();
    if (judge) {
      FailureOr<lns::JudgedRuns> judged =
          lns::judge(events, *record, estimated->record.runs, machine, prices,
                     rolloutOptions, [&] { return module.emitError(); });
      if (failed(judged))
        return signalPassFailure();
      printJudged(module, estimated->record.runs, *judged);
    }

    if (!expand)
      return;
    lns::ExpandedList expanded =
        lns::expand(events, plan.runs, prices, machine);
    FailureOr<lns::CostRecord> chunked = lns::rollout(
        expanded.events, machine, [&] { return module.emitError(); },
        momentsPerActivity);
    if (failed(chunked))
      return signalPassFailure();
    module.emitRemark() << "expanded time " << formatNumber(chunked->time);
    InFlightDiagnostic remark = module.emitRemark();
    remark << "expanded [";
    llvm::interleave(
        expanded.origins, remark,
        [&](const lns::ExpandedList::Origin &origin) {
          using Kind = lns::ExpandedList::Origin::Kind;
          switch (origin.kind) {
          case Kind::Original:
            remark << nameOf(origin.event);
            break;
          case Kind::Chunk:
            remark << nameOf(origin.event) << "#" << origin.chunk;
            break;
          case Kind::Split:
            remark << "split(" << nameOf(origin.event) << ")#" << origin.chunk;
            break;
          case Kind::Join:
            remark << "join(" << nameOf(origin.event) << ")";
            break;
          }
        },
        " ");
    remark << "]";
    remark.report();
    lns::FrozenTimes expandedTimes =
        lns::collapseTimes(expanded, *chunked, events.events.size());
    for (auto [event, holder] : llvm::enumerate(expandedTimes.heldBehind))
      if (holder)
        module.emitRemark()
            << "expanded behind " << nameOf(event) << " " << nameOf(*holder);
  }

private:
  StringRef nameOf(unsigned event) const { return eventNames[event]; }

  void printCredits(ModuleOp module, const lns::StallCredits &credits) const {
    auto printItems = [&](InFlightDiagnostic &remark,
                          ArrayRef<unsigned> items) {
      remark << "[";
      llvm::interleave(
          items, remark, [&](unsigned item) { remark << nameOf(item); }, " ");
      remark << "]";
    };
    for (const lns::StallCredit &credit : credits.credits) {
      InFlightDiagnostic remark = module.emitRemark();
      remark << "credit " << nameOf(credit.stall.op) << " on "
             << nameOf(credit.chainEnd) << ": " << describe(credit.digit)
             << " k " << credit.k << " prefix ";
      printItems(remark, credit.prefix);
      remark << " " << formatNumber(credit.prefixWork) << " suffix ";
      printItems(remark, credit.suffix);
      remark << " " << formatNumber(credit.suffixWork) << " exposure "
             << formatNumber(credit.exposure) << " latency "
             << formatNumber(credit.latency) << " credit "
             << formatNumber(credit.credit);
    }
    const lns::CreditCounters &counters = credits.counters;
    module.emitRemark() << "credit counters unlinked " << counters.unlinkedStops
                        << " work " << formatNumber(counters.unlinkedWork)
                        << " shared " << counters.sharedPairs << " credit "
                        << formatNumber(counters.sharedCredit);
  }

  // Appends `run` to `remark` as `<digit>: [<event>:<count>[(<digit>)] ...]`,
  // an item's digit printed only where it isn't the run's.
  void printRun(InFlightDiagnostic &&remark, const lns::ChunkRun &run) const {
    remark << describe(run.digit) << ": [";
    llvm::interleave(
        run.items, remark,
        [&](const lns::ChunkRun::Item &item) {
          remark << nameOf(item.event) << ":" << run.count(item);
          if (!(item.digit == run.digit))
            remark << "(" << describe(item.digit) << ")";
        },
        " ");
    remark << "]";
  }

  // Reports what judging `proposed`, the estimate's runs, found.
  void printJudged(ModuleOp module, ArrayRef<lns::ChunkRun> proposed,
                   const lns::JudgedRuns &judged) const {
    for (auto [index, pruned] : llvm::enumerate(judged.pruned))
      if (pruned)
        printRun(module.emitRemark() << "judge pruned ", proposed[index]);
    for (auto [round, simulated] : llvm::enumerate(judged.rounds)) {
      module.emitRemark() << "round " << round + 1 << " time "
                          << formatNumber(simulated.time);
      for (auto [index, run] : llvm::enumerate(simulated.runs))
        printRun(module.emitRemark()
                     << "round " << round + 1 << " run " << index << " ",
                 run);
    }
    module.emitRemark() << "judged " << formatNumber(judged.time) << " runs "
                        << judged.runs.size();
    if (judged.largestStall)
      module.emitRemark() << "judged largest stall "
                          << formatNumber(*judged.largestStall);
  }

  lns::ChunkModelOptions modelOptions() const {
    lns::ChunkModelOptions options;
    options.memoryPasses = memoryPasses;
    options.memoryRho = memoryRho;
    return options;
  }

  // Reports the estimate of `chunked` beside the plain model's, and both
  // against the rollout of the runs not dropped, expanded. `plainTime` is
  // T_sim.
  LogicalResult printModel(ModuleOp module, const lns::EventList &events,
                           const lns::Machine &machine,
                           lns::ChunkPrices &prices,
                           const lns::ChunkedRollout &chunked,
                           double plainTime) {
    if (!chunked.with)
      return success();
    SmallVector<lns::ChunkRun, 0> runs;
    for (auto [index, run] : llvm::enumerate(chunked.plan.runs))
      if (!chunked.dropped[index])
        runs.push_back(run);
    lns::ChunkModelOptions plainOptions;
    plainOptions.memoryPasses = 1;
    lns::ChunkModel plainWithout =
        lns::chunkedModel(events, {}, prices, machine, plainOptions);
    lns::ChunkModel plainWith =
        lns::chunkedModel(events, runs, prices, machine, plainOptions);

    double rho = lns::memoryRho(machine);
    bool passes = memoryPasses > 1 && rho >= memoryRho;
    module.emitRemark() << "model rho " << formatNumber(rho)
                        << " memory passes " << (passes ? "on" : "off");
    double without = chunked.withoutTime();
    double with = chunked.withTime();
    auto printTimes = [](InFlightDiagnostic &remark, ArrayRef<double> times) {
      remark << "[";
      llvm::interleave(
          times, remark, [&](double time) { remark << formatNumber(time); },
          " ");
      remark << "]";
    };
    {
      InFlightDiagnostic remark = module.emitRemark();
      remark << "model without " << formatNumber(without) << " with "
             << formatNumber(with) << " passes ";
      printTimes(remark, chunked.with->passTimes);
    }
    {
      // M(no runs) may hold passes beyond those read when a re-take after
      // dropped runs settled earlier.
      InFlightDiagnostic remark = module.emitRemark();
      remark << "model passes read " << chunked.memoryPasses << " without ";
      printTimes(remark, chunked.without->passTimes);
      remark << " with ";
      printTimes(remark, chunked.with->passTimes);
    }
    module.emitRemark() << "plain model without "
                        << formatNumber(plainWithout.record.time) << " with "
                        << formatNumber(plainWith.record.time);
    for (auto [index, dropped] : llvm::enumerate(chunked.dropped))
      if (dropped)
        module.emitRemark() << "dropped run " << index;
    if (chunked.record.runs.empty())
      module.emitRemark() << "estimate keeps no runs";
    else
      module.emitRemark() << "estimate " << formatNumber(chunked.record.time);
    double estimate = plainTime - (without - with);
    double plainEstimate =
        plainTime - (plainWithout.record.time - plainWith.record.time);
    module.emitRemark() << "plain estimate " << formatNumber(plainEstimate);

    if (runs.empty())
      return success();
    lns::ExpandedList expanded = lns::expand(events, runs, prices, machine);
    FailureOr<lns::CostRecord> simulated = lns::rollout(
        expanded.events, machine, [&] { return module.emitError(); },
        momentsPerActivity);
    if (failed(simulated))
      return failure();
    auto percent = [&](double value) {
      std::string text;
      llvm::raw_string_ostream(text) << llvm::format(
          "%.2f", 100 * (value - simulated->time) / simulated->time);
      return text;
    };
    std::string gap;
    llvm::raw_string_ostream(gap)
        << llvm::format("%.0f", with - simulated->time);
    module.emitRemark() << "expanded " << formatNumber(simulated->time)
                        << " error " << percent(estimate) << "% plain error "
                        << percent(plainEstimate) << "% model gap " << gap;
    return success();
  }

  // As the timeline names it: `<name>x<extent>`, or
  // `<read>><written>x<extent>` when its names differ.
  std::string describe(const lns::CarriedDigit &digit) const {
    auto describeName = [&](const lns::DigitName &name) {
      return axisNames[name.cls.index] + "@" + std::to_string(name.stride);
    };
    std::string names = describeName(digit.read);
    if (digit.written != digit.read)
      names += ">" + describeName(digit.written);
    return names + "x" + std::to_string(digit.extent);
  }

  void printCandidate(ModuleOp module, StringRef op,
                      const lns::RunCandidate &candidate) const {
    module.emitRemark()
        << "candidate at " << op << ": "
        << lns::describeCandidate(
               candidate, [&](unsigned event) { return nameOf(event).str(); },
               [&](const lns::CarriedDigit &digit) { return describe(digit); });
  }

  SmallVector<std::string> eventNames, axisNames;
};

} // namespace

} // namespace mlir::enzyme::distributed
