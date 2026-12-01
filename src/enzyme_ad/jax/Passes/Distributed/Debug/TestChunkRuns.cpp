#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>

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

/// Reads the event-list grammar of the pass description into an event list,
/// a machine and fixed chunk prices, keeping the events' and logical axes'
/// names for the remarks. Every error is emitted on the module.
class EventListParser {
public:
  explicit EventListParser(ModuleOp module) : module(module) {}

  LogicalResult parse(StringRef text) {
    SmallVector<StringRef> statements;
    text.split(statements, ';', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    for (StringRef statement : statements) {
      SmallVector<StringRef> tokens;
      llvm::SplitString(statement, tokens);
      if (tokens.empty())
        continue;
      if (failed(parseStatement(tokens)))
        return failure();
    }
    if (!launch)
      return fail("expects a 'launch <ns>' statement");
    buildMachine();
    return success();
  }

  lns::EventList events;
  lns::Machine machine;
  SmallVector<std::string> names;
  SmallVector<std::string> axisNames;
  // Per event: its c_K if given, the digits refused at their largest count,
  // output bytes, held bytes and section.
  SmallVector<std::optional<double>> largestChunk;
  SmallVector<SmallVector<lns::CarriedDigit>> refused;
  SmallVector<double> outputBytes, held;
  SmallVector<unsigned> sections;

private:
  LogicalResult fail(const Twine &message) {
    module.emitError(message);
    return failure();
  }

  LogicalResult parseStatement(ArrayRef<StringRef> tokens) {
    StringRef keyword = tokens.front();
    if (keyword == "launch")
      return parseLaunch(tokens);
    if (keyword == "memory")
      return parseMemory(tokens);
    if (keyword == "link")
      return parseLink(tokens);
    if (keyword == "op" || keyword == "event")
      return parseEvent(tokens);
    return fail("unknown keyword '" + keyword + "'");
  }

  LogicalResult parseNumber(StringRef token, double &value) {
    if (token.getAsDouble(value) || !std::isfinite(value) || value < 0)
      return fail("'" + token + "' is not a non-negative number");
    return success();
  }

  /// `launch <ns>`: the machine's launch latency, the stall threshold.
  LogicalResult parseLaunch(ArrayRef<StringRef> tokens) {
    if (tokens.size() != 2)
      return fail("expected 'launch <ns>'");
    double value;
    if (failed(parseNumber(tokens[1], value)))
      return failure();
    launch = value;
    return success();
  }

  /// `memory <bandwidth> [factor <f>] [capacity <bytes>]`.
  LogicalResult parseMemory(ArrayRef<StringRef> tokens) {
    if (tokens.size() < 2 || tokens.size() % 2 != 0)
      return fail("expected 'memory <bandwidth> [factor <f>] [capacity "
                  "<bytes>]'");
    if (failed(parseNumber(tokens[1], memoryBandwidth)))
      return failure();
    if (memoryBandwidth <= 0)
      return fail("memory needs a bandwidth above 0");
    for (size_t index = 2; index < tokens.size(); index += 2) {
      double value;
      if (failed(parseNumber(tokens[index + 1], value)))
        return failure();
      if (tokens[index] == "factor")
        memoryFactor = value;
      else if (tokens[index] == "capacity")
        capacity = value;
      else
        return fail("unknown keyword '" + tokens[index] + "' in 'memory'");
    }
    return success();
  }

  /// `link <name> <bandwidth> [in-flight <n>]`: one physical axis's link.
  LogicalResult parseLink(ArrayRef<StringRef> tokens) {
    std::optional<unsigned> inFlight;
    if (tokens.size() == 5 && tokens[3] == "in-flight") {
      unsigned count;
      if (tokens[4].getAsInteger(10, count) || count == 0)
        return fail("link '" + tokens[1] +
                    "' needs a positive integer after 'in-flight', got '" +
                    tokens[4] + "'");
      inFlight = count;
    } else if (tokens.size() != 3) {
      return fail("expected 'link <name> <bandwidth> [in-flight <n>]'");
    }
    double bandwidth;
    if (failed(parseNumber(tokens[2], bandwidth)))
      return failure();
    if (bandwidth <= 0)
      return fail("link '" + tokens[1] + "' needs a bandwidth above 0");
    if (!links.try_emplace(tokens[1], bandwidths.size()).second)
      return fail("link '" + tokens[1] + "' is defined twice");
    bandwidths.push_back(bandwidth);
    inFlights.push_back(inFlight);
    return success();
  }

  /// `op <name> seconds <s> [clause]...` or
  /// `event <name> uses <link>:<bytes>,... latency <l> [clause]...`, each
  /// keyword at most once.
  LogicalResult parseEvent(ArrayRef<StringRef> tokens) {
    if (tokens.size() < 2)
      return fail("expected a name after '" + tokens[0] + "'");
    StringRef name = tokens[1];
    bool isKernel = tokens[0] == "op";
    lns::KernelEvent kernel{0, 0, {}};
    lns::CommEvent comm{};
    comm.volume.assign(bandwidths.size(), 0);
    lns::Event event{0, std::nullopt, kernel};
    std::optional<double> chunk;
    SmallVector<lns::CarriedDigit> refusedDigits;
    double output = 0, heldBytes = 0;
    unsigned section = 0;
    llvm::StringSet<> seen;
    ArrayRef<StringRef> clauses = tokens.drop_front(2);
    for (; !clauses.empty(); clauses = clauses.drop_front(2)) {
      StringRef keyword = clauses[0];
      bool known = keyword == "after" || keyword == "out" ||
                   keyword == "held" || keyword == "carries" ||
                   (isKernel && (keyword == "seconds" || keyword == "bytes" ||
                                 keyword == "chunk" || keyword == "section" ||
                                 keyword == "refused")) ||
                   (!isKernel && (keyword == "uses" || keyword == "latency"));
      if (!known)
        return fail("unknown keyword '" + keyword + "' in '" + name + "'");
      if (!seen.insert(keyword).second)
        return fail("'" + keyword + "' appears twice in '" + name + "'");
      if (clauses.size() < 2)
        return fail("expected a value after '" + keyword + "' in '" + name +
                    "'");
      StringRef value = clauses[1];
      double number = 0;
      bool numeric = keyword != "after" && keyword != "carries" &&
                     keyword != "uses" && keyword != "section" &&
                     keyword != "refused";
      if (numeric && failed(parseNumber(value, number)))
        return failure();
      if (keyword == "seconds") {
        kernel.seconds = number;
      } else if (keyword == "bytes") {
        kernel.touchedBytes = number;
      } else if (keyword == "chunk") {
        chunk = number;
      } else if (keyword == "out") {
        output = number;
      } else if (keyword == "held") {
        heldBytes = number;
      } else if (keyword == "latency") {
        comm.latency = std::llround(number);
      } else if (keyword == "section") {
        if (value.getAsInteger(10, section))
          return fail("'" + value + "' is not a section number");
      } else if (keyword == "uses") {
        if (failed(parseUses(name, value, comm.volume)))
          return failure();
      } else if (keyword == "carries") {
        if (failed(parseCarries(name, value, event.carries)))
          return failure();
      } else if (keyword == "refused") {
        if (failed(parseCarries(name, value, refusedDigits)))
          return failure();
      } else if (failed(parseAfter(name, isKernel, value, kernel, comm))) {
        return failure();
      }
    }
    if (isKernel && !seen.contains("seconds"))
      return fail("expected 'seconds <s>' in operator '" + name + "'");
    if (!isKernel &&
        llvm::all_of(comm.volume, [](double volume) { return volume == 0; }))
      return fail("event '" + name + "' uses no link");
    if (!eventIndex.try_emplace(name, events.events.size()).second)
      return fail("'" + name + "' is defined twice");
    if (isKernel)
      event.body = kernel;
    else
      event.body = comm;
    events.events.push_back(std::move(event));
    names.push_back(name.str());
    largestChunk.push_back(chunk);
    refused.push_back(std::move(refusedDigits));
    outputBytes.push_back(output);
    held.push_back(heldBytes);
    sections.push_back(section);
    return success();
  }

  LogicalResult parseUses(StringRef name, StringRef list,
                          std::vector<double> &volume) {
    SmallVector<StringRef> items;
    list.split(items, ',');
    for (StringRef item : items) {
      auto [linkName, bytesText] = item.split(':');
      auto link = links.find(linkName);
      if (link == links.end())
        return fail("unknown link '" + linkName + "' in '" + name + "'");
      double bytes;
      if (failed(parseNumber(bytesText, bytes)))
        return failure();
      volume[link->second] = bytes;
    }
    return success();
  }

  /// Digits `<name>x<extent>` or `<read>><written>x<extent>`, a name being
  /// `<axis>@<stride>`, comma-separated; axes are named freely and numbered
  /// by first appearance.
  LogicalResult parseCarries(StringRef name, StringRef list,
                             SmallVectorImpl<lns::CarriedDigit> &carries) {
    SmallVector<StringRef> items;
    list.split(items, ',');
    for (StringRef item : items) {
      auto [names, extentText] = item.rsplit('x');
      auto [readText, writtenText] = names.split('>');
      std::optional<lns::DigitName> read = parseName(readText);
      std::optional<lns::DigitName> written =
          names.contains('>') ? parseName(writtenText) : read;
      uint64_t extent;
      if (!read || !written || extentText.getAsInteger(10, extent) ||
          extent < 2)
        return fail("'" + item + "' in '" + name +
                    "' is not a digit <axis>@<stride>[><axis>@<stride>]x"
                    "<extent> of extent at least 2");
      carries.push_back({*read, *written, extent});
    }
    return success();
  }

  /// `<axis>@<stride>`, a logical axis's digit, or none when it isn't one.
  std::optional<lns::DigitName> parseName(StringRef text) {
    auto [axis, strideText] = text.split('@');
    uint64_t stride;
    if (axis.empty() || strideText.getAsInteger(10, stride) || stride == 0)
      return std::nullopt;
    auto [entry, inserted] = axes.try_emplace(axis, axisNames.size());
    if (inserted)
      axisNames.push_back(axis.str());
    return lns::DigitName{{lns::ChunkClass::Kind::LogicalAxis, entry->second},
                          stride};
  }

  /// Names already defined are earlier events, so a name not in `eventIndex`
  /// is unknown or later.
  LogicalResult parseAfter(StringRef name, bool isKernel, StringRef list,
                           lns::KernelEvent &kernel, lns::CommEvent &comm) {
    SmallVector<StringRef> items;
    list.split(items, ',');
    if (!isKernel && items.size() > 1)
      return fail("event '" + name + "' has more than one supplier");
    for (StringRef item : items) {
      auto earlier = eventIndex.find(item);
      if (earlier == eventIndex.end())
        return fail("'" + name + "' is after '" + item +
                    "', which is not an earlier event");
      if (isKernel)
        kernel.inputs.push_back(earlier->second);
      else
        comm.supplier = earlier->second;
    }
    return success();
  }

  /// One link channel per physical axis, then memory; the rest of the
  /// machine is unused by the rollout and the planner.
  void buildMachine() {
    for (auto [axis, bandwidth] : llvm::enumerate(bandwidths)) {
      machine.channels.push_back({lns::Channel::Kind::Link, bandwidth});
      machine.axisLink.push_back(axis);
      machine.roundLatency.push_back(0);
    }
    machine.inFlight.assign(inFlights.begin(), inFlights.end());
    machine.memory = machine.channels.size();
    machine.channels.push_back({lns::Channel::Kind::Memory, memoryBandwidth});
    machine.launchLatency = *launch;
    machine.flops = 1;
    machine.eventMemoryFactor = memoryFactor;
    machine.vectorWidth = 1024;
    if (capacity)
      machine.capacity = uint64_t(*capacity);
  }

  ModuleOp module;
  std::optional<double> launch;
  double memoryBandwidth = 1e15;
  double memoryFactor = 0;
  std::optional<double> capacity;
  SmallVector<double> bandwidths;
  SmallVector<std::optional<unsigned>> inFlights;
  llvm::StringMap<unsigned> links, axes, eventIndex;
};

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
    if (!(stallCoverage >= 0 && stallCoverage < 1)) {
      module.emitError() << "stall-coverage must be in [0, 1), got "
                         << formatNumber(stallCoverage);
      return signalPassFailure();
    }
    EventListParser parser(module);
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

    lns::FrozenTimes times = lns::frozenTimes(*record, events.events.size());
    SmallVector<lns::Stall> stalls = lns::findStalls(events, times, machine);
    for (const lns::Stall &stall : stalls) {
      InFlightDiagnostic remark = module.emitRemark();
      remark << "stall " << nameOf(stall.op) << " on " << nameOf(stall.input)
             << ": E " << formatNumber(stall.seconds) << " alone "
             << formatNumber(stall.alone);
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
    lns::ChunkRunOptions options;
    options.maxChunks = maxChunks;
    options.runReach = runReach;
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
  }

private:
  StringRef nameOf(unsigned event) const { return eventNames[event]; }

  // Appends `run` to `remark` as `<digit>: [<event>:<count>[(<digit>)] ...]`,
  // an item's digit printed only where it isn't the run's.
  void printRun(InFlightDiagnostic &&remark, const lns::ChunkRun &run) const {
    remark << describe(run.digit) << ": [";
    llvm::interleave(
        run.items, remark,
        [&](const lns::ChunkRun::Item &item) {
          remark << nameOf(item.event) << ":" << item.count();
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
