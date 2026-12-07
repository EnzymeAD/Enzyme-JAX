#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <variant>

#define DEBUG_TYPE "chunk-model"

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// The least mean memory share a pass reads, so that an event starved on
// every span still finishes in the next pass.
constexpr double kLeastShare = 1e-3;

// The memory floor of each run's kernel chunks: a chunk's own memory bytes,
// B / k of its kernel's, capped at what memory carries in the chunk's price,
// as the rollout caps the chunk's traffic (kernelActivity). Also marks the
// run's chunk transfers as the traffic the floor is read against.
ModelPace floorPace(const ExpandedList &expanded, const Machine &machine,
                    SmallVectorImpl<double> &bytes,
                    SmallVectorImpl<bool> &draws) {
  using Kind = ExpandedList::Origin::Kind;
  double memoryBandwidth = machine.channels[machine.memory].capacity;
  unsigned count = expanded.events.events.size();
  bytes.assign(count, 0);
  draws.assign(count, false);
  for (auto [index, origin] : llvm::enumerate(expanded.origins)) {
    if (origin.kind != Kind::Chunk)
      continue;
    const Event &chunk = expanded.events.events[index];
    if (std::holds_alternative<CommEvent>(chunk.body)) {
      draws[index] = true;
      continue;
    }
    const KernelEvent &kernel = std::get<KernelEvent>(chunk.body);
    bytes[index] =
        std::min(kernel.touchedBytes, kernel.seconds * memoryBandwidth);
  }
  return ModelPace{{}, bytes, draws};
}

// Per activity of `timeline`, its mean share of its rate alone over the
// spans of a pass in which it runs or moves, 1 for one that never does: on
// each span the running kernel and the moving transfers share the channels as
// the rollout shares them (shareRates).
SmallVector<double> memoryShares(const Timeline &timeline,
                                 ArrayRef<ModelSpan> spans) {
  unsigned count = timeline.activities.size();
  SmallVector<double> share(count, 0), busy(count, 0);
  SmallVector<unsigned> rank(count, 0);
  SmallVector<unsigned> running;
  for (const ModelSpan &span : spans) {
    double length = span.end - span.begin;
    if (length <= 0)
      continue;
    running.clear();
    if (span.kernel)
      running.push_back(*span.kernel);
    running.append(span.moving.begin(), span.moving.end());
    // An activity nothing limits finishes the moment it moves.
    llvm::erase_if(running, [&](unsigned index) {
      return rateAlone(timeline.activities[index], timeline.capacity) ==
             kInfinity;
    });
    // The model moves one event at a time on a link, so each moving event
    // heads its links and admission order changes nothing.
    for (auto [position, index] : llvm::enumerate(running))
      rank[index] = position;
    Sharing sharing = shareRates(timeline, running, rank);
    for (auto [index, rate] : llvm::zip_equal(running, sharing.rate)) {
      share[index] += length * rate /
                      rateAlone(timeline.activities[index], timeline.capacity);
      busy[index] += length;
    }
  }
  for (unsigned index = 0; index < count; ++index)
    share[index] = busy[index] > 0 ? share[index] / busy[index] : 1.0;
  return share;
}

// Where each event of the list expanded from `events` starts, by the event it
// came from: an item's at its first chunk.
SmallVector<double> startsByOrigin(const ChunkModel &model,
                                   unsigned eventCount) {
  if (!model.expanded)
    return model.record.start;
  using Kind = ExpandedList::Origin::Kind;
  SmallVector<double> start(eventCount, kInfinity);
  for (auto [index, origin] : llvm::enumerate(model.expanded->origins))
    if (origin.kind == Kind::Original || origin.kind == Kind::Chunk)
      start[origin.event] =
          std::min(start[origin.event], model.record.start[index]);
  return start;
}

// The device time `run` adds at the chord price, before any memory floor:
// (k - 1) beta per kernel item, and a memory pass of each charged split and
// join.
double runOverhead(const ChunkRun &run, const EventList &events,
                   ChunkPrices &prices, const Machine &machine) {
  double memoryBandwidth = machine.channels[machine.memory].capacity;
  double overhead = 0;
  for (const ChunkRun::Item &item : run.items) {
    if (!std::holds_alternative<KernelEvent>(events.events[item.event].body))
      continue;
    double whole = prices.whole(item.event);
    std::optional<double> largest =
        prices.largestChunk(item.event, item.digit, run.largest);
    assert(largest && "a planned item has a chunk price");
    unsigned count = run.count(item);
    overhead += count * chordPrice(whole, *largest, run.largest, count) - whole;
  }
  for (const ChunkRun::Split &split : run.splits)
    if (split.charged)
      overhead += 2 * split.bytes / memoryBandwidth;
  for (const ChunkRun::Join &join : run.joins)
    if (join.charged)
      overhead += 2 * join.bytes / memoryBandwidth;
  return overhead;
}

// Per run of `plan`, whether some stall it serves is realized in `with`
// against `without` (see chunkedRollout).
SmallVector<bool> realizedRuns(const EventList &events, const RunPlan &plan,
                               ChunkPrices &prices, const Machine &machine,
                               const ChunkModel &without,
                               const ChunkModel &with) {
  unsigned count = events.events.size();
  SmallVector<double> before = startsByOrigin(without, count);
  SmallVector<double> after = startsByOrigin(with, count);
  auto earlier = [&](unsigned event) { return before[event] - after[event]; };
  SmallVector<double> overhead;
  for (const ChunkRun &run : plan.runs)
    overhead.push_back(runOverhead(run, events, prices, machine));
  SmallVector<bool> realized(plan.runs.size(), false);
  for (const StallPlan &served : plan.stalls) {
    if (!served.run)
      continue;
    const ChunkRun &run = plan.runs[*served.run];
    // M(runs) already nets the run's overhead out of `credit`. Requiring the
    // overhead again is a deliberate margin against the model's error: a run
    // kept on a gain smaller than its own cost may well lose in simulation.
    double credit = earlier(served.stall.op) - earlier(run.items.front().event);
    if (credit - overhead[*served.run] >
        leastPositiveGain(without.passTimes.back()))
      realized[*served.run] = true;
  }
  return realized;
}

// Adds the process time from its construction to its destruction to
// `total`, less the chunk queries `cpu` counted meanwhile, which are their
// own part.
class QueryFreeTimer {
public:
  QueryFreeTimer(double &total, const ChunkCounters::Cpu &cpu)
      : total(total), cpu(cpu), start(processSeconds()),
        queriesBefore(cpu.queries) {}
  ~QueryFreeTimer() {
    total += processSeconds() - start - (cpu.queries - queriesBefore);
  }

private:
  double &total;
  const ChunkCounters::Cpu &cpu;
  double start;
  double queriesBefore;
};

// screenStalls of `stalls`, with each stall's least cost read from `prices`.
ScreenedStalls screenSignificant(const EventList &events,
                                 ArrayRef<Stall> stalls, double plainTime,
                                 std::optional<double> coverage,
                                 ChunkPrices &prices, const Machine &machine,
                                 const ChunkRolloutOptions &options) {
  return screenStalls(stalls, plainTime, coverage, [&](const Stall &stall) {
    return leastRunCost(events, stall, prices, machine, options.runs,
                        options.sections);
  });
}

bool sameRuns(ArrayRef<ChunkRun> one, ArrayRef<ChunkRun> other) {
  return llvm::equal(one, other,
                     [](const ChunkRun &run, const ChunkRun &another) {
                       return run.sameItems(another);
                     });
}

} // namespace

void ChunkStudy::addPair(unsigned counts, bool cached, bool refused,
                         std::optional<double> width) {
  ++pairs;
  ++legalCounts[counts];
  cachedModules += cached;
  refusedAtCount += refused;
  if (!width)
    return;
  widths.push_back(*width);
  negativeWidths += *width < 0;
}

double memoryRho(const Machine &machine) {
  double rho = 0;
  double memoryBandwidth = machine.channels[machine.memory].capacity;
  for (unsigned link : machine.axisLink)
    rho = std::max(rho, machine.eventMemoryFactor *
                            machine.channels[link].capacity / memoryBandwidth);
  return rho;
}

MemoryPasses::MemoryPasses(const EventList &events, ArrayRef<ChunkRun> runs,
                           ChunkPrices &prices, const Machine &machine,
                           const ChunkModelOptions &options)
    : original(&events), machine(machine), options(options) {
  assert(!events.infeasible && "a chunked model times a feasible list");
  ModelPace floor;
  if (!runs.empty()) {
    current.expanded = expand(events, runs, prices, machine);
    floor = floorPace(*current.expanded, machine, floorBytes, draws);
  }
  running = options.memoryPasses > 1 && memoryRho(machine) >= options.memoryRho;
  current.record =
      criticalPathModel(list(), machine, floor, running ? &spans : nullptr);
  current.passTimes.push_back(current.record.time);
  if (!running)
    return;
  timeline = timelineOf(list(), machine);
  share.assign(list().events.size(), 1.0);
}

const EventList &MemoryPasses::list() const {
  return current.expanded ? current.expanded->events : *original;
}

bool MemoryPasses::canAdvance() const {
  return running && current.passTimes.size() < options.memoryPasses;
}

bool MemoryPasses::settledAt(unsigned pass) const {
  assert(pass < current.passTimes.size() && "the pass was taken");
  // The first stretched pass is not compared with the floor-paced one before
  // it: they are paced differently, so a small move between them doesn't say
  // the shares settled.
  if (pass < 2)
    return false;
  double before = current.passTimes[pass - 1];
  return std::abs(current.passTimes[pass] - before) <
         options.memorySettled * before;
}

void MemoryPasses::advance() {
  assert(canAdvance() && "a pass within the limit");
  SmallVector<double> stretch;
  for (auto [index, read] : llvm::enumerate(memoryShares(timeline, spans))) {
    share[index] = options.memoryDamping * read +
                   (1 - options.memoryDamping) * share[index];
    stretch.push_back(1.0 / std::max(share[index], kLeastShare));
  }
  spans.clear();
  current.record =
      criticalPathModel(list(), machine, ModelPace{stretch, {}, {}}, &spans);
  current.passTimes.push_back(current.record.time);
}

ChunkModel chunkedModel(const EventList &events, ArrayRef<ChunkRun> runs,
                        ChunkPrices &prices, const Machine &machine,
                        const ChunkModelOptions &options) {
  MemoryPasses passes(events, runs, prices, machine, options);
  while (passes.canAdvance()) {
    passes.advance();
    if (passes.settledAt(passes.taken() - 1))
      break;
  }
  return passes.take();
}

unsigned settleTogether(MemoryPasses &first, MemoryPasses &second) {
  unsigned pass = 0;
  while (true) {
    bool firstTaken = pass + 1 < first.taken() || first.canAdvance();
    bool secondTaken = pass + 1 < second.taken() || second.canAdvance();
    if (!firstTaken || !secondTaken)
      return pass + 1;
    ++pass;
    if (pass == first.taken())
      first.advance();
    if (pass == second.taken())
      second.advance();
    if (first.settledAt(pass) && second.settledAt(pass))
      return pass + 1;
  }
}

ChunkedRollout estimateChunks(const EventList &events,
                              const CostRecord &simulated,
                              const Machine &machine, ChunkPrices &prices,
                              const ChunkRolloutOptions &options,
                              ChunkCounters *counters, ChunkStudy *study) {
  assert(!simulated.infeasible && simulated.runs.empty() &&
         "runs are estimated on a plain, feasible rollout");
  ChunkCounters unused;
  ChunkCounters::Cpu &cpu = counters ? counters->cpu : unused.cpu;
  ChunkedRollout result;
  result.record = simulated;

  // The screen and planning ask for chunk prices, whose queries are their own
  // part.
  FrozenTimes times;
  {
    QueryFreeTimer timer(cpu.stalls, cpu);
    times = frozenTimes(simulated, events.events.size());
    result.stalls = findStalls(events, times, machine, /*carriedOnly=*/true,
                               options.runs.holdEdges);
    result.screen =
        screenSignificant(events, result.stalls, simulated.time,
                          options.stallCoverage, prices, machine, options);
  }
  if (counters)
    counters->insignificantStalls +=
        result.screen.count(ScreenedStalls::Outcome::Insignificant);
  {
    QueryFreeTimer timer(cpu.choice, cpu);
    result.plan = planRuns(events, times, result.screen.served, prices, machine,
                           options.runs, options.sections, options.memory);
  }

  CpuTimer timer(cpu.model);
  unsigned proposed = result.plan.runs.size();
  result.dropped.assign(proposed, false);
  result.kept.assign(proposed, false);
  if (proposed == 0)
    return result;
  MemoryPasses without(events, {}, prices, machine, options.model);
  MemoryPasses with(events, result.plan.runs, prices, machine, options.model);
  result.memoryPasses = settleTogether(without, with);
  result.with = with.take();
  SmallVector<bool> realized = realizedRuns(
      events, result.plan, prices, machine, without.model(), *result.with);
  SmallVector<ChunkRun, 0> kept;
  for (auto [index, run] : llvm::enumerate(result.plan.runs)) {
    result.dropped[index] = !realized[index];
    if (realized[index])
      kept.push_back(run);
  }
  // The re-take steps against M(no runs)'s recorded passes, taking more of
  // them where it needs, so that T_est reads both at one pass.
  if (kept.empty()) {
    result.memoryPasses = without.taken();
    result.with = without.model();
  } else if (kept.size() != proposed) {
    MemoryPasses retaken(events, kept, prices, machine, options.model);
    result.memoryPasses = settleTogether(without, retaken);
    result.with = retaken.take();
  }
  result.without = without.take();
  if (study)
    ++study->memoryPasses[result.memoryPasses];

  double plainTime = result.record.time;
  double estimate = plainTime - (result.withoutTime() - result.withTime());
  if (!kept.empty() && estimate < plainTime) {
    result.record.time = estimate;
    result.record.runs.assign(kept.begin(), kept.end());
    for (auto [index, isRealized] : llvm::enumerate(realized))
      result.kept[index] = isRealized;
  }
  return result;
}

FailureOr<ChunkedRollout>
chunkedRollout(const EventList &events, const Machine &machine,
               ChunkPrices &prices, const ChunkRolloutOptions &options,
               function_ref<InFlightDiagnostic()> emitError,
               ChunkCounters *counters, ChunkStudy *study) {
  FailureOr<CostRecord> record =
      rollout(events, machine, emitError, options.momentsPerActivity);
  if (failed(record))
    return failure();
  if (record->infeasible) {
    ChunkedRollout result;
    result.record = std::move(*record);
    return result;
  }
  return estimateChunks(events, *record, machine, prices, options, counters,
                        study);
}

namespace {

// The part of `reader`'s lead in `credited`, the credited model's record,
// that the reader cap removes.
// Without its leads, the reader would start once the kernel before it and
// its inputs had finished (`ready`); with them it starts `ready - start`
// earlier, but ends no earlier than `ready`, so of that lead it saves at most
// its own seconds.
double readerCap(const EventList &events, const ModelRecord &credited,
                 unsigned reader) {
  const auto &kernel = std::get<KernelEvent>(events.events[reader].body);
  double ready = 0;
  for (unsigned before = reader; before-- > 0;)
    if (std::holds_alternative<KernelEvent>(events.events[before].body)) {
      ready = credited.finish[before];
      break;
    }
  for (unsigned input : kernel.inputs)
    ready = std::max(ready, credited.finish[input]);
  return std::max(0.0, ready - credited.start[reader] - kernel.seconds);
}

} // namespace

CreditedRollout creditedRollout(const EventList &events,
                                const CostRecord &simulated,
                                const Machine &machine, ChunkPrices &prices,
                                const ChunkRolloutOptions &options,
                                ChunkCounters *counters, bool detailed) {
  assert(!simulated.infeasible && simulated.runs.empty() &&
         "stalls are credited on a plain, feasible rollout");
  ChunkCounters unused;
  ChunkCounters::Cpu &cpu = counters ? counters->cpu : unused.cpu;
  CreditedRollout result;
  result.time = simulated.time;
  FrozenTimes times;
  SmallVector<ModelPace::Lead> leads;
  std::optional<ModelRecord> credited;
  {
    QueryFreeTimer timer(cpu.credit, cpu);
    times = frozenTimes(simulated, events.events.size());
    result.credits =
        stallCredits(events, times,
                     findStalls(events, times, machine, /*carriedOnly=*/true,
                                options.runs.holdEdges),
                     prices, machine, options.runs, options.sections);
    if (!result.credits.credits.empty()) {
      // Each credit lets its chain's reader start ahead of the chain by the
      // credit. The chain keeps its whole time on its links, so collectives
      // queued behind it are not moved. A run's chunks take about that time
      // when they are pieces of one collective; chunks that are collectives
      // of their own hold the links (k - 1) L longer, which this leaves out.
      for (const StallCredit &credit : result.credits.credits)
        leads.push_back({credit.stall.op, credit.chainEnd, credit.credit});
      // Both models are plain, without memory passes. Where a link's
      // transfer can fill the memory channel (memoryRho at or above
      // options.model.memoryRho), the kernels' memory floor and the
      // transfers' traffic slow a run, so the credit is optimistic there.
      // Should credited times stray far from judged rollouts on such
      // machines, take both models through MemoryPasses in step, as
      // estimateChunks does.
      double plain = criticalPathModel(events, machine).time;
      ModelPace pace;
      pace.leads = leads;
      credited = criticalPathModel(events, machine, pace);
      result.plainModel = plain;
      result.creditedModel = credited->time;
      result.time =
          std::min(simulated.time, simulated.time - (plain - credited->time));
    }
  }
  if (!detailed)
    return result;

  CpuTimer timer(cpu.logging);
  result.heldStallSeconds = heldStallSeconds(events, times, machine);
  if (!credited)
    return result;
  // Each credit's realized lead is how far before its chain's end the
  // reader started; the rest of the credit was held. The reader cap is the
  // reader's, once however many chains lead it.
  double tolerance = 1e-9 * simulated.time;
  SmallVector<unsigned> readers;
  for (const StallCredit &credit : result.credits.credits) {
    double realized = std::clamp(credited->finish[credit.chainEnd] -
                                     credited->start[credit.stall.op],
                                 0.0, credit.credit);
    if (credit.credit - realized > tolerance) {
      ++result.heldChains;
      result.heldLoss += credit.credit - realized;
    }
    if (llvm::is_contained(readers, credit.stall.op))
      continue;
    readers.push_back(credit.stall.op);
    double cap = readerCap(events, *credited, credit.stall.op);
    if (cap > tolerance) {
      ++result.readerCapReaders;
      result.readerCapLoss += cap;
    }
  }
  double share = std::max(0.0, 1 - memoryRho(machine));
  for (ModelPace::Lead &lead : leads)
    lead.seconds *= share;
  ModelPace memoryPace;
  memoryPace.leads = leads;
  double memoryCredited = criticalPathModel(events, machine, memoryPace).time;
  result.memoryTime = std::min(
      simulated.time, simulated.time - (*result.plainModel - memoryCredited));
  return result;
}

SmallVector<bool> pruneRuns(const EventList &events, ArrayRef<ChunkRun> runs,
                            ChunkPrices &prices, const Machine &machine,
                            const ChunkModelOptions &options) {
  SmallVector<bool> pruned(runs.size(), false);
  auto keptRuns = [&](std::optional<unsigned> without) {
    SmallVector<ChunkRun, 0> kept;
    for (auto [index, run] : llvm::enumerate(runs))
      if (!pruned[index] && index != without)
        kept.push_back(run);
    return kept;
  };
  while (true) {
    MemoryPasses all(events, keptRuns(std::nullopt), prices, machine, options);
    // The kept run whose removal lowers M(runs) most, among those whose
    // removal doesn't raise it.
    std::optional<std::pair<double, unsigned>> least;
    for (unsigned index = 0; index < runs.size(); ++index) {
      if (pruned[index])
        continue;
      MemoryPasses without(events, keptRuns(index), prices, machine, options);
      unsigned passes = settleTogether(all, without);
      double rise = without.model().passTimes[passes - 1] -
                    all.model().passTimes[passes - 1];
      if (rise <= leastPositiveGain(all.model().passTimes[passes - 1]) &&
          (!least || rise < least->first))
        least = {rise, index};
    }
    if (!least)
      return pruned;
    pruned[least->second] = true;
  }
}

FailureOr<JudgedRuns> judge(const EventList &events,
                            const CostRecord &simulated,
                            ArrayRef<ChunkRun> proposed, const Machine &machine,
                            ChunkPrices &prices,
                            const ChunkRolloutOptions &options,
                            function_ref<InFlightDiagnostic()> emitError,
                            ChunkCounters *counters, WritableRuns writable) {
  assert(!simulated.infeasible && simulated.runs.empty() &&
         "runs are judged against a plain, feasible rollout");
  ChunkCounters unused;
  ChunkCounters &counted = counters ? *counters : unused;
  QueryFreeTimer timer(counted.cpu.judge, counted.cpu);
  unsigned eventCount = events.events.size();

  auto keep = [&](ArrayRef<ChunkRun> runs) {
    return writable ? writable(runs) : SmallVector<ChunkRun, 0>(runs);
  };
  JudgedRuns judged;
  judged.time = simulated.time;
  SmallVector<ChunkRun, 0> kept = keep(proposed);
  judged.pruned = pruneRuns(events, kept, prices, machine, options.model);
  SmallVector<ChunkRun, 0> current;
  for (auto [run, pruned] : llvm::zip_equal(kept, judged.pruned))
    if (!pruned)
      current.push_back(run);

  for (unsigned round = 0; round < kJudgeRounds && !current.empty(); ++round) {
    ExpandedList expanded = expand(events, current, prices, machine);
    FailureOr<CostRecord> record = rollout(expanded.events, machine, emitError,
                                           options.momentsPerActivity);
    if (failed(record))
      return failure();
    judged.rounds.push_back({current, record->time});
    if (record->time >= judged.time)
      break;
    judged.time = record->time;
    judged.runs = current;
    bool lastRound = round + 1 == kJudgeRounds;
    if (lastRound && !options.largestStall)
      break;
    FrozenTimes times = collapseTimes(expanded, *record, eventCount);
    SmallVector<Stall> stalls = findStalls(
        events, times, machine, /*carriedOnly=*/true, options.runs.holdEdges);
    if (options.largestStall) {
      judged.largestStall = 0;
      for (const Stall &stall : stalls)
        judged.largestStall = std::max(*judged.largestStall, stall.seconds);
    }
    if (lastRound)
      break;

    ScreenedStalls screened = screenSignificant(
        events, stalls, record->time, std::nullopt, prices, machine, options);
    counted.insignificantStalls +=
        screened.count(ScreenedStalls::Outcome::Insignificant);
    RunPlan next =
        planRuns(events, times, screened.served, prices, machine, options.runs,
                 options.sections, options.memory, current);
    LLVM_DEBUG({
      llvm::dbgs() << "judge round " << round + 1 << ": time " << record->time
                   << ", runs next " << next.runs.size() << "; stalls";
      for (const StallPlan &served : next.stalls)
        llvm::dbgs() << " " << served.stall.op << " on " << served.stall.input
                     << " E' " << served.stall.recoverable << " ("
                     << (served.run ? "run" : "no run") << ")";
      llvm::dbgs() << "\n";
    });
    SmallVector<ChunkRun, 0> nextRuns = keep(next.runs);
    if (sameRuns(nextRuns, current))
      break;
    current = std::move(nextRuns);
  }
  return judged;
}

} // namespace mlir::enzyme::distributed::lns
