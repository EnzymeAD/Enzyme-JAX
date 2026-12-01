#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <variant>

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
// (k - 1) beta per kernel item, and a memory pass of each split and join.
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
    overhead +=
        item.count() * chordPrice(whole, *largest, run.largest, item.count()) -
        whole;
  }
  for (const ChunkRun::Split &split : run.splits)
    overhead += 2 * split.bytes / memoryBandwidth;
  for (const ChunkRun::Join &join : run.joins)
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
    double needed =
        chainLatency(events, served.stall.input) + overhead[*served.run];
    if (credit >= needed)
      realized[*served.run] = true;
  }
  return realized;
}

} // namespace

double memoryRho(const Machine &machine) {
  double rho = 0;
  double memoryBandwidth = machine.channels[machine.memory].capacity;
  for (unsigned link : machine.axisLink)
    rho = std::max(rho, machine.eventMemoryFactor *
                            machine.channels[link].capacity / memoryBandwidth);
  return rho;
}

ChunkModel chunkedModel(const EventList &events, ArrayRef<ChunkRun> runs,
                        ChunkPrices &prices, const Machine &machine,
                        const ChunkModelOptions &options) {
  assert(!events.infeasible && "a chunked model times a feasible list");
  ChunkModel model;
  SmallVector<double> floorBytes;
  SmallVector<bool> draws;
  ModelPace floor;
  if (!runs.empty()) {
    model.expanded = expand(events, runs, prices, machine);
    floor = floorPace(*model.expanded, machine, floorBytes, draws);
  }
  const EventList &list = model.expanded ? model.expanded->events : events;

  bool passes =
      options.memoryPasses > 1 && memoryRho(machine) >= options.memoryRho;
  SmallVector<ModelSpan> spans;
  model.record =
      criticalPathModel(list, machine, floor, passes ? &spans : nullptr);
  model.passTimes.push_back(model.record.time);
  if (!passes)
    return model;

  Timeline timeline = timelineOf(list, machine);
  SmallVector<double> share(list.events.size(), 1.0), stretch;
  for (unsigned pass = 1; pass < options.memoryPasses; ++pass) {
    stretch.clear();
    for (auto [index, read] : llvm::enumerate(memoryShares(timeline, spans))) {
      share[index] = options.memoryDamping * read +
                     (1 - options.memoryDamping) * share[index];
      stretch.push_back(1.0 / std::max(share[index], kLeastShare));
    }
    spans.clear();
    bool last = pass + 1 == options.memoryPasses;
    double before = model.record.time;
    model.record = criticalPathModel(list, machine, ModelPace{stretch, {}, {}},
                                     last ? nullptr : &spans);
    model.passTimes.push_back(model.record.time);
    // The first stretched pass is not compared with the floor-paced one
    // before it: they are paced differently, so a small move between them
    // doesn't say the shares settled.
    if (pass > 1 &&
        std::abs(model.record.time - before) < options.memorySettled * before)
      break;
  }
  return model;
}

FailureOr<ChunkedRollout>
chunkedRollout(const EventList &events, const Machine &machine,
               ChunkPrices &prices, const ChunkRolloutOptions &options,
               function_ref<InFlightDiagnostic()> emitError,
               ChunkCounters *counters) {
  ChunkedRollout result;
  FailureOr<CostRecord> record =
      rollout(events, machine, emitError, options.momentsPerActivity);
  if (failed(record))
    return failure();
  result.record = std::move(*record);
  if (result.record.infeasible)
    return result;

  double cpuStart = processSeconds();
  unsigned count = events.events.size();
  FrozenTimes times = frozenTimes(result.record, count);
  SmallVector<Stall> stalls = findStalls(events, times, machine);
  result.plan = planRuns(events, times, stalls, prices, machine, options.runs,
                         options.sections, options.memory);
  unsigned proposed = result.plan.runs.size();
  result.dropped.assign(proposed, false);
  result.kept.assign(proposed, false);
  if (proposed != 0) {
    result.without = chunkedModel(events, {}, prices, machine, options.model);
    result.with =
        chunkedModel(events, result.plan.runs, prices, machine, options.model);
    SmallVector<bool> realized = realizedRuns(
        events, result.plan, prices, machine, *result.without, *result.with);
    SmallVector<ChunkRun, 0> kept;
    for (auto [index, run] : llvm::enumerate(result.plan.runs)) {
      result.dropped[index] = !realized[index];
      if (realized[index])
        kept.push_back(run);
    }
    if (kept.empty())
      result.with = result.without;
    else if (kept.size() != proposed)
      result.with = chunkedModel(events, kept, prices, machine, options.model);

    double plainTime = result.record.time;
    double estimate =
        plainTime - (result.without->record.time - result.with->record.time);
    if (!kept.empty() && estimate < plainTime) {
      result.record.time = estimate;
      result.record.runs.assign(kept.begin(), kept.end());
      for (auto [index, isRealized] : llvm::enumerate(realized))
        result.kept[index] = isRealized;
    }
  }
  if (counters)
    counters->cpuSeconds += processSeconds() - cpuStart;
  return result;
}

} // namespace mlir::enzyme::distributed::lns
