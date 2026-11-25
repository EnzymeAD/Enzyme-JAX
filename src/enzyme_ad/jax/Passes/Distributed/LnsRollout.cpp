#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <limits>
#include <tuple>
#include <variant>

namespace mlir::enzyme::distributed::lns {

namespace {

// A kernel event as an operator: it waits on its inputs, runs at most at
// 1 / seconds and moves its touched bytes through memory.
//
// The memory use is clamped to what the memory channel carries in `seconds`,
// so a kernel alone takes exactly its latency. A backend may price a kernel
// below its boundary bytes over the memory bandwidth (a free reshape, a
// skipped op); without the clamp, memory would slow it alone and the rollout
// would charge it more than its price. A kernel of no time uses nothing and
// finishes the moment it starts.
Activity kernelActivity(const KernelEvent &kernel, const Machine &machine) {
  Activity activity;
  activity.isOperator = true;
  activity.waitsOn.assign(kernel.inputs.begin(), kernel.inputs.end());
  if (kernel.seconds <= 0)
    return activity;
  activity.cap = 1.0 / kernel.seconds;
  double memoryBytes =
      std::min(kernel.touchedBytes,
               kernel.seconds * machine.channels[machine.memory].capacity);
  if (memoryBytes > 0)
    activity.uses.push_back({machine.memory, memoryBytes});
  return activity;
}

// A communication event: its latency, then its volume on each axis's link
// and eventMemoryFactor times its largest volume on memory.
//
// Link uses are sorted longest transfer (volume / link capacity) first, with
// stable ties in axis order, and the memory use is appended after them. Hence
// uses[0] is the main channel: the link that takes longest alone.
Activity commActivity(const CommEvent &comm, const Machine &machine) {
  Activity activity;
  activity.latency = comm.latency;
  activity.supplier = comm.supplier;
  double largestVolume = 0;
  for (auto [axis, volume] : llvm::enumerate(comm.volume)) {
    if (volume == 0)
      continue;
    activity.uses.push_back({machine.axisLink[axis], volume});
    largestVolume = std::max(largestVolume, volume);
  }
  auto transferTime = [&](const Use &use) {
    return use.weight / machine.channels[use.channel].capacity;
  };
  llvm::stable_sort(activity.uses, [&](const Use &lhs, const Use &rhs) {
    return transferTime(lhs) > transferTime(rhs);
  });
  if (machine.eventMemoryFactor > 0 && largestVolume > 0)
    activity.uses.push_back(
        {machine.memory, machine.eventMemoryFactor * largestVolume});
  return activity;
}

} // namespace

bool better(const CostRecord &a, const CostRecord &b) {
  return std::tie(a.overflow, a.time) < std::tie(b.overflow, b.time);
}

FailureOr<CostRecord> rollout(const EventList &events, const Machine &machine,
                              function_ref<InFlightDiagnostic()> emitError,
                              unsigned momentsPerActivity) {
  CostRecord record;
  if (events.infeasible) {
    record.time = std::numeric_limits<double>::infinity();
    record.overflow = std::numeric_limits<uint64_t>::max();
    record.infeasible = events.infeasible;
    return record;
  }

  // Activity i is event i: the events' device order is the operators' order,
  // and every event reads only earlier ones, as the timeline requires.
  Timeline timeline;
  for (const Channel &channel : machine.channels)
    timeline.capacity.push_back(channel.capacity);
  SmallVector<unsigned> operatorEvents;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      timeline.activities.push_back(kernelActivity(*kernel, machine));
      operatorEvents.push_back(index);
    } else {
      timeline.activities.push_back(
          commActivity(std::get<CommEvent>(event.body), machine));
    }
  }

  SimResult result = simulate(timeline, momentsPerActivity);
  if (result.failure) {
    InFlightDiagnostic diagnostic = emitError();
    diagnostic << "rollout failed: " << *result.failure;
    if (result.failedTurn < operatorEvents.size())
      diagnostic << " (step "
                 << events.events[operatorEvents[result.failedTurn]].step
                 << ")";
    return failure();
  }

  // Activity indices are event indices, so slices and the critical path carry
  // over as they are.
  record.time = result.time;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body))
      record.ops.push_back({unsigned(index), result.start[index],
                            result.finish[index], kernel->seconds,
                            result.delay[index],
                            std::move(result.slices[index])});
    else
      record.events.push_back({unsigned(index), result.start[index],
                               result.finish[index], result.exposed[index]});
    if (result.critical[index])
      record.criticalPath.push_back(index);
  }
  return record;
}

ModelRecord criticalPathModel(const EventList &events, const Machine &machine) {
  ModelRecord model;
  if (events.infeasible) {
    model.time = std::numeric_limits<double>::infinity();
    return model;
  }

  // Forward pass. Per event, its start and, for a kernel event, the kernel
  // event before it.
  unsigned count = events.events.size();
  SmallVector<double> start(count, 0);
  SmallVector<std::optional<unsigned>> previousKernel(count);
  model.finish.assign(count, 0);
  std::optional<unsigned> lastKernel;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      double ready = lastKernel ? model.finish[*lastKernel] : 0;
      for (unsigned input : kernel->inputs)
        ready = std::max(ready, model.finish[input]);
      start[index] = ready;
      previousKernel[index] = lastKernel;
      lastKernel = index;
    } else if (std::optional<unsigned> supplier =
                   std::get<CommEvent>(event.body).supplier) {
      start[index] = model.finish[*supplier];
    }
    model.finish[index] = start[index] + aloneSeconds(machine, event);
    model.time = std::max(model.time, model.finish[index]);
  }

  // Backtrack from the events that finish last through what each waited on.
  double tolerance = 1e-9 * model.time;
  SmallVector<bool> onPath(count, false);
  SmallVector<unsigned> pending;
  for (unsigned index = 0; index < count; ++index)
    if (model.finish[index] >= model.time - tolerance)
      pending.push_back(index);
  auto reach = [&](unsigned index) {
    if (!onPath[index])
      pending.push_back(index);
  };
  while (!pending.empty()) {
    unsigned index = pending.pop_back_val();
    if (onPath[index])
      continue;
    onPath[index] = true;
    const Event &event = events.events[index];
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      // A kernel starting within the tolerance of 0 waited on nothing.
      if (start[index] <= tolerance)
        continue;
      auto waitedOn = [&](unsigned other) {
        return model.finish[other] >= start[index] - tolerance;
      };
      if (previousKernel[index] && waitedOn(*previousKernel[index]))
        reach(*previousKernel[index]);
      for (unsigned input : kernel->inputs)
        if (waitedOn(input))
          reach(input);
    } else if (std::optional<unsigned> supplier =
                   std::get<CommEvent>(event.body).supplier) {
      reach(*supplier);
    }
  }
  for (unsigned index = 0; index < count; ++index)
    if (onPath[index])
      model.critical.push_back(index);
  return model;
}

} // namespace mlir::enzyme::distributed::lns
