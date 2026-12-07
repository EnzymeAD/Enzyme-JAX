#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cassert>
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
  activity.issueAfter = comm.issueAfter;
  activity.follows = comm.previousChunks;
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
  return std::make_tuple(a.overflow, a.rankTime()) <
         std::make_tuple(b.overflow, b.rankTime());
}

Timeline timelineOf(const EventList &events, const Machine &machine) {
  Timeline timeline;
  for (const Channel &channel : machine.channels)
    timeline.capacity.push_back(channel.capacity);
  timeline.service.resize(machine.channels.size());
  for (auto [axis, link] : llvm::enumerate(machine.axisLink))
    timeline.service[link] = {true, machine.inFlight[axis]};
  for (const Event &event : events.events) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body))
      timeline.activities.push_back(kernelActivity(*kernel, machine));
    else
      timeline.activities.push_back(
          commActivity(std::get<CommEvent>(event.body), machine));
  }
  return timeline;
}

FailureOr<CostRecord> rollout(const EventList &events, const Machine &machine,
                              function_ref<InFlightDiagnostic()> emitError,
                              unsigned momentsPerActivity) {
  CostRecord record;
  if (events.infeasible) {
    record.time = std::numeric_limits<double>::infinity();
    record.plainTime = record.time;
    record.creditedTime = record.time;
    record.overflow = std::numeric_limits<uint64_t>::max();
    record.infeasible = events.infeasible;
    return record;
  }

  // Activity i is event i: the events' device order is the operators' order,
  // and every event reads only earlier ones, as the timeline requires.
  Timeline timeline = timelineOf(events, machine);
  SmallVector<unsigned> operatorEvents;
  for (auto [index, event] : llvm::enumerate(events.events))
    if (std::holds_alternative<KernelEvent>(event.body))
      operatorEvents.push_back(index);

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
  record.plainTime = result.time;
  record.creditedTime = result.time;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body))
      record.ops.push_back({unsigned(index), result.start[index],
                            result.finish[index], kernel->seconds,
                            result.delay[index],
                            std::move(result.slices[index])});
    else
      record.events.push_back({unsigned(index), result.start[index],
                               result.finish[index], result.exposed[index],
                               result.heldBehind[index]});
    if (result.critical[index])
      record.criticalPath.push_back(index);
  }
  return record;
}

namespace {

// The forward pass of criticalPathModel: a moment-by-moment timing in which
// kernel events run alone, one after another, and communication events pass
// the in-flight rule's admission (FlightGate), wait out their latency, then
// move while they hold every link they use. Times are paced by ModelPace,
// and a ModelDispatch, if any, orders the kernel events and holds events.
class ModelTiming {
public:
  ModelTiming(const EventList &events, const Machine &machine,
              const ModelPace &pace, SmallVectorImpl<ModelSpan> *spans,
              ModelDispatch *dispatch)
      : events(events), pace(pace), spans(spans), dispatch(dispatch),
        memoryBandwidth(machine.channels[machine.memory].capacity),
        gate(flightLimits(machine)) {
    assert((pace.leads.empty() || (!dispatch && !spans)) &&
           "leads are taken in list order, without spans");
    for (const ModelPace::Lead &edge : pace.leads) {
      double &lead = leadOf[{edge.reader, edge.input}];
      lead = std::max(lead, edge.seconds);
    }
    unsigned count = events.events.size();
    start.assign(count, 0);
    finish.assign(count, 0);
    heldBehind.assign(count, std::nullopt);
    previousKernel.assign(count, std::nullopt);
    done.assign(count, false);
    admitted.assign(count, false);
    issuedAfter.assign(count, std::nullopt);
    releasedAt.assign(count, 0);
    gatesLeft.assign(count, 0);
    latencyEnd.assign(count, 0);
    left.assign(count, 0);
    memoryRate.assign(count, 0);
    links.resize(count);
    dependents.resize(count);
    taker.resize(machine.channels.size());
    for (auto [index, event] : llvm::enumerate(events.events)) {
      if (std::holds_alternative<KernelEvent>(event.body)) {
        kernels.push_back(index);
        continue;
      }
      const CommEvent &comm = std::get<CommEvent>(event.body);
      double largestVolume = 0;
      for (auto [axis, volume] : llvm::enumerate(comm.volume)) {
        if (volume == 0)
          continue;
        links[index].push_back(machine.axisLink[axis]);
        largestVolume = std::max(largestVolume, volume);
      }
      left[index] =
          (aloneSeconds(machine, event) - comm.latency) * stretchOf(index);
      if (!pace.drawsMemory.empty() && pace.drawsMemory[index] &&
          left[index] > 0)
        memoryRate[index] =
            machine.eventMemoryFactor * largestVolume / left[index];
      assert(
          (!comm.issueAfter || (*comm.issueAfter < index &&
                                std::holds_alternative<KernelEvent>(
                                    events.events[*comm.issueAfter].body))) &&
          "an issue point is an earlier kernel event");
      assert(llvm::all_of(comm.previousChunks,
                          [&](unsigned earlier) { return earlier < index; }) &&
             "a previous chunk is an earlier event");
      SmallVector<unsigned> releasers(comm.previousChunks.begin(),
                                      comm.previousChunks.end());
      for (std::optional<unsigned> releaser : {comm.supplier, comm.issueAfter})
        if (releaser)
          releasers.push_back(*releaser);
      for (unsigned releaser : releasers) {
        dependents[releaser].push_back(index);
        ++gatesLeft[index];
      }
      if (gatesLeft[index] == 0)
        releasedFirst.push_back(index);
    }
  }

  void run() {
    for (unsigned index : releasedFirst)
      release(index);
    issueHeld(std::nullopt, /*stuck=*/false);
    while (true) {
      settle();
      if (doneCount == events.events.size())
        return;
      // Only held events are left to unblock the device.
      if (dispatch && !runningKernel && flying.empty()) {
        issueHeld(std::nullopt, /*stuck=*/true);
        continue;
      }
      serve();
      advance();
    }
  }

  // Per event: when it started (a kernel event) or was admitted (a
  // communication event), and when it finished.
  SmallVector<double> start, finish;
  // Per communication event, the event it last waited behind for a link, if
  // it ever did.
  SmallVector<std::optional<unsigned>> heldBehind;
  // Per kernel event, the kernel event run before it.
  SmallVector<std::optional<unsigned>> previousKernel;
  // Per communication event the dispatch held, the kernel event it was
  // issued after, which may be none: issued at time 0, or while nothing else
  // could happen.
  SmallVector<std::optional<std::optional<unsigned>>> issuedAfter;

private:
  static SmallVector<std::optional<unsigned>>
  flightLimits(const Machine &machine) {
    SmallVector<std::optional<unsigned>> limits(machine.channels.size());
    for (auto [axis, link] : llvm::enumerate(machine.axisLink))
      limits[link] = machine.inFlight[axis];
    return limits;
  }

  double stretchOf(unsigned index) const {
    return pace.stretch.empty() ? 1.0 : pace.stretch[index];
  }

  ModelState state() const {
    return {t, done, finish, releasedAt, admitted, latencyEnd, left};
  }

  void markDone(unsigned index) {
    done[index] = true;
    finish[index] = t;
    ++doneCount;
    gate.leave(links[index]);
    for (unsigned dependent : dependents[index])
      if (--gatesLeft[dependent] == 0)
        release(dependent);
  }

  // Releases communication event `index` now, unless the dispatch holds it.
  // An event the dispatch issues goes after those released at the same
  // moment.
  void release(unsigned index, bool issued = false) {
    if (dispatch && !issued && dispatch->hold(index, state()))
      return;
    releasedAt[index] = t;
    gate.release(index, t, links[index], /*late=*/issued);
  }

  void issueHeld(std::optional<unsigned> finished, bool stuck) {
    if (!dispatch)
      return;
    SmallVector<unsigned> issued;
    dispatch->issue(finished, stuck, state(), issued);
    // An assert alone would leave a release build looping on the same
    // moment.
    if (stuck && issued.empty())
      llvm::report_fatal_error(
          "nothing can happen: the model is stuck with nothing held");
    for (unsigned index : issued) {
      issuedAfter[index] = finished;
      release(index, /*issued=*/true);
    }
  }

  // The kernel event to start now, if any: the dispatch's, else the next in
  // list order once its inputs have finished.
  std::optional<unsigned> nextToStart() {
    if (dispatch)
      return dispatch->nextKernel(state());
    unsigned index = kernels[startedKernels];
    const auto &kernel = std::get<KernelEvent>(events.events[index].body);
    if (llvm::all_of(kernel.inputs,
                     [&](unsigned input) { return done[input]; }))
      return index;
    return std::nullopt;
  }

  // The events in flight on any of `index`'s links.
  SmallVector<unsigned> inFlightBeside(unsigned index) const {
    SmallVector<unsigned> beside;
    for (unsigned other : flying)
      if (other != index && llvm::any_of(links[other], [&](unsigned link) {
            return llvm::is_contained(links[index], link);
          }))
        beside.push_back(other);
    return beside;
  }

  // Records that `index` waits behind `holder` for a link now.
  void noteWait(unsigned index, unsigned holder) {
    if (dispatch && !heldBehind[index])
      dispatch->firstWait(index, holder, inFlightBeside(index), state());
    heldBehind[index] = holder;
  }

  bool kernelFinished() const {
    return floored ? kernelWork <= 0 : finish[*runningKernel] <= t;
  }

  // When kernel event `index`, ready at `t`, starts under its leads
  // (ModelPace::leads): once the kernel before it has finished and each input
  // has, less the input's lead. In list order the device sat idle since the
  // kernel before it finished, so the start may lie before `t`.
  double ledStart(unsigned index, const KernelEvent &kernel) const {
    double begin = lastStarted ? finish[*lastStarted] : 0;
    for (unsigned input : kernel.inputs)
      begin = std::max(begin, finish[input] - leadOf.lookup({index, input}));
    return begin;
  }

  // Starts kernel event `index` at `t`, or earlier under a lead. A floored
  // kernel's finish is known only once it is reached, as its pace follows the
  // traffic beside it.
  void startKernel(unsigned index) {
    const auto &kernel = std::get<KernelEvent>(events.events[index].body);
    double seconds = kernel.seconds * stretchOf(index);
    double begin = pace.leads.empty() ? t : ledStart(index, kernel);
    start[index] = begin;
    previousKernel[index] = lastStarted;
    lastStarted = index;
    runningKernel = index;
    floored =
        !pace.floorBytes.empty() && pace.floorBytes[index] > 0 && seconds > 0;
    assert((!floored || pace.leads.empty()) && "a floored kernel has no lead");
    if (!floored) {
      // A led kernel can't finish before the input it read ahead of.
      finish[index] = std::max(t, begin + seconds);
      return;
    }
    kernelWork = seconds;
    // At most what memory carries in its seconds, so that alone it runs at
    // its own rate.
    kernelDemand = std::min(pace.floorBytes[index] / seconds, memoryBandwidth);
  }

  // Applies every change at `t`: finishes, the next kernel event's start and
  // admissions. As in the rollout, admission waits until the rest settles,
  // so ties in release go by event order.
  void settle() {
    bool changed = true;
    while (changed) {
      changed = false;
      if (runningKernel && kernelFinished()) {
        unsigned finished = *runningKernel;
        markDone(finished);
        runningKernel.reset();
        issueHeld(finished, /*stuck=*/false);
        changed = true;
      }
      llvm::erase_if(flying, [&](unsigned index) {
        if (latencyEnd[index] > t || left[index] > 0)
          return false;
        markDone(index);
        changed = true;
        return true;
      });
      if (!runningKernel && startedKernels < kernels.size()) {
        if (std::optional<unsigned> index = nextToStart()) {
          if (dispatch && idleSince)
            dispatch->startAfterIdle(*index, *idleSince, state());
          idleSince.reset();
          ++startedKernels;
          startKernel(*index);
          changed = true;
        } else if (!idleSince) {
          idleSince = t;
        }
      }
      if (changed)
        continue;
      for (unsigned index : gate.admit()) {
        start[index] = t;
        admitted[index] = true;
        latencyEnd[index] =
            t + std::get<CommEvent>(events.events[index].body).latency;
        flying.push_back(index);
        changed = true;
      }
    }
  }

  // Chooses this moment's moving events: in admission order, an event past
  // its latency moves if none of its links is taken yet, and takes them. One
  // that can't, and every queued event, records what it waits behind. A
  // floored kernel takes what memory the moving traffic leaves it.
  void serve() {
    moving.clear();
    llvm::fill(taker, std::nullopt);
    for (unsigned index : flying) {
      if (latencyEnd[index] > t)
        continue;
      const unsigned *taken = llvm::find_if(
          links[index], [&](unsigned link) { return taker[link].has_value(); });
      if (taken != links[index].end()) {
        noteWait(index, *taker[*taken]);
        continue;
      }
      for (unsigned link : links[index])
        taker[link] = index;
      moving.push_back(index);
    }
    // A full link's holder: the event moving on it, else the earliest
    // admitted in flight on it.
    SmallVector<std::optional<unsigned>> holder = taker;
    for (unsigned index : flying)
      for (unsigned link : links[index])
        if (!holder[link])
          holder[link] = index;
    for (auto [queued, wait] : llvm::zip_equal(gate.queued(), gate.waits())) {
      assert((!wait.fullLink || holder[*wait.fullLink]) &&
             "a full link has an event in flight");
      noteWait(queued.activity,
               wait.fullLink ? *holder[*wait.fullLink] : *wait.earlier);
    }
    if (runningKernel && floored) {
      double drawn = 0;
      for (unsigned index : moving)
        drawn += memoryRate[index];
      kernelSpeed =
          std::min(1.0, std::max(0.0, memoryBandwidth - drawn) / kernelDemand);
    }
  }

  // Moves to the next moment: a kernel event finishing, a latency ending or
  // a moving event finishing.
  void advance() {
    double next = std::numeric_limits<double>::infinity();
    if (runningKernel) {
      if (!floored)
        next = finish[*runningKernel];
      else if (kernelSpeed > 0)
        next = t + kernelWork / kernelSpeed;
    }
    for (unsigned index : flying)
      if (latencyEnd[index] > t)
        next = std::min(next, latencyEnd[index]);
    for (unsigned index : moving)
      next = std::min(next, t + left[index]);
    assert(next < std::numeric_limits<double>::infinity() &&
           "nothing can happen: the model is stuck");
    if (spans && (runningKernel || !moving.empty()))
      spans->push_back(
          {t, next, runningKernel, {moving.begin(), moving.end()}});
    // What ends within the rollout's tolerance of `next` ends exactly at it,
    // so that near-equal finishes release their dependents in one moment, in
    // event order, as in the rollout.
    double snap = next * (1.0 + kTight);
    if (runningKernel && !floored && finish[*runningKernel] <= snap)
      finish[*runningKernel] = next;
    if (runningKernel && floored)
      kernelWork = kernelSpeed > 0 && t + kernelWork / kernelSpeed <= snap
                       ? 0
                       : kernelWork - kernelSpeed * (next - t);
    for (unsigned index : flying)
      if (latencyEnd[index] > t && latencyEnd[index] <= snap)
        latencyEnd[index] = next;
    for (unsigned index : moving)
      left[index] = t + left[index] <= snap ? 0 : left[index] - (next - t);
    t = next;
  }

  const EventList &events;
  const ModelPace &pace;
  // The largest lead on each (reader, input) edge.
  llvm::DenseMap<std::pair<unsigned, unsigned>, double> leadOf;
  SmallVectorImpl<ModelSpan> *spans;
  ModelDispatch *dispatch;
  double memoryBandwidth;
  FlightGate gate;
  SmallVector<bool> done;
  // Per communication event, whether it was admitted and when it was
  // released.
  SmallVector<bool> admitted;
  SmallVector<double> releasedAt;
  // The communication events with nothing to wait for, released at time 0
  // once run() starts.
  SmallVector<unsigned> releasedFirst;
  // Per communication event: when its latency ends, its transfer seconds
  // left, the links it uses, and the bytes per ns it draws from floored
  // kernels while it moves.
  SmallVector<double> latencyEnd, left, memoryRate;
  SmallVector<SmallVector<unsigned>> links;
  // Per event, the communication events it releases (as their supplier,
  // issue point or previous chunk), and per communication event, how many of
  // its releasers have not finished.
  SmallVector<SmallVector<unsigned>> dependents;
  SmallVector<unsigned> gatesLeft;
  // The kernel events in list order, how many have started, the one started
  // last, the one running, and since when the device has sat idle.
  SmallVector<unsigned> kernels;
  size_t startedKernels = 0;
  std::optional<unsigned> lastStarted;
  std::optional<unsigned> runningKernel;
  std::optional<double> idleSince;
  // For a floored running kernel: its seconds of work left at full pace, its
  // memory bytes per ns at full pace, and this moment's pace.
  bool floored = false;
  double kernelWork = 0, kernelDemand = 0, kernelSpeed = 1;
  // The admitted communication events not finished, in admission order, and
  // those moving this moment.
  SmallVector<unsigned> flying, moving;
  // Per channel, the event moving on it this moment.
  SmallVector<std::optional<unsigned>> taker;
  size_t doneCount = 0;
  double t = 0;
};

} // namespace

ModelRecord criticalPathModel(const EventList &events, const Machine &machine) {
  return criticalPathModel(events, machine, ModelPace{});
}

ModelRecord criticalPathModel(const EventList &events, const Machine &machine,
                              const ModelPace &pace,
                              SmallVectorImpl<ModelSpan> *spans,
                              ModelDispatch *dispatch) {
  ModelRecord model;
  if (events.infeasible) {
    model.time = std::numeric_limits<double>::infinity();
    return model;
  }

  unsigned count = events.events.size();
  ModelTiming timing(events, machine, pace, spans, dispatch);
  timing.run();
  model.start = timing.start;
  model.finish = timing.finish;
  for (double finish : model.finish)
    model.time = std::max(model.time, finish);
  ArrayRef<double> start = timing.start;
  ArrayRef<std::optional<unsigned>> previousKernel = timing.previousKernel;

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
    } else if (timing.heldBehind[index]) {
      reach(*timing.heldBehind[index]);
    } else if (std::optional<std::optional<unsigned>> issuer =
                   timing.issuedAfter[index]) {
      // A held event goes back to the kernel it was issued after.
      if (*issuer)
        reach(**issuer);
    } else {
      // What released it: of its supplier, its issue point and its previous
      // chunks, the one that finished last.
      const CommEvent &comm = std::get<CommEvent>(event.body);
      std::optional<unsigned> last;
      auto consider = [&](unsigned releaser) {
        if (!last || model.finish[releaser] > model.finish[*last])
          last = releaser;
      };
      for (std::optional<unsigned> releaser : {comm.supplier, comm.issueAfter})
        if (releaser)
          consider(*releaser);
      for (unsigned releaser : comm.previousChunks)
        consider(releaser);
      if (last)
        reach(*last);
    }
  }
  for (unsigned index = 0; index < count; ++index)
    if (onPath[index])
      model.critical.push_back(index);
  return model;
}

namespace {

// The member of `group` that owns its mesh digit on an edge reading `axes`:
// one reduced over, or one on the input side and absent from the output side.
// On an edge from a frozen argument, whose input side has no logical axes, it
// is the member on the output side instead: its placement forces the
// communication.
// At most one member is on each side: an edge side's axes pairwise conflict
// (LogicalAxisOverlap relates them, and the verifier puts reduced axes on the
// input mesh), and a legal group holds no two conflicting axes.
std::optional<unsigned> owningMember(const Group &group, const StepAxes &axes) {
  auto on = [](llvm::ArrayRef<unsigned> side, unsigned axis) {
    return std::binary_search(side.begin(), side.end(), axis);
  };
  bool frozenInput = axes.input.empty();
  std::optional<unsigned> owner;
  [[maybe_unused]] unsigned inputMembers = 0, outputMembers = 0;
  for (unsigned axis : group.axes) {
    bool reduced = on(axes.reduced, axis);
    bool input = reduced || on(axes.input, axis);
    bool output = on(axes.output, axis);
    inputMembers += input;
    outputMembers += output;
    if (reduced || (input && !output) || (frozenInput && output))
      owner = axis;
  }
  assert(inputMembers <= 1 && outputMembers <= 1 &&
         "a group has at most one member on each side of an edge");
  return owner;
}

} // namespace

std::vector<SmallVector<Owner>>
eventOwners(const EventList &events, const ProgramOrder &order,
            ArrayRef<StepAxes> axes, const Plan &plan,
            ArrayRef<unsigned> binding, const Machine &machine) {
  std::vector<SmallVector<Owner>> owners(events.events.size());
  for (auto [index, event] : llvm::enumerate(events.events)) {
    const auto *comm = std::get_if<CommEvent>(&event.body);
    if (!comm)
      continue;
    const StepAxes &stepAxes = axes[event.step];
    bool edge = order.steps[event.step].kind == ProgramOrder::Step::Kind::Edge;
    assert((edge || event.term || event.piece) &&
           "communication belongs to an edge, a unit's relayout term, or a "
           "piece of a unit's kind term or of a term kernel");

    // Per owned mesh digit, its group, the group's share time on its link and
    // its owning axes.
    struct Owned {
      unsigned group;
      double seconds;
      SmallVector<unsigned> members;
    };
    SmallVector<Owned> owned;
    double totalSeconds = 0;
    for (const GroupShare &share :
         groupShares(machine, *comm, binding, [&](unsigned axis) {
           return double(machine.roundLatency[axis]);
         })) {
      const Group &group = plan.groups[share.group];
      SmallVector<unsigned> members;
      if (edge) {
        if (std::optional<unsigned> member = owningMember(group, stepAxes))
          members.push_back(*member);
      } else {
        for (unsigned axis : group.axes)
          if (llvm::is_contained(stepAxes.slots, axis))
            members.push_back(axis);
      }
      if (members.empty())
        continue;
      double seconds =
          shareSeconds(machine, machine.portLink(binding[share.group]), share);
      totalSeconds += seconds;
      owned.push_back({share.group, seconds, std::move(members)});
    }
    for (const Owned &digit : owned) {
      double weight =
          totalSeconds > 0 ? digit.seconds / totalSeconds : 1.0 / owned.size();
      if (weight == 0)
        continue;
      for (unsigned axis : digit.members)
        owners[index].push_back(
            {axis, digit.group, weight / digit.members.size()});
    }
  }
  return owners;
}

std::vector<DelaysByOwner> delaysByOwner(const CostRecord &record,
                                         ArrayRef<SmallVector<Owner>> owners) {
  std::vector<DelaysByOwner> delays;
  delays.reserve(record.ops.size());
  for (const OpRecord &op : record.ops) {
    DelaysByOwner &byOwner = delays.emplace_back();
    for (const Slice &slice : op.slices)
      for (const Owner &owner : owners[slice.activity])
        byOwner[ShardedDigit{owner.axis, owner.group}] +=
            slice.seconds * owner.fraction;
  }
  return delays;
}

} // namespace mlir::enzyme::distributed::lns
