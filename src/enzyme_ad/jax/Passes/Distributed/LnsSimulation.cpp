//===- LnsSimulation.cpp - Fluid simulation of one device's timeline ------===//

#include "src/enzyme_ad/jax/Passes/Distributed/LnsSimulation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// An event is Pending until released, then Queued until admitted.
enum class State { Pending, Queued, Latent, Running, Done };

/// An activity that neither its cap nor any channel limits takes no time once
/// its latency is over.
bool isFree(const Activity &activity) {
  return activity.uses.empty() && activity.cap == kInfinity;
}

} // namespace

double rateAlone(const Activity &activity, llvm::ArrayRef<double> capacity) {
  double rate = activity.cap;
  for (const Use &use : activity.uses)
    rate = std::min(rate, capacity[use.channel] / use.weight);
  return rate;
}

Sharing shareRates(const Timeline &timeline, llvm::ArrayRef<unsigned> running,
                   llvm::ArrayRef<unsigned> rank) {
  Sharing sharing;
  llvm::SmallVector<double> &rate = sharing.rate;
  rate.assign(running.size(), 0.0);
  sharing.heldBy.assign(running.size(), std::nullopt);
  llvm::SmallVector<double> load(timeline.capacity.size(), 0.0);
  llvm::SmallVector<double> speed(running.size());
  for (auto [slot, index] : llvm::enumerate(running)) {
    const Activity &activity = timeline.activities[index];
    speed[slot] = activity.uses.empty() ? activity.cap
                                        : 1.0 / activity.uses.front().weight;
  }
  llvm::SmallVector<bool> moving(running.size(), true);
  while (llvm::is_contained(moving, true)) {
    // Per link, the slot of the earliest admitted event still rising on it.
    llvm::SmallVector<std::optional<unsigned>> turn(timeline.capacity.size());
    for (auto [slot, index] : llvm::enumerate(running)) {
      if (!moving[slot])
        continue;
      for (const Use &use : timeline.activities[index].uses) {
        std::optional<unsigned> &head = turn[use.channel];
        if (timeline.service[use.channel].link &&
            (!head || rank[index] < rank[running[*head]]))
          head = slot;
      }
    }
    // The earliest admitted rising event holds the turn on all its links, so
    // some activity always rises.
    llvm::SmallVector<bool> rising(running.size(), false);
    for (auto [slot, index] : llvm::enumerate(running))
      rising[slot] =
          moving[slot] &&
          llvm::all_of(timeline.activities[index].uses, [&](const Use &use) {
            return !timeline.service[use.channel].link ||
                   turn[use.channel] == slot;
          });

    llvm::SmallVector<double> growth(timeline.capacity.size(), 0.0);
    double step = kInfinity;
    for (auto [slot, index] : llvm::enumerate(running)) {
      if (!rising[slot])
        continue;
      const Activity &activity = timeline.activities[index];
      if (activity.cap < kInfinity)
        step = std::min(step, (activity.cap - rate[slot]) / speed[slot]);
      for (const Use &use : activity.uses)
        growth[use.channel] += use.weight * speed[slot];
    }
    for (auto [channel, channelGrowth] : llvm::enumerate(growth))
      if (channelGrowth > 0)
        step = std::min(step, (timeline.capacity[channel] - load[channel]) /
                                  channelGrowth);
    assert(step < kInfinity && "a running activity has neither a cap nor a "
                               "channel");

    for (auto [slot, isRising] : llvm::enumerate(rising))
      if (isRising)
        rate[slot] += speed[slot] * step;
    for (auto [channel, channelGrowth] : llvm::enumerate(growth))
      load[channel] += channelGrowth * step;
    auto isFull = [&](const Use &use) {
      return load[use.channel] >=
             timeline.capacity[use.channel] * (1.0 - kTight);
    };
    for (auto [slot, index] : llvm::enumerate(running)) {
      if (!moving[slot])
        continue;
      const Activity &activity = timeline.activities[index];
      if (rate[slot] >= activity.cap * (1.0 - kTight)) {
        moving[slot] = false;
        continue;
      }
      const Use *full = llvm::find_if(activity.uses, isFull);
      if (full == activity.uses.end())
        continue;
      moving[slot] = false;
      sharing.heldBy[slot] = full->channel;
      // An event that never had its turn waits for the link, whichever
      // channel filled first.
      if (!rising[slot])
        sharing.heldBy[slot] =
            llvm::find_if(activity.uses, [&](const Use &use) {
              return timeline.service[use.channel].link &&
                     turn[use.channel] != slot;
            })->channel;
    }
  }
  return sharing;
}

namespace {

/// Removes the elements of `list` that satisfy `predicate` and returns them.
template <typename Predicate>
llvm::SmallVector<unsigned> extractIf(llvm::SmallVector<unsigned> &list,
                                      Predicate predicate) {
  llvm::SmallVector<unsigned> taken;
  llvm::erase_if(list, [&](unsigned index) {
    if (!predicate(index))
      return false;
    taken.push_back(index);
    return true;
  });
  return taken;
}

/// The moments loop. Each iteration settles everything that happens at the
/// current time (latencies ending, activities finishing, events released and
/// admitted, operators starting), allocates rates, and advances to the next
/// moment: the earliest latency expiry or finish under those rates.
class Simulation {
public:
  explicit Simulation(const Timeline &timeline)
      : timeline(timeline), gate(flightLimits(timeline)) {
    assert(timeline.service.size() == timeline.capacity.size() &&
           "every channel has a service");
    size_t count = timeline.activities.size();
    state.assign(count, State::Pending);
    rank.assign(count, 0);
    links.resize(count);
    queuedBehind.assign(count, std::nullopt);
    progress.assign(count, 0.0);
    rate.assign(count, 0.0);
    heldBy.assign(count, std::nullopt);
    latentUntil.assign(count, 0.0);
    lastCulprits.resize(count);
    previousOperator.assign(count, std::nullopt);
    result.start.assign(count, 0.0);
    result.finish.assign(count, 0.0);
    result.delay.assign(count, 0.0);
    result.exposed.assign(count, 0.0);
    result.slices.resize(count);
    result.critical.assign(count, false);
    result.heldBehind.assign(count, std::nullopt);
    for (auto [index, activity] : llvm::enumerate(timeline.activities)) {
      for (const Use &use : activity.uses)
        if (timeline.service[use.channel].link)
          links[index].push_back(use.channel);
      assert((!activity.isOperator || links[index].empty()) &&
             "operators use no link");
      assert((!activity.issueAfter ||
              (*activity.issueAfter < index &&
               timeline.activities[*activity.issueAfter].isOperator)) &&
             "an issue point is an earlier operator");
      assert(llvm::all_of(activity.follows,
                          [&](unsigned earlier) {
                            return earlier < index &&
                                   !timeline.activities[earlier].isOperator;
                          }) &&
             "an event follows earlier events");
      if (activity.isOperator) {
        if (!operators.empty())
          previousOperator[index] = operators.back();
        operators.push_back(index);
      } else {
        pending.push_back(index);
      }
    }
  }

  SimResult run(unsigned momentsPerActivity) {
    uint64_t momentsLeft =
        uint64_t(momentsPerActivity) * timeline.activities.size();
    while (true) {
      settle();
      if (doneCount == timeline.activities.size())
        break;
      if (momentsLeft == 0) {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << "the simulation is not getting anywhere: " << momentsPerActivity
           << " moments per activity used up at t = " << llvm::format("%g", t)
           << ", operator " << turn;
        result.failure = text;
        result.failedTurn = turn;
        return result;
      }
      --momentsLeft;
      allocate();
      noteHolders();
      double step = nextMoment();
      account(step);
      advance(step);
    }
    result.time = t;
    recordDelays();
    for (llvm::SmallVector<Slice> &slices : result.slices)
      llvm::sort(slices, [](const Slice &lhs, const Slice &rhs) {
        return lhs.activity < rhs.activity;
      });
    assertAccounting();
    markCriticalPath();
    return result;
  }

private:
  static llvm::SmallVector<std::optional<unsigned>>
  flightLimits(const Timeline &timeline) {
    llvm::SmallVector<std::optional<unsigned>> limits;
    for (const Service &service : timeline.service)
      limits.push_back(service.inFlight);
    return limits;
  }

  bool isDone(unsigned index) const { return state[index] == State::Done; }

  void finish(unsigned index) {
    state[index] = State::Done;
    progress[index] = 1.0;
    rate[index] = 0.0;
    result.finish[index] = t;
    ++doneCount;
    gate.leave(links[index]);
    // Only the operator holding the device can be running or finishing.
    if (timeline.activities[index].isOperator)
      ++turn;
  }

  void beginRunning(unsigned index) {
    if (isFree(timeline.activities[index])) {
      finish(index);
      return;
    }
    state[index] = State::Running;
    running.push_back(index);
  }

  void start(unsigned index) {
    result.start[index] = t;
    double latency = timeline.activities[index].latency;
    if (latency > 0) {
      state[index] = State::Latent;
      latentUntil[index] = t + latency;
      latent.push_back(index);
      return;
    }
    beginRunning(index);
  }

  /// Applies every change that happens at time `t` until none is left, since
  /// one change (a finish) can open another activity's gate at the same time.
  /// Admission waits until nothing else changes, so that every event released
  /// at `t` is queued before any of them is admitted and ties go by activity
  /// order.
  void settle() {
    bool changed = true;
    while (changed) {
      settleReleases();
      changed = false;
      for (unsigned index : gate.admit()) {
        rank[index] = admitted++;
        start(index);
        changed = true;
      }
    }
  }

  void settleReleases() {
    bool changed = true;
    while (changed) {
      changed = false;
      for (unsigned index : extractIf(latent, [&](unsigned index) {
             return latentUntil[index] <= t;
           })) {
        beginRunning(index);
        changed = true;
      }
      for (unsigned index : extractIf(running, [&](unsigned index) {
             return progress[index] >= 1.0 - kTight;
           })) {
        finish(index);
        changed = true;
      }
      for (unsigned index : extractIf(pending, [&](unsigned index) {
             const Activity &activity = timeline.activities[index];
             return (!activity.supplier || isDone(*activity.supplier)) &&
                    (!activity.issueAfter || isDone(*activity.issueAfter)) &&
                    llvm::all_of(activity.follows, [&](unsigned earlier) {
                      return isDone(earlier);
                    });
           })) {
        state[index] = State::Queued;
        gate.release(index, t, links[index]);
        changed = true;
      }
      if (turn < operators.size()) {
        unsigned index = operators[turn];
        if (state[index] == State::Pending &&
            llvm::all_of(timeline.activities[index].waitsOn,
                         [&](unsigned input) { return isDone(input); })) {
          start(index);
          changed = true;
        }
      }
    }
  }

  void allocate() {
    // Rates rise in activity order; the order changes nothing but rounding.
    llvm::sort(running);
    Sharing sharing = shareRates(timeline, running, rank);
    for (auto [index, value, held] :
         llvm::zip_equal(running, sharing.rate, sharing.heldBy)) {
      rate[index] = value;
      heldBy[index] = held;
    }
  }

  double nextMoment() const {
    double step = kInfinity;
    for (unsigned index : latent)
      step = std::min(step, latentUntil[index] - t);
    for (unsigned index : running)
      if (rate[index] > 0)
        step = std::min(step, (1.0 - progress[index]) / rate[index]);
    assert(step < kInfinity && "nothing can happen: the simulation is stuck");
    return step;
  }

  void advance(double step) {
    for (unsigned index : running)
      progress[index] += rate[index] * step;
    t += step;
    // Snap a latency that expires at this moment (to within rounding) to
    // exactly now, so settle() sees it end.
    for (unsigned index : latent)
      if (latentUntil[index] - t <= kTight * t)
        latentUntil[index] = t;
  }

  /// Gives the time the operator holding the device loses in the coming
  /// `step` to the events responsible, by the rules at SimResult::exposed.
  /// Waiting sets the operator's last culprits, which the critical path
  /// follows; being slowed is not waiting, so it leaves them.
  void account(double step) {
    if (turn == operators.size())
      return;
    unsigned op = operators[turn];
    const Activity &activity = timeline.activities[op];
    if (state[op] == State::Pending) {
      llvm::SmallVector<unsigned> culprits;
      for (unsigned input : activity.waitsOn)
        if (!isDone(input))
          culprits.push_back(bottleneck(input));
      assert(!culprits.empty() && "a pending operator holding the device "
                                  "waits on an input");
      for (unsigned culprit : culprits)
        give(op, culprit, step / culprits.size());
      lastCulprits[op] = std::move(culprits);
      return;
    }
    if (state[op] != State::Running)
      return;
    double lost =
        step * (1.0 - rate[op] / rateAlone(activity, timeline.capacity));
    if (lost <= kTight * step)
      return;
    assert(heldBy[op] && "an operator below its alone rate is held by a full "
                         "channel");
    unsigned channel = *heldBy[op];
    llvm::SmallVector<std::pair<unsigned, double>> users;
    double total = 0.0;
    for (unsigned index : running) {
      if (timeline.activities[index].isOperator)
        continue;
      for (const Use &use : timeline.activities[index].uses) {
        if (use.channel != channel)
          continue;
        users.push_back({index, use.weight * rate[index]});
        total += use.weight * rate[index];
      }
    }
    assert(total > 0 && "a channel that slows an operator carries an event");
    for (auto [index, usage] : users)
      give(op, index, lost * usage / total);
  }

  /// The event an operator waiting on `input` really waits on: back through
  /// suppliers while the event is not released, and from an event waiting
  /// for a link to the event holding it (waitingBehind). An event in its
  /// latency or moving bytes is its own bottleneck.
  unsigned bottleneck(unsigned input) const {
    while (true) {
      if (state[input] == State::Pending) {
        const Activity &activity = timeline.activities[input];
        assert((!activity.issueAfter || isDone(*activity.issueAfter)) &&
               "an event's issue point runs before the operators after it");
        // Releases settle before operators wait, so some releaser of a
        // pending event is unfinished.
        if (activity.supplier && !isDone(*activity.supplier)) {
          input = *activity.supplier;
          continue;
        }
        const unsigned *earlier = llvm::find_if(
            activity.follows, [&](unsigned event) { return !isDone(event); });
        assert(earlier != activity.follows.end() &&
               "a pending event waits on its supplier or an event it "
               "follows; its issue point has run");
        input = *earlier;
      } else if (std::optional<unsigned> holder = waitingBehind(input)) {
        input = *holder;
      } else {
        break;
      }
    }
    assert(!timeline.activities[input].isOperator &&
           (state[input] == State::Latent || state[input] == State::Running) &&
           "an operator waits on an event under way");
    return input;
  }

  /// What a released event waits behind, if it waits for a link:
  /// - queued at a full link: that link's holder;
  /// - queued behind an earlier queued event on a link they share: that
  ///   event;
  /// - past its latency but given no rate, as the link that stopped it is
  ///   full: that link's holder.
  /// For a queued event, the event in flight it waits behind at the end of
  /// that chain (queuedBehind, set by noteHolders), so a long queue is not
  /// walked again per operator.
  std::optional<unsigned> waitingBehind(unsigned index) const {
    if (state[index] == State::Queued)
      return queuedBehind[index];
    if (std::optional<unsigned> link = unservedLink(index))
      return linkHolder(*link);
    return std::nullopt;
  }

  /// The link a running event past its latency waits for, if it is given no
  /// rate there: its turn has not come, or the link is full.
  std::optional<unsigned> unservedLink(unsigned index) const {
    if (state[index] == State::Running && rate[index] == 0 && heldBy[index] &&
        timeline.service[*heldBy[index]].link)
      return heldBy[index];
    return std::nullopt;
  }

  /// The event holding `link`: the earliest admitted of those moving bytes
  /// on it, or, if none is, the earliest admitted in flight on it.
  unsigned linkHolder(unsigned link) const {
    std::optional<unsigned> moving, flying;
    auto earlier = [&](std::optional<unsigned> current, unsigned index) {
      return !current || rank[index] < rank[*current];
    };
    for (llvm::ArrayRef<unsigned> list :
         {llvm::ArrayRef(latent), llvm::ArrayRef(running)})
      for (unsigned index : list) {
        if (!llvm::is_contained(links[index], link))
          continue;
        if (earlier(flying, index))
          flying = index;
        if (state[index] == State::Running && rate[index] > 0 &&
            earlier(moving, index))
          moving = index;
      }
    assert(flying && "a link an event waits for has an event in flight");
    return moving ? *moving : *flying;
  }

  /// Records, per event waiting for a link at this moment, what it waits
  /// behind (SimResult::heldBehind) and, for a queued event, the event in
  /// flight at the end of that chain (queuedBehind, for attribution). One pass
  /// over the queue, each link's holder found once.
  void noteHolders() {
    llvm::SmallVector<std::optional<unsigned>> holders(
        timeline.capacity.size());
    auto holderOf = [&](unsigned link) {
      if (!holders[link])
        holders[link] = linkHolder(link);
      return *holders[link];
    };
    for (auto [queued, wait] : llvm::zip_equal(gate.queued(), gate.waits())) {
      unsigned index = queued.activity;
      if (wait.fullLink) {
        result.heldBehind[index] = holderOf(*wait.fullLink);
        queuedBehind[index] = result.heldBehind[index];
      } else {
        assert(wait.earlier && "a queued event waits for a full link or "
                               "behind an earlier one");
        result.heldBehind[index] = wait.earlier;
        queuedBehind[index] = queuedBehind[*wait.earlier];
      }
    }
    for (unsigned index : running)
      if (std::optional<unsigned> link = unservedLink(index))
        result.heldBehind[index] = holderOf(*link);
  }

  void give(unsigned op, unsigned event, double seconds) {
    result.exposed[event] += seconds;
    llvm::SmallVector<Slice> &slices = result.slices[op];
    auto *slice = llvm::find_if(
        slices, [&](const Slice &slice) { return slice.activity == event; });
    if (slice == slices.end())
      slices.push_back({event, seconds});
    else
      slice->seconds += seconds;
  }

  /// The accounting identity: each operator's waiting time plus its running
  /// time beyond its time alone is its delay, and also the sum of its slices.
  void assertAccounting() const {
#ifndef NDEBUG
    double tolerance = 1e-6 * std::max(result.time, 1.0);
    for (unsigned op : operators) {
      double sliced = 0.0;
      for (const Slice &slice : result.slices[op])
        sliced += slice.seconds;
      assert(std::abs(result.delay[op] - sliced) <= tolerance &&
             "an operator's delay is the sum of its slices");
    }
#endif
  }

  /// Marks the critical path back from the last operator: an operator to
  /// the events it last waited on, or to the operator before it if it never
  /// waited; an event to the event it last waited behind for a link, or else
  /// to what released it (releasedBy). An event released at 0 that never
  /// waited starts at 0, so the path ends there.
  void markCriticalPath() {
    if (operators.empty())
      return;
    llvm::SmallVector<unsigned> pendingMarks = {operators.back()};
    while (!pendingMarks.empty()) {
      unsigned index = pendingMarks.pop_back_val();
      if (result.critical[index])
        continue;
      result.critical[index] = true;
      const Activity &activity = timeline.activities[index];
      if (!activity.isOperator) {
        if (result.heldBehind[index])
          pendingMarks.push_back(*result.heldBehind[index]);
        else if (std::optional<unsigned> releaser = releasedBy(activity))
          pendingMarks.push_back(*releaser);
      } else if (!lastCulprits[index].empty()) {
        llvm::append_range(pendingMarks, lastCulprits[index]);
      } else if (previousOperator[index]) {
        pendingMarks.push_back(*previousOperator[index]);
      }
    }
  }

  /// Of an event's supplier, issue point and the events it follows, the one
  /// that finished last, whose finish released it; none for an event
  /// released at 0. Ties go to the supplier, then the issue point.
  std::optional<unsigned> releasedBy(const Activity &activity) const {
    std::optional<unsigned> last;
    auto consider = [&](unsigned releaser) {
      if (!last || result.finish[releaser] > result.finish[*last])
        last = releaser;
    };
    for (std::optional<unsigned> releaser :
         {activity.supplier, activity.issueAfter})
      if (releaser)
        consider(*releaser);
    for (unsigned releaser : activity.follows)
      consider(releaser);
    return last;
  }

  void recordDelays() {
    double previousFinish = 0.0;
    for (unsigned index : operators) {
      double rateValue =
          rateAlone(timeline.activities[index], timeline.capacity);
      double alone = timeline.activities[index].latency +
                     (rateValue == kInfinity ? 0.0 : 1.0 / rateValue);
      result.delay[index] = result.finish[index] - previousFinish - alone;
      previousFinish = result.finish[index];
    }
  }

  const Timeline &timeline;
  SimResult result;
  FlightGate gate;
  llvm::SmallVector<State> state;
  /// Per activity, its place in admission order, which orders service on
  /// links.
  llvm::SmallVector<unsigned> rank;
  unsigned admitted = 0;
  /// Per activity, the links among its channels.
  llvm::SmallVector<llvm::SmallVector<unsigned>> links;
  /// Per queued event, the event in flight its wait comes down to.
  llvm::SmallVector<std::optional<unsigned>> queuedBehind;
  llvm::SmallVector<double> progress, rate, latentUntil;
  /// Per running activity, what stopped its rise (see Sharing).
  llvm::SmallVector<std::optional<unsigned>> heldBy;
  /// Per operator, the events it waited on at its last moment of waiting.
  llvm::SmallVector<llvm::SmallVector<unsigned>> lastCulprits;
  llvm::SmallVector<std::optional<unsigned>> previousOperator;
  llvm::SmallVector<unsigned> operators;
  llvm::SmallVector<unsigned> pending, latent, running;
  size_t doneCount = 0;
  /// The operator (by position in `operators`) that holds the device.
  size_t turn = 0;
  double t = 0.0;
};

} // namespace

FlightGate::FlightGate(llvm::ArrayRef<std::optional<unsigned>> limits)
    : limits(limits), flying(limits.size(), 0) {}

void FlightGate::release(unsigned activity, double time,
                         llvm::ArrayRef<unsigned> links, bool late) {
  Queued entry{activity, time, late, llvm::SmallVector<unsigned>(links)};
  auto *position =
      llvm::upper_bound(queue, entry, [](const Queued &lhs, const Queued &rhs) {
        return std::tie(lhs.released, lhs.late, lhs.activity) <
               std::tie(rhs.released, rhs.late, rhs.activity);
      });
  queue.insert(position, std::move(entry));
}

bool FlightGate::isFull(unsigned link) const {
  return limits[link] && flying[link] >= *limits[link];
}

llvm::SmallVector<unsigned> FlightGate::admit() {
  llvm::SmallVector<unsigned> admitted;
  llvm::SmallVector<bool> blocked(limits.size(), false);
  llvm::erase_if(queue, [&](const Queued &entry) {
    if (llvm::any_of(entry.links, [&](unsigned link) {
          return blocked[link] || isFull(link);
        })) {
      for (unsigned link : entry.links)
        blocked[link] = true;
      return false;
    }
    for (unsigned link : entry.links)
      ++flying[link];
    admitted.push_back(entry.activity);
    return true;
  });
  return admitted;
}

void FlightGate::leave(llvm::ArrayRef<unsigned> links) {
  for (unsigned link : links) {
    assert(flying[link] > 0 && "an event leaves a link it was admitted to");
    --flying[link];
  }
}

llvm::SmallVector<FlightGate::Wait> FlightGate::waits() const {
  llvm::SmallVector<Wait> result;
  // Per link, the queue position of the last entry on it so far.
  llvm::SmallVector<std::optional<size_t>> last(limits.size());
  for (auto [position, entry] : llvm::enumerate(queue)) {
    Wait &wait = result.emplace_back();
    const unsigned *full =
        llvm::find_if(entry.links, [&](unsigned link) { return isFull(link); });
    if (full != entry.links.end()) {
      wait.fullLink = *full;
    } else {
      // The latest queued of those ahead on its links admits last, so it is
      // what this entry really waits for, whatever the order of its links.
      std::optional<size_t> latest;
      for (unsigned link : entry.links)
        if (last[link] && (!latest || *last[link] > *latest))
          latest = last[link];
      if (latest)
        wait.earlier = queue[*latest].activity;
    }
    for (unsigned link : entry.links)
      last[link] = position;
  }
  return result;
}

SimResult simulate(const Timeline &timeline, unsigned momentsPerActivity) {
  return Simulation(timeline).run(momentsPerActivity);
}

} // namespace mlir::enzyme::distributed::lns
