//===- LnsSimulation.cpp - Fluid simulation of one device's timeline ------===//

#include "src/enzyme_ad/jax/Passes/Distributed/LnsSimulation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

enum class State { Pending, Latent, Running, Done };

/// An activity that neither its cap nor any channel limits takes no time once
/// its latency is over.
bool isFree(const Activity &activity) {
  return activity.uses.empty() && activity.cap == kInfinity;
}

/// The activity's rate when it runs with nothing else on its channels.
double rateAlone(const Activity &activity, llvm::ArrayRef<double> capacity) {
  double rate = activity.cap;
  for (const Use &use : activity.uses)
    rate = std::min(rate, capacity[use.channel] / use.weight);
  return rate;
}

/// Rates of the `running` activities under the sharing rule. Every activity
/// still rising gains rate at one byte per ns of its main channel (an activity
/// without channels rises straight to its cap). Each round rises until the
/// first activity reaches its cap or the first channel fills; the activities
/// that this stops keep their rate, and the rest rise in the next round.
llvm::SmallVector<double> shareRates(const Timeline &timeline,
                                     llvm::ArrayRef<unsigned> running) {
  llvm::SmallVector<double> rate(running.size(), 0.0);
  llvm::SmallVector<double> load(timeline.capacity.size(), 0.0);
  llvm::SmallVector<double> speed(running.size());
  for (auto [slot, index] : llvm::enumerate(running)) {
    const Activity &activity = timeline.activities[index];
    speed[slot] = activity.uses.empty() ? activity.cap
                                        : 1.0 / activity.uses.front().weight;
  }
  llvm::SmallVector<bool> moving(running.size(), true);
  while (llvm::is_contained(moving, true)) {
    llvm::SmallVector<double> growth(timeline.capacity.size(), 0.0);
    double step = kInfinity;
    for (auto [slot, index] : llvm::enumerate(running)) {
      if (!moving[slot])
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

    for (auto [slot, isMoving] : llvm::enumerate(moving))
      if (isMoving)
        rate[slot] += speed[slot] * step;
    for (auto [channel, channelGrowth] : llvm::enumerate(growth))
      load[channel] += channelGrowth * step;
    auto isFull = [&](const Use &use) {
      return load[use.channel] >=
             timeline.capacity[use.channel] * (1.0 - kTight);
    };
    for (auto [slot, index] : llvm::enumerate(running)) {
      const Activity &activity = timeline.activities[index];
      if (moving[slot] && (rate[slot] >= activity.cap * (1.0 - kTight) ||
                           llvm::any_of(activity.uses, isFull)))
        moving[slot] = false;
    }
  }
  return rate;
}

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
/// current time (latencies ending, activities finishing, activities whose
/// gates have opened starting), allocates rates, and advances to the next
/// moment: the earliest latency expiry or finish under those rates.
class Simulation {
public:
  explicit Simulation(const Timeline &timeline) : timeline(timeline) {
    size_t count = timeline.activities.size();
    state.assign(count, State::Pending);
    progress.assign(count, 0.0);
    rate.assign(count, 0.0);
    latentUntil.assign(count, 0.0);
    result.start.assign(count, 0.0);
    result.finish.assign(count, 0.0);
    result.delay.assign(count, 0.0);
    for (auto [index, activity] : llvm::enumerate(timeline.activities)) {
      if (activity.isOperator)
        operators.push_back(index);
      else
        pending.push_back(index);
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
      advance(nextMoment());
    }
    result.time = t;
    recordDelays();
    return result;
  }

private:
  bool isDone(unsigned index) const { return state[index] == State::Done; }

  void finish(unsigned index) {
    state[index] = State::Done;
    progress[index] = 1.0;
    rate[index] = 0.0;
    result.finish[index] = t;
    ++doneCount;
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
  void settle() {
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
             std::optional<unsigned> supplier =
                 timeline.activities[index].supplier;
             return !supplier || isDone(*supplier);
           })) {
        start(index);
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
    llvm::SmallVector<double> rates = shareRates(timeline, running);
    for (auto [index, value] : llvm::zip_equal(running, rates))
      rate[index] = value;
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
  llvm::SmallVector<State> state;
  llvm::SmallVector<double> progress, rate, latentUntil;
  llvm::SmallVector<unsigned> operators;
  llvm::SmallVector<unsigned> pending, latent, running;
  size_t doneCount = 0;
  /// The operator (by position in `operators`) that holds the device.
  size_t turn = 0;
  double t = 0.0;
};

} // namespace

SimResult simulate(const Timeline &timeline, unsigned momentsPerActivity) {
  return Simulation(timeline).run(momentsPerActivity);
}

} // namespace mlir::enzyme::distributed::lns
