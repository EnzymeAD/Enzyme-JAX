//===- LnsSimulation.h - Fluid simulation of one device's timeline --------===//
//
// The fluid core of the plan search's rollout: one device's operators and
// communication events, as activities that share channels (links, memory),
// timed by an event-driven simulation. Every device does the same thing, so
// one device stands for all.
//
// - An activity's progress runs from 0 to 1 at a rate in activities per ns.
//   Rates are constant between two moments (an activity starting, finishing or
//   ending its latency) and are worked out afresh at each moment.
// - Operators run one at a time in timeline order; an operator starts once the
//   one before it and everything it waits on have finished. Events run in the
//   background: an event starts when its supplier has finished, or at time 0
//   if it has none, waits out its latency using nothing, then moves its bytes.
// - Sharing: the running activities' rates rise together, each at one byte per
//   ns of its main channel, until its own cap or a full channel stops it; the
//   rest go on. With nothing else limiting them this splits a channel equally,
//   and what one user cannot take goes to the others.
// - Attribution: the operator holding the device loses time while it waits on
//   an input or runs below its alone rate. Each slice of that lost time goes
//   to the events responsible at that moment (see SimResult), so an
//   operator's delay is the sum of its slices. Events running on after the
//   last operator has finished lose no operator's time, so that tail of the
//   total time is not attributed.
//
// Plain C++ over LLVM ADT, with no MLIR, so it is tested on synthetic
// timelines through `distributed-test-lns-simulation`.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES_DISTRIBUTED_LNSSIMULATION_H
#define ENZYMEXLA_PASSES_DISTRIBUTED_LNSSIMULATION_H

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed::lns {

/// Relative tolerance for "finished" and "channel full".
inline constexpr double kTight = 1e-12;

/// A simulation takes a few moments per activity; far beyond that it is
/// creeping forward without getting anywhere, which is an engine fault.
inline constexpr unsigned kDefaultMomentsPerActivity = 2000;

/// One channel an activity uses, and the bytes it moves over it per whole
/// activity.
struct Use {
  unsigned channel;
  double weight;
};

struct Activity {
  bool isOperator = false;
  /// Nanoseconds spent before any channel is used.
  double latency = 0.0;
  /// The activity's own rate limit in activities per ns: 1 / seconds for an
  /// operator, infinite when only channels limit it.
  double cap = std::numeric_limits<double>::infinity();
  /// uses[0] is the main channel, the one the rate rises along while sharing.
  llvm::SmallVector<Use> uses;
  /// Activities an operator waits on before it starts (its inputs).
  llvm::SmallVector<unsigned> waitsOn;
  /// The activity an event waits on before it starts; none releases it at 0.
  std::optional<unsigned> supplier;
};

/// Activities refer to each other by index. A supplier and everything an
/// operator waits on come before it in `activities`.
struct Timeline {
  /// Bytes per ns, per channel.
  llvm::SmallVector<double> capacity;
  llvm::SmallVector<Activity> activities;
};

/// Part of an operator's lost time given to one event.
struct Slice {
  unsigned activity;
  double seconds;
};

struct SimResult {
  /// When the last activity finished.
  double time = 0.0;
  /// Per activity.
  llvm::SmallVector<double> start, finish;
  /// Per activity, for operators only (0 for events): the operator's finish,
  /// less the previous operator's finish (0 for the first), less its time
  /// alone, i.e. what sharing and waiting cost it.
  llvm::SmallVector<double> delay;
  /// Per activity, the operators' lost time given to it (0 for operators).
  /// Lost time goes, at each moment:
  /// - while the operator waits on inputs, equally to each input not done,
  ///   each followed back through suppliers that have not started to the
  ///   event it really waits on;
  /// - while a full channel holds it below its alone rate, to the running
  ///   events on that channel, in proportion to their bytes per ns on it.
  llvm::SmallVector<double> exposed;
  /// Per activity, its lost time by event, one slice per event in rising
  /// activity order (empty for events).
  llvm::SmallVector<llvm::SmallVector<Slice>> slices;
  /// Per activity, whether it is on the critical path: from the last
  /// operator back through the events each operator last waited on (or the
  /// operator before it, if it never waited) and from each event to its
  /// supplier.
  llvm::SmallVector<bool> critical;
  /// Set when the guard stops the simulation; the times are then meaningless.
  std::optional<std::string> failure;
  /// With `failure`, the position among the operators of the one holding the
  /// device, or the operator count once all have finished.
  size_t failedTurn = 0;
};

/// Times every activity of `timeline`. Fails once `momentsPerActivity` times
/// the activity count of moments are used up.
SimResult simulate(const Timeline &timeline,
                   unsigned momentsPerActivity = kDefaultMomentsPerActivity);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYMEXLA_PASSES_DISTRIBUTED_LNSSIMULATION_H
