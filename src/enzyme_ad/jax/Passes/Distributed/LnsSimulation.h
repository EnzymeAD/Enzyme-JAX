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
//   background: an event is released once its supplier and its issue point
//   (an operator it is held behind, if any) have finished, or at time 0 if it
//   has neither. Once admitted (below) it starts: it waits out its latency
//   using nothing, then moves its bytes.
// - The in-flight rule, on links (channels marked as such, one per physical
//   axis in the rollout):
//   - a link holds at most its count of events in flight (admitted and not
//     finished), and an event holds a place on every link it uses;
//   - released events are admitted in release order, ties by activity order,
//     and none passes an earlier released event that still waits for a link
//     they share;
//   - a link serves the events past their latency in admission order: the
//     earliest admitted takes what it can of the link, the next what is left,
//     and so on. A backend that keeps N collectives in flight thus pipelines
//     up to N - 1 latencies under the transfer it is serving, while a stream
//     of chunks still arrives in order.
// - Sharing: the running activities' rates rise together, each at one byte per
//   ns of its main channel, until its own cap or a full channel stops it; the
//   rest go on. On a link only the earliest admitted of the events still
//   rising there rises. On any other channel (memory) this splits the channel
//   equally, and what one user cannot take goes to the others. Hence memory
//   is shared among events on different links but taken in turn among events
//   on one link: those form one stream, and a later one advances only on what
//   the earlier ones leave.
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

#include "llvm/ADT/ArrayRef.h"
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
  /// The activity an event waits on before it starts. An event with no
  /// supplier, issue point or event it follows is released at 0.
  std::optional<unsigned> supplier;
  /// The event's issue point: an operator it is also held behind, so it is
  /// released only once both have finished. It comes before the event in
  /// statement order, as a supplier does.
  std::optional<unsigned> issueAfter;
  /// Earlier events it goes after: it is released only once they have
  /// finished too (CommEvent::previousChunks).
  llvm::SmallVector<unsigned, 1> follows;
};

/// How a channel serves the activities using it.
struct Service {
  /// Whether the channel is a link under the in-flight rule. Only events use
  /// links. Every other channel is shared.
  bool link = false;
  /// For a link, the most events in flight on it; none for no limit.
  std::optional<unsigned> inFlight;
};

/// Activities refer to each other by index. A supplier, an issue point, the
/// event an event follows and everything an operator waits on come before it
/// in `activities`.
struct Timeline {
  /// Bytes per ns, per channel.
  llvm::SmallVector<double> capacity;
  /// Per channel.
  llvm::SmallVector<Service> service;
  llvm::SmallVector<Activity> activities;
};

/// The admission half of the in-flight rule, shared by the simulation and the
/// rollout's critical-path model: per link a count of events in flight, and a
/// queue of released events not yet admitted.
class FlightGate {
public:
  /// `limits` per channel: the most events in flight on it, none for no
  /// limit. Only the channels named as links at release are counted.
  explicit FlightGate(llvm::ArrayRef<std::optional<unsigned>> limits);

  /// Queues `activity`, released at `time`, which needs a place on each of
  /// `links` (channel indices). A `late` activity queues after those released
  /// at the same time that are not.
  void release(unsigned activity, double time, llvm::ArrayRef<unsigned> links,
               bool late = false);

  /// Admits the queued activities that can go now, in release order (ties by
  /// lateness, then activity): one goes when each of its links has a free place
  /// and no activity queued before it still waits for one of them. Returns them
  /// in admission order.
  llvm::SmallVector<unsigned> admit();

  /// Frees the places of a finished activity on `links`.
  void leave(llvm::ArrayRef<unsigned> links);

  /// Whether `link` has no free place.
  bool isFull(unsigned link) const;

  struct Queued {
    unsigned activity;
    double released;
    bool late;
    llvm::SmallVector<unsigned> links;
  };

  /// The queued activities in release order.
  llvm::ArrayRef<Queued> queued() const { return queue; }

  /// What a queued activity waits for: a full link, or else the activity
  /// queued before it that holds it back on a link they share.
  struct Wait {
    std::optional<unsigned> fullLink;
    std::optional<unsigned> earlier;
  };

  /// Per queued activity, in release order, what it waits for. `earlier` is
  /// the latest queued of the activities ahead of it on any of its links.
  /// One pass over the queue.
  llvm::SmallVector<Wait> waits() const;

private:
  llvm::SmallVector<std::optional<unsigned>> limits;
  llvm::SmallVector<unsigned> flying;
  llvm::SmallVector<Queued> queue;
};

/// Part of an operator's lost time given to one event.
struct Slice {
  unsigned activity;
  double seconds;
};

struct SimResult {
  /// When the last activity finished.
  double time = 0.0;
  /// Per activity. An event starts when it is admitted, which may be after
  /// its release.
  llvm::SmallVector<double> start, finish;
  /// Per activity, for operators only (0 for events): the operator's finish,
  /// less the previous operator's finish (0 for the first), less its time
  /// alone, i.e. what sharing and waiting cost it.
  llvm::SmallVector<double> delay;
  /// Per activity, the operators' lost time given to it (0 for operators).
  /// Lost time goes, at each moment:
  /// - while the operator waits on inputs, equally to each input not done,
  ///   each followed to the event it really waits on: from an event not yet
  ///   released back to its supplier (its issue point, an earlier operator,
  ///   has finished), and from an event queued for a place,
  ///   or past its latency but not served, to the event holding the link it
  ///   waits for;
  /// - while a full channel holds it below its alone rate, to the running
  ///   events on that channel, in proportion to their bytes per ns on it.
  llvm::SmallVector<double> exposed;
  /// Per activity, its lost time by event, one slice per event in rising
  /// activity order (empty for events).
  llvm::SmallVector<llvm::SmallVector<Slice>> slices;
  /// Per activity, whether it is on the critical path: from the last
  /// operator back through the events each operator last waited on (or the
  /// operator before it, if it never waited), and from each event to the
  /// event it last waited behind for a link, or else to whichever of its
  /// supplier and issue point released it (the later to finish).
  llvm::SmallVector<bool> critical;
  /// Per activity, the event it last waited behind for a link, the critical
  /// path's hold edge: for an event queued at a full link, that link's holder;
  /// for one queued behind an earlier queued event, that event; for one past
  /// its latency but given no rate, the holder of the link that stopped it.
  /// None for operators and for events that never waited for a link.
  llvm::SmallVector<std::optional<unsigned>> heldBehind;
  /// Set when the guard stops the simulation; the times are then meaningless.
  std::optional<std::string> failure;
  /// With `failure`, the position among the operators of the one holding the
  /// device, or the operator count once all have finished.
  size_t failedTurn = 0;
};

/// The activity's rate when it runs with nothing else on its channels.
double rateAlone(const Activity &activity, llvm::ArrayRef<double> capacity);

/// The running activities' rates and, per activity, the channel that stopped
/// its rise: for an event still waiting for its turn on a link, that link;
/// else the first full channel among its uses; none when its cap did.
struct Sharing {
  llvm::SmallVector<double> rate;
  llvm::SmallVector<std::optional<unsigned>> heldBy;
};

/// Rates of the `running` activities under the sharing rule, in the order of
/// `running`; `rank` gives each activity's admission order, by activity index.
/// Every activity still rising gains rate at one byte per ns of its main
/// channel (an activity without channels rises straight to its cap), except
/// that on a link only the one of lowest rank among those still rising there
/// rises. Each round rises until the first activity reaches its cap or the
/// first channel fills; the activities that this stops keep their rate, and
/// the rest rise in the next round. A full link stops every event on it,
/// including those still waiting for their turn there.
Sharing shareRates(const Timeline &timeline, llvm::ArrayRef<unsigned> running,
                   llvm::ArrayRef<unsigned> rank);

/// Times every activity of `timeline`. Fails once `momentsPerActivity` times
/// the activity count of moments are used up.
SimResult simulate(const Timeline &timeline,
                   unsigned momentsPerActivity = kDefaultMomentsPerActivity);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYMEXLA_PASSES_DISTRIBUTED_LNSSIMULATION_H
