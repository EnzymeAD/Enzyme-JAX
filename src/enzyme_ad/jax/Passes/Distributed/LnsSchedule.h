#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSCHEDULE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSCHEDULE_H

// A greedy schedule of a rollout's kernels and collectives: the order one
// device runs its kernel events in, and the kernel each held collective chain
// is issued after. It is decided inside the critical-path model's loop
// (criticalPathModel with a ModelDispatch, LnsRollout.h), so its decisions see
// links queue under the in-flight rule, and the rollout then times the list
// rebuilt in that order (scheduledList) once.
//
// Rules
// - R1, kernels: list order, except that when the next kernel in list order
//   waits on communication, the device runs the first ready kernel among the
//   next `window` in list order instead, a direct consumer of the kernel it
//   just ran first. This is Graham's list scheduling, with the consumer
//   tie-break as a cluster edge keeping producer-consumer pairs adjacent.
// - R2, memory, given each event's tile: a kernel run in another's place
//   must keep the bytes held (heldPeak's model) within the budget, the larger
//   of the capacity and list order's peak, so a schedule overflows no more
//   than list order in the common case; nothing guarantees it. Once more than
//   half the budget is held, the kernels that could run rank by the bytes
//   they free less those they define (integrated prepass scheduling).
// - R3, collectives: a chain is issued when its supplier finishes, as in list
//   order, except that a chain whose static slack is at least `holdMargin`
//   of its time alone is held while a chain whose slack is less than that
//   full time needs one of its links sooner than it could finish
//   (backfilling). A held chain is re-examined at each kernel finish and
//   issued once nothing needs its links before it would finish, once its
//   slack is down to `holdMargin` of its time, or once it has been held for
//   its hold allowance. A hold thus starts at the same margin at which it
//   ends.
// - R4, urgency feedback (squeaky wheel optimization): after a pass, each
//   stretch of device idle time is traced from the kernel that ends it back
//   through the collectives it waited on, their suppliers and whatever they
//   waited behind for a link. Idle time traced to a chain that was held is
//   that chain's bite. A chain that bit may next be held for half as long as
//   it was; a hold ends only at a kernel finish and may overrun its
//   allowance, and the overrun comes off the next allowance too. The pass is
//   run again until a pass's bites sum under `biteStop` of its model time or
//   `feedbackPasses` more passes have run; entering the last, a chain that
//   still bites is not held at all. Allowances only shrink, so a chain's
//   fixed point is list-order behaviour.
// - The schedule is the fastest pass by the model, which need not be the
//   last: a bite says a hold cost some kernel time, not that it lost overall.
//   Of passes tied, the later is taken, as it holds less.
//
// Forecasts. R3 reads a static clock: the work left in list order before a
// position, from prefix sums of kernel time. A chain's time alone is the sum
// of its events' times alone, and it is taken to hold all its links for that
// time. Feedback corrects what these forecasts get wrong.

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SectionSchedule.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <utility>

namespace mlir::enzyme::distributed::lns {

struct ScheduleOptions {
  // R1: how many list positions past the waiting kernel a kernel run in its
  // place may come from.
  unsigned window = 16;
  // R3: the share of its time alone that a chain's slack must reach for a
  // hold to start; a held chain is issued once its slack falls to it.
  double holdMargin = 0.5;
  // R4: the most passes after the first, and the share of a pass's model time
  // under which its bites end feedback.
  unsigned feedbackPasses = 3;
  double biteStop = 0.001;
  // R1's wait threshold, for measurement: a kernel runs in another's place
  // only when that one's wait, as far as it can be told then, is at least
  // this share of the kernel's time. 0 for none.
  double fillThreshold = 0;
  // R2: per event, its tile in bytes (EventMemory::outputBytes), and the
  // bytes the device has for tiles: its capacity less what every point holds
  // (main's arguments), as heldPeak counts neither. Without tiles, nothing
  // holds a kernel back.
  llvm::ArrayRef<double> tileBytes;
  std::optional<double> capacity;
  // Per event, its segment (scheduleGrouping); empty when all events are in
  // one.
  // A segment's kernels lie between the same two call borders, so no kernel
  // runs in the place of a kernel of another segment, a chain is held only
  // when its readers are in its segment, and it is issued only after a kernel
  // of it: nothing the schedule decides crosses a call.
  llvm::ArrayRef<unsigned> segments;
  // Per event, the step it is part of (Event::step); empty when each event
  // is its own. A step's kernel events become one kernel op in the IR, at the
  // place of the first of them to run, so:
  // - a kernel event runs in another's place only once every input its step
  //   reads from outside has finished, its own communication counting
  //   through the events outside the step that supply and issue it;
  // - a step started out of order fills waits only with its own events
  //   until it ends;
  // - a held chain is never issued after an event of a step that reads it.
  llvm::ArrayRef<unsigned> steps;
};

// A chain R3 held, by its head (the event whose supplier is a kernel event or
// none).
struct ScheduleHold {
  unsigned head;
  // The kernel event it was issued after, if not its supplier: none when it
  // was issued at time 0 or as its supplier finished.
  std::optional<unsigned> issueAfter;
  // Nanoseconds it was held, by the model.
  double held;
};

// One model pass of the schedule.
struct SchedulePass {
  double modelTime;
  // The hold allowances the pass ran under, by head, rising; a chain not
  // listed may be held without limit.
  llvm::SmallVector<std::pair<unsigned, double>> allowances;
  // The chains held in the pass for some time, heads rising.
  llvm::SmallVector<ScheduleHold> holds;
  // The chains whose holds bit, by head, rising, with the idle nanoseconds
  // traced to each.
  llvm::SmallVector<std::pair<unsigned, double>> bites;
};

struct Schedule {
  // The decisions of pass `chosen`: the kernel events in the order the device
  // runs them, and the chains held for some time, heads rising.
  llvm::SmallVector<unsigned> order;
  llvm::SmallVector<ScheduleHold> holds;
  unsigned chosen = 0;
  llvm::SmallVector<SchedulePass> passes;
};

// The schedule of the feasible `events` on `machine`: the decisions of the
// pass of least model time, the latest of those tied. No pass falls back to
// list order.
Schedule schedule(const EventList &events, const Machine &machine,
                  const ScheduleOptions &options = {});

// `events` in `schedule`'s order, and per event of it, its index in
// `events`. The kernel events follow the schedule's order. Each chain follows
// the kernel event it is released after: its hold's issue point, which
// becomes its head's CommEvent::issueAfter, else the later to run of its
// supplier and the issue point it already had. Those held come after the
// others there, and a chain with none of these comes first. A chain's events
// keep their order, and only its head may have an issue point.
struct ScheduledList {
  EventList events;
  llvm::SmallVector<unsigned> original;
};
ScheduledList scheduledList(const EventList &events, const Schedule &schedule);

// How far a kernel order departs from list order.
struct OrderMoves {
  // Positions holding another kernel than in list order, and the largest
  // distance a kernel moved.
  unsigned moved = 0;
  unsigned largestMove = 0;
  // Producer-consumer pairs adjacent in list order, and those of them no
  // longer adjacent in `order`.
  unsigned pairs = 0;
  unsigned pairsBroken = 0;
};
OrderMoves orderMoves(const EventList &events, llvm::ArrayRef<unsigned> order);

// Per event of `events`, bound from `order`, its segment and its step
// (ScheduleOptions::segments and ::steps). A segment's events lie between
// the same two borders: every DistributedCallOp is one where it opens and
// one where it returns, also one whose callee runs no kernel, and so is a
// kernel step with no kernel event (a unit of relayouts alone, or of none),
// which the IR keeps in its place.
struct ScheduleGrouping {
  llvm::SmallVector<unsigned> segments;
  llvm::SmallVector<unsigned> steps;
};
ScheduleGrouping scheduleGrouping(const ProgramOrder &order,
                                  const EventList &events);

// The order `schedule` of `events`, bound from `order`, gives each function
// body, to write into the IR (applyBodyOrder). A body has one order, so a
// callee called more than once takes its first call instance's; a body whose
// instances hold their collectives differently keeps list order and is left
// out. A unit's kernel takes the place of its first event.
std::vector<BodyOrder> bodyOrders(const ProgramOrder &order,
                                  const EventList &events,
                                  const Schedule &schedule);

// The most bytes held while one kernel event of `events` runs, in list order,
// beyond what every point holds (main's arguments). `outputBytes` gives each
// event's tile (EventMemory::outputBytes):
// - a kernel event's tile is held from it through its last kernel reader,
//   direct or through a chain of communication events;
// - a communication event read by a kernel event holds its tile from the
//   first kernel event after it through its last kernel reader; one read
//   only by the next step of its chain holds nothing of its own.
double heldPeak(const EventList &events, llvm::ArrayRef<double> outputBytes);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSCHEDULE_H
