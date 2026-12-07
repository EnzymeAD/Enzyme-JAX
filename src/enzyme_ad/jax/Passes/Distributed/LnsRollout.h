#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSimulation.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

// What a bound plan costs when one device runs its events: the plan search's
// rollout, which times the events of lns::boundEvents with the fluid
// simulation of LnsSimulation.h, so communication overlaps compute and
// contends for links and memory.
namespace mlir::enzyme::distributed::lns {

// A kernel event as it ran. Times are nanoseconds.
struct OpRecord {
  // Its index in the EventList.
  unsigned event;
  double start;
  double finish;
  // Its time alone: the kernel event's seconds.
  double alone;
  // Its finish, less the previous kernel event's finish, less its time alone:
  // what waiting on communication and sharing memory cost it.
  double delay;
  // The delay by the communication event responsible (an EventList index),
  // rising by event; the seconds sum to `delay` (see SimResult::slices).
  llvm::SmallVector<Slice> slices;
};

// A communication event as it ran. Times are nanoseconds.
struct EventRecord {
  // Its index in the EventList.
  unsigned event;
  double start;
  double finish;
  // The kernel events' delay given to it (see SimResult::exposed).
  double exposed;
  // The event (an EventList index) it last waited behind for a link, if it
  // ever waited for one (see SimResult::heldBehind).
  std::optional<unsigned> heldBehind;
};

// The outcome of a rollout: total time plus a record per event.
struct CostRecord {
  // Nanoseconds until every event has finished. Infinity for an infeasible
  // plan.
  double time = 0;
  // Bytes beyond the device's capacity. UINT64_MAX for an infeasible plan, so
  // `better` (overflow, then rankTime) ranks it after every feasible one. A
  // rollout leaves a feasible record at 0; under a memory capacity the plan
  // search sets the plan's memory overflow (LnsMemory.h).
  uint64_t overflow = 0;
  // In event order. No inline elements, so that WalkTrial and the search's
  // entries stay within SmallVector's default inline size.
  llvm::SmallVector<OpRecord, 0> ops;
  llvm::SmallVector<EventRecord, 0> events;
  // The events on the rollout's critical path (SimResult::critical), rising.
  llvm::SmallVector<unsigned, 0> criticalPath;
  // Set, with no records, when the plan can't run: the events' reason.
  std::optional<std::string> infeasible;
  // The chunk runs the plan is estimated with, if any (chunkedRollout,
  // ChunkModel.h). The records above are of the plan without them.
  llvm::SmallVector<ChunkRun, 0> runs;
  // The simulated time of the plan without runs: `time` itself, unless
  // `runs` hold, when `time` is the estimate with them.
  double plainTime = 0;
  // T_opt, the time its stalls' credits give the plan (creditedRollout,
  // ChunkModel.h); a rollout sets it to `time`.
  double creditedTime = 0;
  // Whether `time` and `runs` were refined: an estimate with runs (T_est),
  // or a judged time.
  bool refined = false;

  // What the plan ranks by: its refined time, else its credited time.
  double rankTime() const { return refined ? time : creditedTime; }
};

// Less overflow first, then less rankTime.
bool better(const CostRecord &a, const CostRecord &b);

// Simulates `events` on `machine`. Each kernel event is an operator running at
// most at 1 / seconds, with its memory traffic on the memory channel; each
// communication event, once admitted under its axes' in-flight counts
// (Machine::inFlight), waits out its latency, then moves its volumes over its
// axes' links and its memory traffic over memory. An infeasible list gives an
// infeasible record without simulating.
//
// Fails, with an error from `emitError`, when the simulation's guard stops it.
// Such a failure indicates a fault in the simulation and says nothing about
// the plan's quality.
FailureOr<CostRecord>
rollout(const EventList &events, const Machine &machine,
        function_ref<InFlightDiagnostic()> emitError,
        unsigned momentsPerActivity = kDefaultMomentsPerActivity);

// The critical-path model of a bound plan, a cheap stand-in for the rollout
// when comparing bindings: its events timed alone, except that links take
// communication events in turn under the in-flight rule. Times are
// nanoseconds.
struct ModelRecord {
  // The latest finish. Infinity for an infeasible list.
  double time = 0;
  // Per event, in event order; empty for an infeasible list. A kernel event
  // starts when it runs and a communication event when it is admitted.
  llvm::SmallVector<double> start, finish;
  // The events on the critical path, rising.
  llvm::SmallVector<unsigned> critical;
};

// Times `events` with the rollout's ordering rules and its in-flight rule,
// each event taking its time alone (aloneSeconds) once it runs:
//  - a kernel event starts once the kernel event before it and every event it
//    reads have finished;
//  - a communication event is released once its supplier, its issue point
//    (CommEvent::issueAfter) and its previous chunks
//    (CommEvent::previousChunks) have finished, or at 0 if it has none of
//    them, and admitted as in the rollout (FlightGate). Past its latency it
//    moves only while it holds every link it uses: at each moment, in admission
//    order, an event past its latency takes its links if none is taken yet.
// Against the rollout:
//  - the model equals it wherever memory never fills while activities share
//    it and no event moves on several links, since there the rollout's links,
//    too, serve one event at a time;
//  - an event on several links may take what another leaves of a link in the
//    rollout but waits here, so there the model can be above the rollout.
//
// The critical path steps back from every event finishing at the time, within
// a tolerance of 1e-9 of the time:
//  - from a kernel event to the kernel before it and to each input that
//    finished at its start, unless it started at 0;
//  - from a communication event to the event it last waited behind for a
//    link, if it ever waited, else to what released it: its supplier, or its
//    issue point if that finished later.
ModelRecord criticalPathModel(const EventList &events, const Machine &machine);

// Adjustments to criticalPathModel's times, per event of the list it times.
// An empty array leaves every event as it is.
struct ModelPace {
  // A factor on each event's time alone: a kernel event's seconds, or a
  // communication event's transfer past its latency.
  llvm::ArrayRef<double> stretch;
  // The memory bytes of each kernel event held to the memory floor, 0 for
  // none. While such a kernel runs, it takes what the memory channel leaves
  // of the traffic of the moving events that `drawsMemory` marks, at most
  // its rate alone, so it takes max(seconds, (bytes + f V) / M) when that
  // traffic, V bytes moved, is steady while it runs.
  llvm::ArrayRef<double> floorBytes;
  // Per event, whether its traffic counts against floored kernels while it
  // moves: eventMemoryFactor times its largest volume, at its pace.
  llvm::ArrayRef<bool> drawsMemory;
  // Input edges a kernel event may start ahead of: `reader` may start up to
  // `seconds` before its input `input` finishes, never before the kernel
  // before it or its other inputs finish, and it finishes no earlier than
  // `input`. Of several leads on one edge, the largest holds. The early start
  // fills device time that sat idle, so leads are taken only in list order:
  // without a dispatch, spans or floored kernels. The critical path steps
  // back from a led kernel to its led input as to any other.
  struct Lead {
    unsigned reader;
    unsigned input;
    double seconds;
  };
  llvm::ArrayRef<Lead> leads;
};

// What a ModelDispatch sees of criticalPathModel's timing. Per event, in
// event order.
struct ModelState {
  double now;
  // Whether it has finished, and when.
  llvm::ArrayRef<bool> done;
  llvm::ArrayRef<double> finish;
  // For a communication event: when it was released, whether it has been
  // admitted, when its latency ends once it is, and the nanoseconds of
  // transfer it has left.
  llvm::ArrayRef<double> released;
  llvm::ArrayRef<bool> admitted;
  llvm::ArrayRef<double> latencyEnd;
  llvm::ArrayRef<double> left;
};

// The decisions a schedule makes while criticalPathModel times it (the
// rollout's scheduler, LnsSchedule.h). Without one, the device runs the
// kernel events in list order, and each communication event is released once
// its supplier and its issue point have finished.
class ModelDispatch {
public:
  virtual ~ModelDispatch() = default;
  // The kernel event to start now that the device is free, or none to leave
  // it idle. Every event it reads has finished.
  virtual std::optional<unsigned> nextKernel(const ModelState &state) = 0;
  // Kernel event `kernel` starts now, after the device sat idle since
  // `idleSince`.
  virtual void startAfterIdle(unsigned kernel, double idleSince,
                              const ModelState &state) = 0;
  // Whether to hold communication event `event`, due for release now. A held
  // event is released when `issue` hands it back.
  virtual bool hold(unsigned event, const ModelState &state) = 0;
  // Appends the held events to release now: at time 0, with no `finished`,
  // and after each kernel event finishes. With `stuck`, nothing else can
  // happen, and at least one must go. Those released go after any event
  // released at the same moment.
  virtual void issue(std::optional<unsigned> finished, bool stuck,
                     const ModelState &state,
                     llvm::SmallVectorImpl<unsigned> &issued) = 0;
  // Communication event `event` waits for a link for the first time, behind
  // `holder` (the event the critical path follows from it), with `inFlight`
  // the events in flight on its links.
  virtual void firstWait(unsigned event, unsigned holder,
                         llvm::ArrayRef<unsigned> inFlight,
                         const ModelState &state) = 0;
};

// A stretch of a model's timing during which the same kernel event runs and
// the same communication events move, all at constant pace.
struct ModelSpan {
  double begin, end;
  std::optional<unsigned> kernel;
  llvm::SmallVector<unsigned, 4> moving;
};

// criticalPathModel under `pace`. With `spans`, also appends the timing's
// spans in time order, those in which nothing runs or moves left out. With
// `dispatch`, the kernel order and the holds are its decisions, and the
// critical path follows the kernel events in the order they ran and a held
// event back to the kernel it was issued after.
ModelRecord criticalPathModel(const EventList &events, const Machine &machine,
                              const ModelPace &pace,
                              llvm::SmallVectorImpl<ModelSpan> *spans = nullptr,
                              ModelDispatch *dispatch = nullptr);

// The rollout's timeline of `events` on `machine`: activity i is event i,
// a kernel event an operator moving its touched bytes through memory (at most
// what memory carries in its seconds), a communication event its volumes on
// its links, longest transfer first, then its memory traffic.
Timeline timelineOf(const EventList &events, const Machine &machine);

// A sharded digit's share of a communication event: the digit of `axis` in
// `plan.groups[group]`, owning `fraction` of the event.
struct Owner {
  unsigned axis;
  unsigned group;
  double fraction;
};

// Per event of `events`, the sharded digits that own it: those the event moves
// off its mesh digits or sums over there, or places there from a frozen
// argument. `events` is boundEvents' of `order` for `plan` under `binding` on
// `machine`, and `axes` is stepAxes(order, program).
//
// At each mesh digit of a communication event, the group bound there owns
// through:
//  - on an edge, its member that is reduced over (a reduce), or on the input
//    side and absent from the output side (a gather or a move). A member on
//    both sides stays, and a group with no member on the input side arrives
//    there; neither owns anything;
//  - on an edge from a frozen argument, whose input side has no logical axes,
//    its member on the output side: the placement forcing the communication;
//  - on a unit's relayout term, every member among the unit's slots. The term
//    moves between the unit's own layouts, so no side is leaving.
// A mesh digit no group is bound to owns nothing. The event splits over its
// mesh digits that have an owner in proportion to their groups' shares of it
// (groupShares at the mesh digits' own links, timed by shareSeconds), then
// evenly among a mesh digit's owners, so its fractions sum to 1. A step on one
// physical axis shares evenly, so it splits evenly. A mesh digit whose share
// takes no time owns nothing, unless none takes any, when the split is even.
// An event with no owned mesh digit, and every kernel event, has no owners.
// Owners are listed in shardedDigits' order.
std::vector<llvm::SmallVector<Owner>>
eventOwners(const EventList &events, const ProgramOrder &order,
            llvm::ArrayRef<StepAxes> axes, const Plan &plan,
            llvm::ArrayRef<unsigned> binding, const Machine &machine);

// A sharded digit to nanoseconds, in shardedDigits' order.
using DelaysByOwner = std::map<ShardedDigit, double>;

// Per OpRecord of `record`, its delay by owner: each slice shared out over its
// event's owners (`owners`, eventOwners' of the events `record` ran). The sum
// is at most the operator's delay; the rest is its unowned events' share.
std::vector<DelaysByOwner>
delaysByOwner(const CostRecord &record,
              llvm::ArrayRef<llvm::SmallVector<Owner>> owners);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H
