#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSimulation.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>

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
  // Its finish, less the previous kernel event's finish, less its time alone:
  // what waiting on communication and sharing memory cost it.
  double delay;
};

// A communication event as it ran. Times are nanoseconds.
struct EventRecord {
  // Its index in the EventList.
  unsigned event;
  double start;
  double finish;
};

// The outcome of a rollout: total time plus a record per event.
struct CostRecord {
  // Nanoseconds until every event has finished. Infinity for an infeasible
  // plan.
  double time = 0;
  // Bytes beyond the device's capacity. UINT64_MAX for an infeasible plan, so
  // `better` (overflow, then time) ranks it after every feasible one. Always 0
  // for a feasible plan, as the machine models no memory capacity.
  uint64_t overflow = 0;
  // In event order.
  llvm::SmallVector<OpRecord> ops;
  llvm::SmallVector<EventRecord> events;
  // Set, with no records, when the plan can't run: the events' reason.
  std::optional<std::string> infeasible;
};

// Less overflow first, then less time.
bool better(const CostRecord &a, const CostRecord &b);

// Simulates `events` on `machine`. Each kernel event is an operator running at
// most at 1 / seconds, with its memory traffic on the memory channel; each
// communication event waits out its latency, then moves its volumes over its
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

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSROLLOUT_H
