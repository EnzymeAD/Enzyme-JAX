#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// The program as the plan search's rollout runs it on one device, and the
// events a bound plan forces on the machine as it does.
namespace mlir::enzyme::distributed::lns {

// A step's input comes from an earlier step, or is a program input: a value
// no step produces (main's arguments, constants), whose events may start at
// time 0.
struct Producer {
  // The producing step's index in ProgramOrder::steps; empty for a program
  // input.
  std::optional<unsigned> step;

  bool isProgramInput() const { return !step; }
  bool operator==(const Producer &other) const { return step == other.step; }
};

// The kernels and edge collectives in the order one device runs them, with
// call sites unrolled: main's body in IR order, with each callee's body in
// place of its call. A callee called twice contributes its steps twice, so
// each kernel and edge occurs as many times as PreparedProgram's multiplicity
// counts it.
struct ProgramOrder {
  struct Step {
    enum class Kind { Kernel, Edge, End };
    Kind kind;
    // The DistributedKernelOp or DistributedCollectiveOp, or main's
    // terminator for the `end` step.
    Operation *op;
    // The call instance the step runs in: 0 is main, and each
    // DistributedCallOp met by the walk opens the next.
    unsigned call;
    // The producers of the step's operands (a kernel's operands, a
    // collective's input object, the values main returns), deduplicated and
    // in operand order.
    llvm::SmallVector<Producer> inputs;
  };

  // In device order. The last step is `end`, which reads main's returned
  // values, so communication into the program's results is part of the order.
  llvm::SmallVector<Step> steps;

  // Fails, with an error emitted, when main is missing or not yet a
  // distributed function, or where PreparedProgram::build does (no unique mesh
  // or backend, or a call cycle).
  static FailureOr<ProgramOrder> build(ModuleOp module);
};

// The logical axes a step reads, as sorted indices into DigitProgram::axes.
// They are fixed by the IR, not by the plan.
struct StepAxes {
  // A kernel's (a unit's included): the logical axes of its partitioning axes.
  llvm::SmallVector<unsigned> slots;
  // An edge's: the logical axes of its collective's input and output meshes,
  // and of its reduction groups.
  llvm::SmallVector<unsigned> input;
  llvm::SmallVector<unsigned> output;
  llvm::SmallVector<unsigned> reduced;
};

// Per step of `order`, its logical axes; the `end` step has none. `program` is
// DigitProgram::build's of the module `order` was built from.
std::vector<StepAxes> stepAxes(const ProgramOrder &order,
                               const DigitProgram &program);

// A kernel's run: it holds the device for `seconds` nanoseconds alone and
// moves `touchedBytes` through its memory.
struct KernelEvent {
  // Nanoseconds the kernel holds the device: its KernelCostQuery latency, or
  // one term's for a unit. The machine's time unit is nanoseconds throughout.
  double seconds;
  // The kernel's per-device operand and result bytes. A unit's dft and
  // twiddle terms are each charged the whole unit kernel's.
  double touchedBytes;
  // The events whose outputs it reads, in its step's input order; none for
  // program inputs.
  llvm::SmallVector<unsigned> inputs;
};

// One step of the collective decomposer's plan of an edge or of a unit's
// relayout term: its latency first, then its bytes on each physical axis's
// link.
struct CommEvent {
  // The step's position in its plan's chain.
  unsigned chainIndex;
  PrimitiveKind kind;
  // Nanoseconds: launch plus rounds (PrimitiveStep::latency).
  int64_t latency;
  // Per-port bytes on each physical axis, indexed by axis.
  std::vector<double> volume;
  // The mesh digits the step's atoms cover, rising.
  llvm::SmallVector<unsigned> meshDigits;
  // The event that supplies its data: the step before it in the chain, else
  // what the collective or term reads; none for a program input.
  std::optional<unsigned> supplier;
};

struct Event {
  // The step of ProgramOrder it is part of.
  unsigned step;
  // For a unit, the index of the fixed plan's term it is part of.
  std::optional<unsigned> term;
  std::variant<KernelEvent, CommEvent> body;
};

// The events of a bound plan in device order: each step's kernel events,
// with communication after the event that supplies it. Every event reads
// only earlier events.
struct EventList {
  llvm::SmallVector<Event> events;
  // Set, with `events` empty, when the plan can't run: a kernel the backend
  // rejects, a collective the decomposer can't plan, or a unit its fixed plan
  // refuses. It describes the first such part met in device order.
  std::optional<std::string> infeasible;
};

// Nanoseconds the event takes with every channel to itself. A kernel event
// takes its `seconds`. A communication event takes its latency, then the
// longest of its volumes over their links and its memory traffic
// (eventMemoryFactor times its largest volume) over the memory channel; unless
// memory binds, that is the step's isolatedDuration before rounding.
double aloneSeconds(const Machine &machine, const Event &event);

// The events `parts` force when run in `order`. `parts` is leafParts' of the
// program `order` was built from, with units priced under the fixed plan, and
// `machine` is built from the same module. Each kernel and edge step expands
// as follows:
//  - a kernel: one kernel event;
//  - a unit: its fixed plan's terms in order, dft and twiddle terms as kernel
//    events and relayout terms as their plans' steps, each term reading the
//    one before;
//  - an edge with a collective part: its plan's steps in chain order;
//  - an edge without one, an identity: nothing; its readers read its input;
//  - `end`: a kernel event of no time and no bytes reading main's results.
// Since every kernel and edge occurs its multiplicity times, the events'
// times alone add up to sumLeafCost(parts), up to each step's rounding of its
// transfer time and to memory binding a communication event.
EventList boundEvents(const ProgramOrder &order, const LeafParts &parts,
                      const Machine &machine);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
