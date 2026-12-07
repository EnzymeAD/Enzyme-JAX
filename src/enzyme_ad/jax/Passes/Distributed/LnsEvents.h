#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

// The program as the plan search's rollout runs it on one device, and the
// events a plan forces on the machine as it does, bound or before its binding.
namespace mlir::enzyme::distributed::lns {

// A step's input comes from an earlier step, or is a program input: a value
// no step produces (main's arguments, constants), whose events may start at
// time 0.
struct Producer {
  // The producing step's index in ProgramOrder::steps; empty for a program
  // input.
  std::optional<unsigned> step;
  // Which of the producing step's results the input is; 0 for a program
  // input.
  unsigned result = 0;

  bool isProgramInput() const { return !step; }
  bool operator==(const Producer &other) const {
    return step == other.step && result == other.result;
  }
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
    // Per operand, the index of its producer in `inputs`.
    llvm::SmallVector<unsigned> operandInputs;
    // A kernel's index in PreparedProgram::kernels, or an edge's in
    // PreparedProgram::edges, of the module the order was built from; 0 for
    // the `end` step.
    unsigned part = 0;
    // The call borders the walk had passed before the step: each
    // DistributedCallOp is one where it opens and one where it returns, also
    // one whose callee has no step, so steps on either side of a call differ.
    unsigned callBorders = 0;
    // For an edge, the first earlier edge step of the same call instance
    // whose collective is identical (CollectiveIdentity): the lowering merges
    // the two (distributed-merge-identical-collectives), so this edge moves
    // nothing of its own.
    std::optional<unsigned> sameEdge;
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
  // one term's or piece's for a unit. The machine's time unit is nanoseconds
  // throughout.
  double seconds;
  // The kernel's per-device operand and result bytes. A unit's dft and
  // twiddle terms are each charged the whole unit kernel's; a piece of a
  // communicating term or term kernel its own run's.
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
  // The kernel event it is issued after, when a schedule holds it past its
  // supplier: it is released once both have finished. An earlier event; none
  // in boundEvents' lists.
  std::optional<unsigned> issueAfter = {};
  // In a list built by `expand` (ChunkRuns.h), for a chain head's chunk
  // when the chain's chunks are collectives of their own: the chain's last
  // steps in the chunk before it, one per branch. It is released only once
  // they have finished, so the chain's chunks go one after another, each
  // paying the chain's whole latency. Earlier events; none outside expanded
  // lists.
  llvm::SmallVector<unsigned, 1> previousChunks = {};
};

// The mesh digits of each atom's physical axis whose strides lie within the
// atom's [stride, stride * extent), rising. `machine` is built from the mesh
// the step was planned on.
//
// A planned step's atoms align with mesh digits, so each atom's digits are
// exactly its extent. An exported program's irregular group is priced as one
// stand-in atom of its size at stride 1 on one axis (decodeHloCommunication),
// which need not align: with `irregularStandIn` it takes the digits its span
// reaches, every digit of the axis when the group is larger than the axis.
llvm::SmallVector<unsigned> meshDigitsOf(const Machine &machine,
                                         const PrimitiveStep &primitive,
                                         bool irregularStandIn = false);

// `primitive` at position `chainIndex` of its plan's chain as a communication
// event, with no supplier. boundEvents reads each step this way, then sets the
// supplier to chain them. `irregularStandIn` is meshDigitsOf's.
CommEvent commEventOf(const Machine &machine, const PrimitiveStep &primitive,
                      unsigned chainIndex, bool irregularStandIn = false);

// What a tensor digit's name is relative to:
// - between steps, and on a unit's boundary tensors, a logical axis, the same
//   on every tensor that names it;
// - on a tensor inside a unit, the unit's step and the digit's id there
//   (CostCache::UnitEntry::TensorDigit::Inner), an opaque label that the
//   unit's terms sharing the tensor give the digit alike;
// - on a unit's boundary tensor whose binding holds the digit on no logical
//   axis, the unit's step and the digit's place there (boundary position and
//   dimension). Nothing outside the unit has such a name, so a run through
//   it stays inside the unit.
struct ChunkClass {
  enum class Kind { LogicalAxis, UnitTensor, UnitBoundary };
  Kind kind;
  // The logical axis, as an index into DigitProgram::axes, the digit's id on
  // the unit's tensor, or its boundary position.
  unsigned index;
  // For a unit's tensor or boundary place, the unit's step; 0 otherwise.
  unsigned step = 0;
  // For a boundary place, the digit's dimension; 0 otherwise.
  unsigned dimension = 0;

  bool operator==(const ChunkClass &other) const {
    return kind == other.kind && index == other.index && step == other.step &&
           dimension == other.dimension;
  }
};

// The name of a digit on one tensor: its class and its stride within a
// logical axis (1 on a unit's tensor). Names are compared only on the tensor
// they name, so two digits named alike on different tensors are never
// confused.
struct DigitName {
  ChunkClass cls;
  uint64_t stride = 1;

  bool operator==(const DigitName &other) const {
    return cls == other.cls && stride == other.stride;
  }
  bool operator!=(const DigitName &other) const { return !(*this == other); }
};

// A digit an event can be chunked along: chunk `j` of the event reads and
// writes chunk `j` of that digit alone (ChunkClasses.h). It is named on the
// tensor the event reads it on and on the tensor it writes it on. The names
// are equal for an ordinary kernel, an edge and a kind term inside a unit; a
// unit's relayout writes a new tensor, and an event at a unit's boundary reads
// or writes a boundary tensor, so theirs may differ.
struct CarriedDigit {
  DigitName read, written;
  uint64_t extent;

  bool operator==(const CarriedDigit &other) const {
    return read == other.read && written == other.written &&
           extent == other.extent;
  }

  // Its fields as one ordered value, for keying caches by digit.
  using Key =
      std::tuple<unsigned, unsigned, unsigned, unsigned, uint64_t, unsigned,
                 unsigned, unsigned, unsigned, uint64_t, uint64_t>;
  Key key() const {
    return {unsigned(read.cls.kind),
            read.cls.index,
            read.cls.step,
            read.cls.dimension,
            read.stride,
            unsigned(written.cls.kind),
            written.cls.index,
            written.cls.step,
            written.cls.dimension,
            written.stride,
            extent};
  }
};

// The chunk digits of a digit of `extent`, major first: its prime factors,
// smallest first (the order the sparse cut uses, so a whole digit and its
// prime cut offer the same counts), up to the longest prefix whose product is
// at most `maxChunks`. A run of the digit holds a prefix of this list.
llvm::SmallVector<unsigned> chunkDigits(uint64_t extent, unsigned maxChunks);

// The chunk counts a digit of `extent` may be run in: the prefix products of
// its chunk digits, rising. The last is the largest count; each count divides
// the next. 12 offers 2 and 4 but not 3 or 6, 6 offers 2 and 6, 15 offers 3.
llvm::SmallVector<unsigned> chunkCounts(uint64_t extent, unsigned maxChunks);

// Whether a run continues from `producer`'s digit into `consumer`'s, where
// the consumer reads the tensor the producer writes: the producer's name for
// the digit there is the consumer's, at the same extent.
inline bool continues(const CarriedDigit &producer,
                      const CarriedDigit &consumer) {
  return producer.written == consumer.read &&
         producer.extent == consumer.extent;
}

struct Event {
  // The step of ProgramOrder it is part of.
  unsigned step;
  // For a unit, the index of its plan's term it is part of
  // (CostCache::UnitEntry::terms).
  std::optional<unsigned> term;
  std::variant<KernelEvent, CommEvent> body;
  // For a communicating kind term, or a term kernel whose term communicates
  // (KernelCost::pieces), the index of its piece the event is part of
  // (CostCache::UnitEntry::Cut::pieces).
  std::optional<unsigned> piece = {};
  // The digits it can be chunked along. boundEvents leaves them empty, and
  // assignCarries (ChunkClasses.h) fills them.
  llvm::SmallVector<CarriedDigit> carries = {};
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
  // The communication events left out because an edge or a term kernel's
  // collective shares an identical earlier one's events (boundEvents), and
  // their aloneSeconds summed: the events' times plus these add up to the
  // parts'.
  unsigned sharedEvents = 0;
  double sharedSeconds = 0;
};

// Nanoseconds the event takes with every channel to itself. A kernel event
// takes its `seconds`. A communication event takes its latency, then the
// longest of its volumes over their links and its memory traffic
// (eventMemoryFactor times its largest volume) over the memory channel; unless
// memory binds, that is the step's isolatedDuration before rounding.
double aloneSeconds(const Machine &machine, const Event &event);

// The rounds `comm` spends on physical axis `axis` at `roundLatency`
// nanoseconds per round:
//  - none when it moves nothing on `axis` (a local slice, a permute's idle
//    atom);
//  - one when it moves data on several axes, as a permute takes one round per
//    axis it crosses;
//  - else its latency past the launch over `roundLatency`. A round latency of
//    0 hides the rounds, so they count as none.
double roundsOnAxis(const Machine &machine, const CommEvent &comm,
                    unsigned axis, double roundLatency);

// The events `parts` force when run in `order`. `parts` are the parts of the
// program `order` was built from, read as leafParts reads them, with units
// priced under a fixed or sparse plan, and `machine` is built from the same
// module. Each kernel and edge step expands as follows:
//  - a kernel: one kernel event, except a term kernel whose term communicates
//    (KernelCost::pieces): its pieces as a unit's kind term's below, with no
//    term. Each piece waits only on the operands it reads, and each result
//    is read after its own output's events. A collective piece that reads
//    only a kernel operand adds no events when an earlier term kernel's piece
//    of the same normal form read the same value: it reads that piece's
//    events, as the lowering merges the two collectives into one
//    (distributed-merge-identical-collectives);
//  - a unit: its plan's terms in order, kind terms as kernel events except as
//    below, and relayout terms as their plans' steps. Under a fixed plan each
//    term reads the one before; under a sparse plan each reads the operands
//    and earlier terms it names (CostCache::UnitEntry::Term::reads), and a
//    unit with several unread terms ends in a kernel event of no time reading
//    them;
//  - within a unit, a kind term whose kernel's pieces
//    (CostCache::UnitEntry::Term::pieces) hold a collective: its pieces in
//    emission order, runs as kernel events and collectives as their plans'
//    steps. The lowered program emits such a collective at function level,
//    like an edge's, so it takes a link and other work can run beside it.
//    A piece waits on what it reads: the term's inputs for a term input, an
//    earlier piece's events for its result, nothing for the partition id or
//    a copied op. Alone, the term's events take its price up to each step's
//    rounding. The search's gain estimate (OpEstimate) splits the term the
//    same way, its runs as kernel time and the rest as communication, under
//    every gain-links mode but median;
//  - an edge with a collective part: its plan's steps in chain order, or
//    none when the lowering merges it into an earlier identical edge
//    (Step::sameEdge), whose events its readers read;
//  - an edge without one, an identity: nothing; its readers read its input;
//  - `end`: a kernel event of no time and no bytes reading main's results.
// Since every kernel and edge occurs its multiplicity times, the events'
// times alone, with EventList::sharedSeconds, add up to sumLeafCost(parts),
// up to each step's rounding of its transfer time and to memory binding a
// communication event.
EventList boundEvents(const ProgramOrder &order, const LeafPartsView &parts,
                      const Machine &machine);

// The part of a communication event one plan group carries before the plan has
// a binding: rounds and bytes to time on whatever link the group is assumed to
// travel on (shareSeconds).
struct GroupShare {
  // Index into Plan::groups.
  unsigned group;
  double rounds;
  double bytes;
};

// A plan's events before it has a binding. The decomposer plans collectives
// only over physical axes, so the list is a bound list made binding-neutral:
// the plan is bound first-fit and its parts priced with every physical axis at
// the median link, where which axis a group lands on changes no step's price.
// Each communication step's rounds and bytes are then shared out over the
// groups bound to the mesh digits it covers (unboundEvents).
struct UnboundEvents {
  // The first-fit binding the parts were read at.
  Binding binding;
  // boundEvents of those parts. Kernel events and suppliers are the bound
  // list's; communication events are priced at the median link, so their
  // aloneSeconds is not their time: the launch plus their shares' times is.
  EventList events;
  // Per event, its shares, groups rising. Empty for a kernel event and for a
  // step on no group's mesh digit; empty as a whole when `events` is
  // infeasible.
  std::vector<llvm::SmallVector<GroupShare>> shares;
};

// `prepared` with its mesh parameters at the median link (atMedianLink).
// leafParts reads edges at the program's parameters, so the parts of an
// unbound list are read through this program, with a KernelCostQuery built at
// the same parameters for kernels and units.
PreparedProgram preparedAtMedianLink(PreparedProgram prepared);

// The median link's round latency rounded to whole nanoseconds, as
// atMedianLink rounds it: the round latency parts read through
// preparedAtMedianLink were priced at. The machine must have a mesh digit.
double medianRoundLatency(const Machine &machine);

// The unbound events of the legal `plan`. `firstFit` is
// firstFitBinding(program, plan), and `partsAtMedian` the plan's parts under
// it, read through preparedAtMedianLink and a query at its parameters.
// `machine` is the search's own, built from the mesh's links: it maps steps to
// mesh digits and gives the launch and median round latencies. The mesh must
// have a mesh digit.
//
// A communication event's shares are its groupShares under `firstFit`, with
// rounds read at the median round latency rounded to whole nanoseconds, the
// one its parts were priced at. The launch, which no binding changes, stays on
// the event.
UnboundEvents unboundEvents(const ProgramOrder &order,
                            const LeafPartsView &partsAtMedian,
                            const Machine &machine, const Plan &plan,
                            const Binding &firstFit);

// The shares of `comm` over the groups `binding` puts on its mesh digits,
// groups rising; none when no group is on them. `roundLatency` gives a
// physical axis's nanoseconds per round, which its rounds are read at.
//  - A step moving data on one physical axis (or none): its rounds
//    (roundsOnAxis) and its largest per-axis volume, the step's transfer on a
//    uniform link, are split evenly over all k of its groups.
//  - A step moving data on several axes (a permute): a group on axis `a` gets
//    the step's rounds on `a` (roundsOnAxis, as the walk's speedsCritical
//    reads them) and its volume on `a`, each split evenly over the step's
//    groups on `a`. So each group is charged on its own link, and no group
//    gets rounds for an axis no group holds.
llvm::SmallVector<GroupShare>
groupShares(const Machine &machine, const CommEvent &comm,
            llvm::ArrayRef<unsigned> binding,
            llvm::function_ref<double(unsigned axis)> roundLatency);

// Nanoseconds `share` takes on `link`: its rounds at the link's round latency
// plus the slower of its bytes over the link's bandwidth and its memory traffic
// (eventMemoryFactor times its bytes) over `machine`'s memory channel. This is
// aloneSeconds' rule on one link, so an event's shares on one link sum to its
// aloneSeconds less its launch.
double shareSeconds(const Machine &machine, const Link &link,
                    const GroupShare &share);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
