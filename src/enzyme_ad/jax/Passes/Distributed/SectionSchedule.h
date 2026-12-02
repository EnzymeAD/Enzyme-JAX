#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SECTIONSCHEDULE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SECTIONSCHEDULE_H

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

// Orders a function body's sections and measures an order, ahead of the plan
// search.
//
// - A section is a kernel (a unit included) or a call. It is closed: the
//   schedule never enters or splits it.
// - Glue is every other top-level op (collectives, awaits, casts, anchors). It
//   is not ordered by the schedule: apply places each glue op as early as its
//   operands allow.
// - The graph links sections by the values they read (in a nested op
//   included), followed through glue, so a section's producers are counted
//   without a transitive closure.
namespace mlir::enzyme::distributed {

// A value a section (or the body's terminator) reads, traced back through glue
// to the section or function input that made it.
struct SectionRead {
  // The producing section's index; empty for a function input.
  std::optional<unsigned> producer;
  // The producer's result, or the function's block argument.
  Value value;
  // The value's static bytes at its global type, before any plan.
  double bytes = 0;
  // Whether the path from the producer passes a collective, making it a
  // candidate communication.
  bool viaCollective = false;
};

struct SectionGraph {
  // The sections in block order at build time; a section's index is its
  // position there.
  SmallVector<Operation *> sections;
  // Per section, what it reads, deduplicated by value and viaCollective.
  SmallVector<SmallVector<SectionRead>> reads;
  // What the body's terminator reads: values held to the end.
  SmallVector<SectionRead> results;
  // The global static bytes of the body's arguments, held throughout.
  double argumentBytes = 0;

  // Fails, with an error on the op, if a top-level op other than a section or
  // a collective has a region: no section kind covers it, and treating it as
  // glue would hide the work inside it.
  static FailureOr<SectionGraph> build(Block &block);
};

// How listSchedule picks among the ready sections.
enum class SectionPriority {
  // The lowest index: the order given, wherever dependencies allow it.
  Position,
};

// A topological order of the sections (indices into graph.sections) that
// places, at each step, the ready section the priority prefers.
SmallVector<unsigned> listSchedule(const SectionGraph &graph,
                                   SectionPriority priority);

// A candidate communication edge in an order: the producer's index (empty for
// a function input) and the reader's.
struct CandidateEdge {
  std::optional<unsigned> producer;
  unsigned reader;
  // Sections placed between the producer and the reader (before the reader,
  // for a function input).
  unsigned headStart;
  // Whether no other section can legally sit between the two in any order:
  // every other section is an ancestor of the producer or a descendant of the
  // reader.
  bool tight;
};

struct ScheduleMeasure {
  // The most bytes held while one section runs.
  double peakBytes = 0;
  // One per (producer, reader) pair linked through a collective, by reader
  // index, then producer (function input first).
  SmallVector<CandidateEdge> candidateEdges;
};

// The measure of `order` on `graph`, as if no plan shards anything.
//
// - A section's result is held from its section to its last reader (to the
//   end when the terminator reads it).
// - The arguments are held throughout.
// - All sizes are global static bytes.
ScheduleMeasure measure(const SectionGraph &graph, ArrayRef<unsigned> order);

// Moves the sections of `block` into `order` and each glue op to just after
// the last definition it reads, in a nested op included.
//
// - Glue ops ready at the same point keep their relative block order.
// - `order` must be a topological order of `graph` (as listSchedule gives).
//   Given that, every use follows its definition afterwards, even if the
//   block's uses did not beforehand.
// - Each (glue op, section) of `heldAfter`, a collective a schedule held,
//   also waits for that section, and goes after the glue made ready with it.
void apply(Block &block, const SectionGraph &graph, ArrayRef<unsigned> order,
           ArrayRef<std::pair<Operation *, Operation *>> heldAfter = {});

// A schedule's order of one function body: its kernels in the order to run
// them, and each collective it held with the kernel it is issued after.
struct BodyOrder {
  Block *block;
  SmallVector<Operation *> kernels;
  SmallVector<std::pair<Operation *, Operation *>> held;
};

// Writes `order` into its body: the listed kernels take the places of the
// kernels the body lists, in their order, so a call keeps its place and a
// kernel not listed keeps its own; glue goes as early as its operands allow
// (apply), a held collective after its issue kernel. With `tag`, numbers the
// body's kernels and collectives' awaits in their new order
// (kOrderAttrName). Fails, with an error, where SectionGraph::build does.
LogicalResult applyBodyOrder(const BodyOrder &order, bool tag);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SECTIONSCHEDULE_H
