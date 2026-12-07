#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSWALK_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSWALK_H

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <tuple>

// The plan search's binding walk: from a start binding, a steepest descent on
// the critical-path model (criticalPathModel) over single moves, with a
// rollout only where the descent ends, and halfway back along it when that
// loses. Only moves that speed up an event on the model's critical path are
// rated, and under a cap only the few of them a surrogate that prices nothing
// ranks first. The walk prices and rolls out through hooks, so it runs the
// same in the search and in the debug print.
namespace mlir::enzyme::distributed::lns {

// One single move: a group to a mesh digit of another swap class, swapping
// with the group on that digit, if any.
struct Move {
  // The moved group, then its partner if it has one.
  llvm::SmallVector<unsigned, 2> groups;
  // The binding after the move, not in canonical form.
  Binding trial;
};

// One group of a canon: its prime, its axes and its mesh digit's swap class.
struct CanonEntry {
  uint64_t prime;
  llvm::SmallVector<unsigned> axes;
  unsigned swapClass;

  friend bool operator==(const CanonEntry &lhs, const CanonEntry &rhs) {
    return std::tie(lhs.prime, lhs.axes, lhs.swapClass) ==
           std::tie(rhs.prime, rhs.axes, rhs.swapClass);
  }
  friend bool operator<(const CanonEntry &lhs, const CanonEntry &rhs) {
    return std::tie(lhs.prime, lhs.axes, lhs.swapClass) <
           std::tie(rhs.prime, rhs.axes, rhs.swapClass);
  }
};

// What a binding decides up to interchangeable hardware: the groups' entries,
// sorted. Groups of the same prime and axes (twins) are interchangeable too, so
// two bindings of one canon price the same and a walk rolls out each canon
// once.
using Canon = llvm::SmallVector<CanonEntry>;

Canon canonOf(const DigitProgram &program, const Plan &plan,
              llvm::ArrayRef<unsigned> binding);

// The single moves from `binding`, one per canon other than its own: groups
// in planId order (ties by group index), each to every mesh digit of its
// prime and of another swap class, rising. Only the first move to each canon
// is listed; visiting groups in planId order makes the list, like the walk,
// independent of the order the plan lists its groups in.
llvm::SmallVector<Move> singleMoves(const DigitProgram &program,
                                    const Plan &plan,
                                    llvm::ArrayRef<unsigned> binding);

// The mesh digits, rising, of each chain holding one of `model`'s critical
// communication events, kept only for chains holding a digit of a ring or
// line axis: what speedsCritical's closure test reads. Empty on a mesh of
// switch axes.
using CriticalChainDigits = llvm::SmallVector<llvm::SmallVector<unsigned>>;
CriticalChainDigits criticalChainDigits(const Machine &machine,
                                        const EventList &events,
                                        const ModelRecord &model);

// Whether `move` may speed up `binding`'s model: the filter choosing which
// moves the descent rates. `events` and `model` are `binding`'s, and `chains`
// is criticalChainDigits of them. The move passes when either holds:
//  - Re-timing. A moved group's critical events are the communication events
//    on the model's critical path whose mesh digits hold its old digit. Each
//    is re-timed alone with its part on the old digit's physical axis (its
//    volume and rounds there) moved to the new digit, scaled by the two
//    digits' lone-step links (Machine::link). The move passes when, for some
//    moved group, the re-timed events sum to less than the originals. A step
//    holding both digits of a swap within one axis is unchanged by it and is
//    left out.
//  - Closure. For a chain in `chains` that a moved group takes part in, the
//    set of its mesh digits on some ring or line axis changes, with two or
//    more on one side: the decomposer then merges or splits steps there,
//    closing or opening a ring and saving or adding a launch, which no
//    per-digit link shows. It reads mesh digits only, so it is a coarse
//    filter: such a move is rated.
//
// The re-timing is exact for a pair step over the moved digit alone (a wider
// prime's kinds and algorithms differ in their ring factors); elsewhere the
// decomposer re-plans the step at the trial binding, which only the rating
// sees. On a mesh of switch axes the lone-step links are the ports and the
// closure test never passes.
bool speedsCritical(const Machine &machine, const EventList &events,
                    const ModelRecord &model, llvm::ArrayRef<unsigned> binding,
                    const Move &move, const CriticalChainDigits &chains);

// The surrogate a capped walk ranks a step's moves by: the model time of
// `binding`'s `events` with every communication event over a moved group's
// old digit re-timed for the move, as speedsCritical re-times a critical one.
// An event over both groups of a swap has its two axes' whole volumes and
// rounds exchanged, other groups' shares there included. Nothing is priced, so
// a step the decomposer would re-plan, or a unit re-derived, at the trial
// binding is invisible to it.
double movedModelTime(const Machine &machine, const EventList &events,
                      llvm::ArrayRef<unsigned> binding, const Move &move);

// The walk's access to pricing. Every binding handed to a hook is in
// canonicalBinding form.
struct WalkHooks {
  // The bound events of a binding. A part that is refused or can't be priced
  // gives an infeasible list; failure only fails the walk.
  function_ref<FailureOr<EventList>(llvm::ArrayRef<unsigned>)> price;
  // The rollout of a binding whose events `price` gave.
  function_ref<FailureOr<CostRecord>(llvm::ArrayRef<unsigned>,
                                     const EventList &)>
      rollout;
};

// A point of a descent: a binding and its model time.
struct PathPoint {
  Binding binding;
  double modelTime;
};

// A rollout the walk made.
struct WalkTrial {
  Binding binding;
  CostRecord record;
  // Whether it became the walk's record.
  bool kept;
  // The descent whose path it is a point of.
  unsigned descent;
};

struct WalkResult {
  // The best binding rolled out (the start's if no trial was kept) and its
  // record.
  Binding binding;
  CostRecord record;
  // In the order they ran.
  llvm::SmallVector<WalkTrial> trials;
  // Model passes priced: the bindings handed to `price`.
  unsigned ratings = 0;
  // Per descent, in order, the points of its path.
  llvm::SmallVector<llvm::SmallVector<PathPoint>> paths;
};

// The most moves one descent rates; untuned. It is checked between steps, so
// the last step rates all its moves.
constexpr unsigned kPathRatings = 400;

// The Mcp walk of `plan` from `start`, a canonical binding whose events and
// rollout are `startEvents` and `startRecord`:
//  1. Descend from the current binding: each step rates the moves that pass
//     speedsCritical by the model's exact time at the trial binding, and moves
//     to the one gaining most over the descent's start (the first of equal
//     gains), provided it beats the path's last point by more than 1e-9 of the
//     current record's time; the path ends when no move does. With
//     `movesPerStep` above 0 and more moves passing, a step rates only that
//     many, those of least movedModelTime, in that order. Model times are
//     cached per canonical binding for the walk.
//  2. Roll out the path's end; if it loses, the point halfway back, and so on
//     by halves down to its first point, each canon once per walk. The first
//     `better` record becomes the current binding.
//  3. Stop when nothing was kept or the kept point was the path's end, where
//     a new descent would find nothing; else descend again from it.
// An infeasible start or a plan without groups is not walked. Fails when a
// hook fails.
FailureOr<WalkResult> mcpWalk(const DigitProgram &program,
                              const Machine &machine, const Plan &plan,
                              llvm::ArrayRef<unsigned> start,
                              const EventList &startEvents,
                              const CostRecord &startRecord,
                              unsigned movesPerStep, const WalkHooks &hooks);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSWALK_H
