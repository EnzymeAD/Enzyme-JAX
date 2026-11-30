#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_FLAT_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_FLAT_PLAN_H

#include "UnitPlanPlacement.h"

#include <string>
#include <utility>

namespace mlir::enzyme::distributed {

// Flat plans over a DFT unit: a plan source beside choosePlan that takes the
// layouts from the plan instead of deriving them from the contract.
//
// Vocabulary, on the unit's all-prime view (the contract refined to the prime
// mesh, then every digit to its primes, so each key axis is one prime digit):
// - A position is an input key axis of a transformed dimension. Positions are
//   numbered dimension 0's major-first, then dimension 1's, and so on. Once its
//   run consumes it, position i of a dimension of n positions is that
//   dimension's output digit n-1-i (the mirror).
// - The mask digits are the mesh digits of extent at least 2 that hold no
//   digit of the unit's batch. A layout says, per mask digit, which position
//   it holds, or none: the mask digit is then replicated. A dft unit's terms
//   carry no partial sums, so holding nothing never means reduced.
// - A flat plan is a list of runs. Each run consumes, in each dimension, the
//   next major positions up to its end point, held at its own layout. Ends
//   strictly grow and the last is the full point. A run's layout may not hold
//   the positions it consumes.
//
// A plan is the right-nested `block` derivation of its run ends, placed from
// its layouts: run r's dft and twiddles hold layout r, the relayout after run
// r goes from layout r to layout r + 1, and the unit's ends relay from the
// contract to the first layout and from the last layout to the contract. Those
// two end relayouts lie outside the derivation.

using Position = size_t;
// Per mask digit, the position it holds; nullopt for none (replicated).
using Layout = SmallVector<std::optional<Position>>;
// Per transformed dimension, how many of its positions are consumed.
using Point = SmallVector<size_t>;

// `3.1`: the counts joined by `.`.
std::string formatPoint(const Point &point);
// `[4 5]`: the positions, `-` for a mask digit holding none.
std::string formatLayout(const Layout &layout);

struct FlatPlan {
  struct Run {
    Point end;
    Layout layout;
  };
  SmallVector<Run> runs;
};

// A DFT unit seen as flat plans see it.
struct FlatPlanUnit {
  // The unit's one body op.
  Operation *op = nullptr;
  // The contract in its all-prime form, the operator's description refined to
  // it and interned, and its digits aligned with the refined axes.
  TermAssignment contract;
  GrammarDescription refined;
  ContractAxes aligned;
  InternedKey key;
  // Per transformed dimension, its number of positions.
  SmallVector<size_t> numPositions;
  // Per position: the key axis it is on the input, and the key axis of the
  // output digit it becomes (its mirror); the contract input's digit it is,
  // and the contract output's digit it becomes.
  SmallVector<int64_t> inputKeyAxes, outputKeyAxes;
  SmallVector<DigitPlace> inputPlaces, outputPlaces;
  // The mask digits, as indices into the contract's mesh digits.
  SmallVector<size_t> maskDigits;
  // What the contract's input and output hold, per mask digit.
  Layout lin, lout;

  size_t getNumPositions() const { return inputKeyAxes.size(); }
  // The positions a run from `from` to `to` consumes.
  SmallVector<Position> getRunPositions(const Point &from,
                                        const Point &to) const;
};

// `contract`, whose mesh is prime (refineToPrimeMesh), with every digit cut
// into its primes, major-first. Held digits stay whole.
TermAssignment refineToPrimeDigits(const TermAssignment &contract);

// The flat-plan view of the unit whose body op is `op`, at `contract`
// (assignmentFromIR of `op`). Fails, with an error at `op`, for an operator
// other than a dft, a mesh digit or transformed digit of an odd prime, and a
// mesh digit that holds a batch digit of the unit on one end but not the same
// digit on the other.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<FlatPlanUnit> getFlatPlanUnit(Operation *op,
                                        const TermAssignment &contract);

// The materialized derivation of a list of run ends, before any layout.
struct FlatPlanShape {
  Derivation derivation;
  std::string derivationText;
  OwningOpRef<func::FuncOp> derivationIR;
  // The derivation IR read as plan digits, every atom cut to its primes, so
  // each position is one atom wherever it is on a tensor.
  PlanDigits digits;
  TermChain chain;
  // Per tensor node, the atom each position is on. nullopt from the dft that
  // consumes the position up to its relayout, where it has no atom of its own;
  // no layout of that run holds it there.
  DenseMap<Operation *, SmallVector<std::optional<PlanDigit>>> positionAtoms;
  // Per run, its terms' indices in `chain.terms`: its dft, then its twiddles.
  // Per change between runs, the index of its relayout term.
  SmallVector<SmallVector<size_t>> runTerms;
  SmallVector<size_t> changeTerms;
  // What every tensor holds of the unit's batch: the contract input's holding.
  Holding unitBatchHolding;
  SmallVector<size_t> maskDigits;
  // The batched dfts layOutRun checks its assignments against. A term's batch
  // extents come from `digits` alone, so each dft term has one copy per shape
  // however many layouts its run is laid out at. Mutable since layOutRun
  // changes nothing else of the shape.
  mutable BatchedTermMemo batchedCopies;
};

// The shape of the runs ending at `ends`, which must strictly grow and end at
// the full point. Level r of the derivation is the `block` step whose choice
// consumes run r's positions; its children are base steps and, last, the
// level after it. The last run is the last level's base step.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FlatPlanShape buildFlatPlanShape(const FlatPlanUnit &unit,
                                 ArrayRef<Point> ends);

// How `tensor`, a tensor node of `shape`, is held at `layout`: each mask
// digit on its position's atom, the unit's batch as the contract input holds
// it. Every position the layout holds must be on the tensor.
Holding holdingAt(const FlatPlanShape &shape, DerivationTensorOp tensor,
                  const Layout &layout);

// Assigns term `index` of `shape`'s chain into `materialized`, its input held
// at `inputLayout` and its output at `outputLayout` (holdingAt). The two are
// equal unless the term is a relayout. Fails, with an error at the unit's op,
// when the term doesn't admit that assignment.
//
// Requires, without `batchedCopies` (see assignTerm), `batchedBuilder` to
// insert into `materialized.batchedTerms`.
LogicalResult placeTerm(const FlatPlanUnit &unit, const FlatPlanShape &shape,
                        size_t index, const Layout &inputLayout,
                        const Layout &outputLayout,
                        MaterializedPlan &materialized,
                        OpBuilder &batchedBuilder,
                        BatchedTermMemo *batchedCopies = nullptr);

// The assignments of run `run`'s terms of `shape` (its dft, then its
// twiddles), each held at `layout` as placeTerm holds it. `layout` must hold
// none of the run's positions. Fails, with an error at the unit's op, when a
// term doesn't admit its assignment.
FailureOr<std::vector<TermAssignment>> layOutRun(const FlatPlanUnit &unit,
                                                 const FlatPlanShape &shape,
                                                 size_t run,
                                                 const Layout &layout);

// A flat plan materialized and placed: its terms' assignments, and the end
// relayouts as (from, to) pairs of contract tensors.
struct PlacedFlatPlan {
  // The unit's body op, where errors about the plan are emitted.
  Operation *op = nullptr;
  // A flat plan has no frontier string, so the frontier index and chosen
  // string are unset.
  MaterializedPlan materialized;
  // As FlatPlanShape's.
  SmallVector<SmallVector<size_t>> runTerms;
  SmallVector<size_t> changeTerms;
  // From the contract's input to the first layout, and from the last layout
  // to the contract's output.
  std::pair<TensorAssignment, TensorAssignment> enter, leave;
};

// `plan` over `unit`, materialized and placed. Fails, with an error at the
// unit's op, when the plan is malformed (points that don't strictly grow or
// don't end full, a layout of the wrong length or with a repeated or
// out-of-range position), illegal (a run's layout holds a position the run
// consumes), or a term doesn't admit its assignment. A layout may replicate
// any of its mask digits.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<PlacedFlatPlan> materializeFlatPlan(const FlatPlanUnit &unit,
                                              const FlatPlan &plan);

// The contract's input (or, with `isOutput`, its output) held at `layout`:
// each mask digit on its position's contract digit, the mirrored one on the
// output, and every other mesh digit as the contract holds it.
TensorAssignment boundaryAt(const FlatPlanUnit &unit, bool isOutput,
                            const Layout &layout);

// The mask digits `layout` replicates.
size_t replicatedCount(const Layout &layout);

// The bytes one device holds of a tensor of `unit` at `layout`: the contract
// input's local tile there. Every tensor of a dft unit has the contract's
// element count and type, so one count serves each boundary of a plan.
int64_t layoutBytes(const FlatPlanUnit &unit, const Layout &layout);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_FLAT_PLAN_H
