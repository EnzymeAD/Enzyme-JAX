#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SEGMENT_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SEGMENT_PLAN_H

#include "FlatPlan.h"
#include "GeneralPlan.h"

#include <string>

namespace mlir::enzyme::distributed {

// Segment plans: a plan of any registered operator at a contract, as a
// derivation and one joint layout per segment.
//
// - A segment is a set of tensor nodes of the derivation IR joined through
//   non-relayout terms, merged further by the ties rules declare
//   (DerivationRule::ties). Relayout terms between segments (handoffs) and
//   the unit's ends, which relay between the contract and a boundary tensor,
//   are the only places a layout changes.
// - A star of a segment is a set of plan digits with at most one on each of
//   the segment's tensors. Without ties a star is one plan digit, the same
//   atom on every tensor that carries it; a tie pairs the digits of its terms
//   into one star. Tensors a term must hold alike carry the same atoms (see
//   DerivationRule), so they fall in the same star.
// - A joint layout names, per mask digit, a star of its segment or nothing. A
//   tensor holds the mask digit on its digit of that star, and is unheld there
//   when it has none.

// One boundary tensor's contract digit: the boundary position (inputs, then
// outputs) and the digit's place on it.
struct BoundaryPlace {
  size_t position;
  DigitPlace place;
};

// A registered operator at a contract, seen as segment plans see it.
struct DerivationUnit {
  Operation *op = nullptr;
  // The contract refined to the prime mesh, then every digit cut to its
  // primes (refineToPrimeDigits).
  TermAssignment contract;
  // The mesh digits of extent at least 2 that hold no digit of a pure-batch
  // operator axis (the kind's peelBatch), as indices into contract.mesh.
  SmallVector<size_t> maskDigits;
  // Per boundary position and mask digit, the contract digit the mask digit
  // holds there, or none: the contract's own layout, from which a search
  // starts.
  SmallVector<SmallVector<std::optional<DigitPlace>>> cells;
  // Per mesh digit, for one that holds a batch digit: the first boundary place
  // where it does. A plan leaves these held as the contract holds them.
  SmallVector<std::optional<BoundaryPlace>> frozen;
};

// The unit of `op` at `contract` (assignmentFromIR of `op`, or any assignment
// of its tensors). Fails, with an error at `op`, for an op of no registered
// kind, a held digit that straddles two operator axes, and a mesh digit that
// holds a batch digit on one boundary tensor but something else on another
// that carries the batch axis.
FailureOr<DerivationUnit> getDerivationUnit(Operation *op,
                                            const TermAssignment &contract);

// A contract of `op` that holds nothing, on `mesh`'s axes: each tensor with
// one digit per dimension. What a bare operator is derived at.
TermAssignment getReplicatedContract(Operation *op, PhysicalMeshOp mesh);

// A star of a segment, as an index into SegmentGraph::Segment::stars.
using Star = unsigned;
// Per mask digit, the star it holds, or none.
using JointLayout = SmallVector<std::optional<Star>>;

// A derivation's segments, read off its IR.
struct SegmentGraph {
  struct Segment {
    // In IR order: GeneralPlan::terms indices of its non-relayout terms, and
    // GeneralPlan::tensors indices of its tensors.
    SmallVector<unsigned> terms, tensors;
    // stars[star][i]: the plan digit of the star on tensors[i], or none.
    // Stars are ordered by their lowest plan digit.
    SmallVector<SmallVector<std::optional<PlanDigit>>> stars;
  };
  // A relayout term, from the segment of its input to that of its output.
  struct Handoff {
    unsigned term, from, to;
  };
  // A boundary tensor, which the unit relays from the contract (an input) or
  // to it (an output).
  struct End {
    bool isOutput;
    unsigned position, tensor, segment;
  };
  // Ordered by their first tensor.
  SmallVector<Segment> segments;
  SmallVector<unsigned> segmentOfTensor;
  SmallVector<Handoff> handoffs;
  // The inputs, then the outputs.
  SmallVector<End> ends;
  // The tie classes of terms, the rules' and any imposed ones, with classes
  // that share a term merged. Each has at least two terms.
  SmallVector<SmallVector<unsigned>> tieClasses;
  // Per plan digit, the lowest plan digit of its lineage class: digits a
  // term's aligned dimensions join (a relayout aligns every dimension). Read
  // only to propose plans; legality and price don't depend on it.
  SmallVector<PlanDigit> lineage;

  unsigned numInputEnds() const {
    return llvm::count_if(ends, [](const End &end) { return !end.isOutput; });
  }
};

// A derivation of a unit, materialized and read as segments. It depends on
// the unit's shape (its op, mesh, digits and mask digits) but not on which
// contract digits the mask digits hold, so one skeleton serves every mask of
// a unit shape.
struct Skeleton {
  SmallVector<StepChoice> choices;
  // Its mesh is the unit's contract mesh.
  GeneralPlan plan;
  SegmentGraph graph;
  // As DerivationUnit::maskDigits.
  SmallVector<size_t> maskDigits;
  // Per boundary position, per plan digit of its tensor, the contract digit
  // it is.
  SmallVector<DenseMap<PlanDigit, DigitPlace>> boundaryPlaces;
  // Per mesh digit, for a frozen one (DerivationUnit::frozen), the plan digit
  // of the batch digit it holds. No star that has one of these digits may be
  // named by a layout or joined by a tie.
  SmallVector<std::optional<PlanDigit>> frozenDigits;
};

// The derivation of `unit` that `choices` spell (materializeGeneralPlan), on
// `mesh`, read as segments. `imposedTies` are tie classes of terms beside the
// rules' own, for tests of ties across a relayout. Fails, with an error at
// the unit's op, as materializeGeneralPlan does, for an imposed tie naming a
// term out of range, a relayout or terms of different keys, for two tied
// occurrences of a rule step with different derivations, and for a boundary
// dimension whose contract digits and plan digits are cut in different orders
// (as 2*3 against 3*2).
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<Skeleton>
buildSkeleton(const DerivationUnit &unit, PhysicalMeshOp mesh,
              ArrayRef<StepChoice> choices,
              ArrayRef<SmallVector<unsigned>> imposedTies = {});

// Tie classes to impose beside the rules' (buildSkeleton's `imposedTies`),
// written as classes separated by `;`, each its term indices separated by `,`.
// Empty text is no classes. Fails, with an error from `emitError` that goes on
// with what was expected, on an index that isn't a number.
FailureOr<SmallVector<SmallVector<unsigned>>>
parseImposedTies(StringRef text, function_ref<InFlightDiagnostic()> emitError);

// A derivation and one joint layout per segment of its skeleton, in segment
// order.
struct SegmentPlan {
  SmallVector<StepChoice> choices;
  SmallVector<JointLayout> layouts;

  bool operator==(const SegmentPlan &other) const;
};

// How tensor node `tensor` (a GeneralPlan::tensors index) is held under
// `layouts`: each mask digit on the tensor's digit of the star its segment's
// layout names, and each frozen mesh digit on its batch digit, if the tensor
// carries it.
Holding holdingOf(const DerivationUnit &unit, const Skeleton &skeleton,
                  unsigned tensor, ArrayRef<JointLayout> layouts);

// The two sides of `end`'s relayout: the contract's tensor at the end's
// position, and that tensor held as the boundary tensor is under `layouts`.
// An input end relays from the first to the second, an output end back.
std::pair<TensorAssignment, TensorAssignment>
endAssignments(const DerivationUnit &unit, const Skeleton &skeleton,
               const SegmentGraph::End &end, ArrayRef<JointLayout> layouts);

// `<derivation>|<layout>;<layout>;...`: the derivation as parseStepChoices
// reads it, then per segment its mask digits' entries joined by `,`, each `-`
// or the lowest plan digit of the star.
std::string formatSegmentPlan(const Skeleton &skeleton,
                              const SegmentPlan &plan);

// The plan `text` in formatSegmentPlan's form. Without `skeleton`, only the
// derivation is read, and the text may stop before `|`. With it, the
// derivation must be the skeleton's, and an entry may name any plan digit of
// its star. Fails, with an error from `emitError`, on a malformed derivation,
// a wrong count of layouts or entries, a plan digit no star of the segment
// has, a star whose extent isn't its mask digit's, a star of a frozen batch
// digit, and a star held twice.
FailureOr<SegmentPlan>
parseSegmentPlan(StringRef text, const Skeleton *skeleton,
                 function_ref<InFlightDiagnostic()> emitError);

// A segment plan placed for the manifest: its terms laid out as lowerPlan
// reads them, and its end relayouts as (from, to) pairs, as PlacedFlatPlan has
// them.
//
// The terms, and the lowering ops of all but the dfts, are ops of the
// skeleton's derivation IR, which `materialized.derivationIR` does not own
// (it is null). The placed plan is therefore valid only while its skeleton
// lives. The plan's key and derivation are unset; no reader of a placed
// segment plan needs them.
struct PlacedSegmentPlan {
  // The unit's op, where errors about the plan are emitted.
  Operation *op = nullptr;
  MaterializedPlan materialized;
  std::pair<TensorAssignment, TensorAssignment> enter, leave;
};

// `plan`, a plan of `skeleton` (parseSegmentPlan), laid out term by term at
// the holdings it gives each tensor node (holdingOf), with the unit's ends at
// endAssignments.
//
// Only a chain of one-input, one-output terms that starts and ends with a
// term other than a relayout is placed, since MaterializedPlan and the
// manifest's lowering assume one. Fails, with an error at the unit's op, for
// any other derivation (naming the first term with several inputs or outputs),
// and for a term that doesn't admit its assignment.
FailureOr<PlacedSegmentPlan> placeSegmentPlan(const DerivationUnit &unit,
                                              const Skeleton &skeleton,
                                              const SegmentPlan &plan);

// A flat plan as a segment plan.
struct FlatPlanConversion {
  DerivationUnit unit;
  Skeleton skeleton;
  SegmentPlan plan;
  // The flat plan's position each plan digit is on, where it is one
  // (FlatPlanShape::positionAtoms).
  DenseMap<PlanDigit, Position> positionOf;
  // Per tensor node, how the flat plan holds it (holdingAt), on the general
  // plan's digits.
  SmallVector<Holding> flatHoldings;
};

// `plan`, which materializeFlatPlan accepts, as a segment plan of the general
// unit of `flatUnit`'s op: the block derivation of its run ends, as
// buildFlatPlanShape nests it, with each run's segment holding the stars of
// the run's layout positions. Fails, with an error at the unit's op, when
// the general unit or skeleton does (getDerivationUnit, buildSkeleton).
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<FlatPlanConversion> fromFlatPlan(const FlatPlanUnit &flatUnit,
                                           const FlatPlan &plan);

// Checks `converted` against `placed`, the flat plan it was converted from
// as materializeFlatPlan places it: every tensor node's holding, plan digit by
// plan digit, and both ends. Fails, with an error at the unit's op naming the
// first difference.
//
// Holdings are compared instead of term assignments because the two layouts of
// a term's tensor differ in batch order: a flat plan puts the unit's batch
// after the term's own batch, one dimension per batch dimension, while
// assignGeneralTerm gives each batch digit its own dimension in the tensor's
// digit order.
LogicalResult checkFlatPlanAgreement(const FlatPlanConversion &converted,
                                     const PlacedFlatPlan &placed);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SEGMENT_PLAN_H
