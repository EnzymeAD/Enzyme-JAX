#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_PLACEMENT_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_PLACEMENT_H

#include "UnitPlan.h"

namespace mlir::enzyme::distributed {

// Building blocks for turning a materialized derivation into a
// MaterializedPlan: reading the derivation as plan digits, taking the
// contract's ends as holdings, and laying out each term at its holdings.
// Intended for plan sources (choosePlan and others), not general callers.
// How choosePlan passes holdings from term to term is "The placement rule" in
// UnitPlan.cpp, which placeTermsOnce follows.

// Per tensor position (inputs, then outputs), per dimension, per digit of the
// contract: the axis of the refined description it is, or nullopt for a digit
// of extent 1, which no axis stands for.
using ContractAxes =
    SmallVector<SmallVector<SmallVector<std::optional<int64_t>>>>;

// Lines each contract digit up with the axis of `refined` it is: refined to
// the contract's digits, each dimension's axes of extent above 1 are its
// digits of extent above 1, in order.
FailureOr<ContractAxes> alignContractAxes(Operation *op,
                                          const GrammarDescription &refined,
                                          const TermAssignment &contract);

// `description` refined to the digits of `contract`'s tensors (refineAxes).
FailureOr<RefinedAxes>
refineToContractDigits(const GrammarDescription &description,
                       const TermAssignment &contract);

// Prints `derivation` step by step (printStep), children in brackets.
void printDerivation(raw_ostream &os, BottomUpExpander &expander,
                     const Derivation &derivation);

// A derivation of a key materialized into derivation IR: the func holding its
// terms, and the axes of the instance's roots, one per key axis, as
// readPlanDigits takes them.
struct MaterializedDerivation {
  OwningOpRef<func::FuncOp> func;
  SmallVector<Value> rootAxes;
};

// `derivation`, a derivation of `key`, materialized into a fresh instance of
// the key (buildInstance).
MaterializedDerivation materializeDerivation(BottomUpExpander &expander,
                                             KeyId key,
                                             const Derivation &derivation);

// One piece of a tensor digit that splitTensorDigits cuts: its extent, and the
// mesh digit holding it.
struct DigitPiece {
  int64_t extent;
  std::optional<size_t> meshDigit;
};

// The pieces, major-first, of a digit of `extent` held by `held` (nullopt when
// local). A digit kept whole is one piece.
using DigitSplitter = function_ref<SmallVector<DigitPiece>(
    int64_t extent, std::optional<size_t> held)>;

// `tensor` with each digit replaced by its pieces (`piecesOf`), on a mesh of
// `numMeshDigits` digits. Each piece's mesh digit holds it, and a local
// digit's pieces take its place in the local order. A mesh digit that no piece
// names holds nothing in the result.
TensorAssignment splitTensorDigits(const TensorAssignment &tensor,
                                   size_t numMeshDigits,
                                   DigitSplitter piecesOf);

// A digit of a plan: an atom of its derivation IR (ids 0 to numAtoms - 1), or a
// digit of the unit's own batch, which its key peels and the derivation IR
// doesn't see (numAtoms + its peeled number).
using PlanDigit = size_t;

// Which mesh digit holds each plan digit on one tensor; nullopt for local.
using Holding = SmallVector<std::optional<size_t>>;

// The plan's derivation IR read as digits.
struct PlanDigits {
  SmallVector<uint64_t> extents;
  size_t numAtoms = 0;
  // Per key axis, the atoms of its instance root, major-first.
  SmallVector<SmallVector<PlanDigit>> rootAtoms;
  // The unit's batch dimensions as the contract's input lays them out, each
  // its peeled digits major-first. Every tensor of the plan carries them.
  SmallVector<SmallVector<PlanDigit>> unitBatchDims;
  // Per tensor node, its atoms in its natural order: its factors' atoms in
  // factor order, major-first.
  DenseMap<Operation *, SmallVector<PlanDigit>> tensorAtoms;
  // Per term and tensor position (inputs, then outputs), the atoms of each of
  // its role dimensions, major-first.
  DenseMap<Operation *, SmallVector<SmallVector<SmallVector<PlanDigit>>>>
      roleDims;

  // Cuts atom `atom` into a major part of extent `topExtent` (which keeps the
  // id) and a minor part of the rest (a new atom, numbered after the others),
  // in every tensor, root and role dimension that lists it. Batch digits are
  // renumbered to stay after the atoms.
  void splitAtom(PlanDigit atom, uint64_t topExtent);

  // The digits of all of the unit's batch dimensions, major-first.
  SmallVector<PlanDigit> unitBatchDigits() const;
  // Every digit `tensor` holds: the unit's batch, then its atoms.
  SmallVector<PlanDigit> naturalOrder(Operation *tensor) const;
};

// Reads `func`, the derivation IR the plan was materialized into, whose
// instance roots are the axes `rootAxes` (one per key axis). Atoms of extent 1
// are left out.
PlanDigits readPlanDigits(func::FuncOp func, ArrayRef<Value> rootAxes,
                          const GrammarDescription &refined,
                          ArrayRef<KeyAxisRef> axisMap,
                          const ContractAxes &aligned);

// The plan digits of the contract's digit at `place` of tensor position
// `position`: the atoms of its key axis's root, or its peeled batch digit.
SmallVector<PlanDigit> digitsOfContractPlace(const PlanDigits &digits,
                                             const ContractAxes &aligned,
                                             ArrayRef<KeyAxisRef> axisMap,
                                             size_t position, DigitPlace place);

// The holding of a boundary tensor, from the contract.
FailureOr<Holding> placeBoundary(Operation *op, const PlanDigits &digits,
                                 const ContractAxes &aligned,
                                 ArrayRef<KeyAxisRef> axisMap, size_t position,
                                 const TensorAssignment &tensor);

// The derivation as a chain of single-input, single-output terms, with each
// tensor node's consumer.
struct TermChain {
  SmallVector<GrammarTermOp> terms;
  DenseMap<Operation *, GrammarTermOp> consumer;
  DerivationTensorOp input, output;
};

// Reads `func`'s derivation as a TermChain. Emits an error at `op` and fails
// when the derivation isn't a chain of single-input, single-output terms.
FailureOr<TermChain> readChain(Operation *op, func::FuncOp func);

// Whether `term` only moves data between layouts (kind "relayout").
bool isRelayout(GrammarTermOp term);

// The dimensions of one tensor position of a term, as plan digits: its role
// dimensions, one dimension per batch atom in `batchAtoms` order, the unit's
// batch dimensions.
PlanView termDimensions(const PlanDigits &digits,
                        ArrayRef<SmallVector<PlanDigit>> roleDims,
                        ArrayRef<PlanDigit> batchAtoms);

// What assignTerm gives a one-input, one-output `term` whatever its holdings:
// the views of its input and output (termDimensions, with its batch atoms its
// input's atoms outside its roles), and the extents of its batch dimensions.
// Requires `term` to be in `digits.roleDims`.
struct TermViews {
  std::array<PlanView, 2> views;
  SmallVector<int64_t> batchExtents;
};
TermViews getTermViews(const PlanDigits &digits, GrammarTermOp term);

// getUnitTerms of a plan given field by field: its terms in IR order, each
// with its views and batch extents, the views of its contract's input and
// output, and its digit extents.
UnitTerms getUnitTerms(ArrayRef<GrammarTermOp> terms,
                       ArrayRef<std::array<PlanView, 2>> termViews,
                       ArrayRef<SmallVector<int64_t>> batchExtents,
                       const std::array<PlanView, 2> &boundaryViews,
                       ArrayRef<uint64_t> digitExtents);

// The assignment of a tensor with `dimensions`, holding `holding`.
TensorAssignment layOutTensor(const PlanDigits &digits,
                              const PlanView &dimensions,
                              const Holding &holding, const TermMesh &mesh);

// Lays `term` out with its input held as `inputHolding` and its output as
// `outputHolding`, and appends it to `materialized`'s per-term fields: its
// kind and assignment, the term, its views and its batch extents. Its batch
// atoms are its input's atoms outside its roles. Fails, with an error at `op`,
// when the term doesn't admit its assignment.
//
// Requires `term` to be in `digits.roleDims`.
LogicalResult assignTerm(Operation *op, MaterializedPlan &materialized,
                         const PlanDigits &digits, GrammarTermOp term,
                         const Holding &inputHolding,
                         const Holding &outputHolding, const TermMesh &mesh);

// Completes `materialized` once every term is assigned: the plan digits'
// extents, and the views of the contract's input and output, each contract
// digit as the plan digits it stands for. Call it once per plan: it appends
// to `materialized.boundaryViews`.
void finishPlacement(MaterializedPlan &materialized, const PlanDigits &digits,
                     const ContractAxes &aligned, ArrayRef<KeyAxisRef> axisMap,
                     const TermAssignment &contract);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_PLACEMENT_H
