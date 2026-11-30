#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H

#include "DerivationCache.h"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// The fixed plan of a derivation unit: which derivation of its operator it is
// lowered through, and where every tensor of that derivation is laid out on the
// mesh.
//
// A unit is a singleton kernel whose operator's chosen string differs from its
// base string. Its contract is the assignment its bound slots give the
// operator, which may cut the operator's axes finer than propagation's key did.
// choosePlan:
// - refines the operator's description to the contract's digits and interns
//   it, so the key's axes are the contract's digits;
// - takes the key's base string, if it dominates the contract's string
//   (contractString), then the key's frontier strings that do, in frontier
//   order;
// - for each in turn, materializes the derivation witnessing it into
//   derivation IR and places the contract's mesh digits on each of its tensors
//   (see placeTerms in UnitPlan.cpp), and stops at the first whose terms all
//   admit their assignments.
//
// Dominance looks at the key's strings only, so a dominating string can still
// fail to place (it ignores the unit's peeled batch axes and the placement
// rule); a later dominating string may place. The plan is cost-blind: it is
// the first dominating string that places, not the cheapest. The base string
// goes first because it is the operator itself: a contract it admits needs no
// derivation, and its plan is one term.

// What a plan records, value-only: everything in it stays valid as long as the
// context's DerivationCache, which lives on the dialect.
struct Plan {
  // The refined key, and the index of the chosen string in its frontier; none
  // when the chosen string is the key's base string, whose derivation is the
  // base step alone.
  KeyId key;
  std::optional<unsigned> frontierIndex;
  // The chosen string's witness.
  Derivation derivation;
  // Per term of the materialized derivation, in IR order, its kind and its
  // assignment. Each tensor position of a term is laid out over the term's
  // role dimensions in role order, then one dimension per batch digit the
  // tensor carries beyond its roles (in the tensor's digit order), then the
  // unit's own batch dimensions (the ones its key peels) in the contract's
  // order.
  SmallVector<std::string> kinds;
  std::vector<TermAssignment> assignments;
};

// A tensor of a plan seen through one grouping of its digits: per dimension,
// the plan digits it consists of, major-first. A plan digit is an atom of the
// plan's derivation IR or a digit of the unit's own batch; its extent is
// MaterializedPlan::digitExtents[digit]. Two views of one tensor list the same
// digits, so converting between them is a reshape and a transpose.
using PlanView = SmallVector<SmallVector<size_t>>;

// A plan together with its derivation IR, which the plan's terms live in.
struct MaterializedPlan {
  Plan plan;
  // The contract's string as read, on the key its own digits refine the
  // operator to (not the prime key the plan is placed on).
  CanonicalString contract;
  // The chosen frontier string, on the plan's key (the prime refinement).
  CanonicalString chosen;
  // The derivation, printed step by step (printStep), children in brackets.
  std::string derivationText;
  // The instance the derivation was materialized into, holding the terms.
  OwningOpRef<func::FuncOp> derivationIR;
  // Per term, in IR order, the op its kind's base case lowers at the term's
  // assignment: the term itself, or for a kind whose base case reads its
  // batch from its roles (GrammarKindEntry::batchInRoles) a copy whose roles
  // also list the batch dimensions, held in `batchedTerms`.
  SmallVector<Operation *> loweringOps;
  OwningOpRef<func::FuncOp> batchedTerms;

  // How the manifest lays the plan out as program tensors (ManifestUnits.cpp).
  // - Per term, in IR order: the term in the derivation IR, the views of its
  //   input and output (the dimensions of its assignment's tensors), and the
  //   extents of its batch dimensions, which follow its role dimensions
  //   (getBatchedRoles).
  // - The views of the contract's input and output: each contract digit is
  //   the plan digits it stands for, none for a digit of extent 1.
  SmallVector<GrammarTermOp> terms;
  SmallVector<std::array<PlanView, 2>> termViews;
  SmallVector<SmallVector<int64_t>> batchExtents;
  std::array<PlanView, 2> boundaryViews;
  SmallVector<uint64_t> digitExtents;
};

// `roles`, the roles of a one-input, one-output term, with one both-sided axis
// of each of `batchExtents` appended to its axes and, in order, as dimensions
// after its own on both sides: the roles of the term applied to tensors that
// carry a batch.
OperatorAxesAttr getBatchedRoles(OperatorAxesAttr roles,
                                 ArrayRef<int64_t> batchExtents);

// A copy of the single-input `term` with the batched roles of `batchExtents`
// (getBatchedRoles), built at `builder`, for a kind whose base case reads its
// batch from its roles (GrammarKindEntry::batchInRoles).
GrammarTermOp buildBatchedTerm(OpBuilder &builder, GrammarTermOp term,
                               ArrayRef<int64_t> batchExtents);

// Batched copies of terms (buildBatchedTerm), one per term and batch
// extents, built into a scratch function the memo owns. A copy depends on
// nothing else, so callers that only ask whether a term admits an assignment
// and drop the lowering op can share one copy across placements instead of
// building one each time. The terms must outlive the memo, which is keyed by
// their addresses.
class BatchedTermMemo {
public:
  GrammarTermOp get(GrammarTermOp term, ArrayRef<int64_t> batchExtents);

private:
  OwningOpRef<func::FuncOp> scratch;
  std::map<std::pair<Operation *, SmallVector<int64_t>>, GrammarTermOp> copies;
};

// The operation to lower `term`'s base case on at `assignment`: the term, or
// its batched copy when its kind reads its batch from its roles
// (GrammarKindEntry::batchInRoles), from `batchedCopies` when given and
// otherwise built at `builder` (buildBatchedTerm). Fails, with an error at
// `errorLocation`, when the kind's base case doesn't admit the assignment.
// `term` must be of a registered kind.
FailureOr<Operation *>
prepareLoweringOp(OpBuilder &builder, GrammarTermOp term,
                  ArrayRef<int64_t> batchExtents,
                  const TermAssignment &assignment, Location errorLocation,
                  BatchedTermMemo *batchedCopies = nullptr);

// The string of `contract` on the axes of the key that `refined`'s axes went
// to through `axisMap` (as internKey returns it); `keyExtents` are the key
// axes' extents. `refined` must have one axis per digit of extent above 1 of
// the contract, which refineAxes to the contract's digits gives.
// - Each key axis is one piece: a class per mesh digit holding its digit, or
//   local.
// - Classes of distinct mesh digits overlap, since distinct mesh digits are
//   distinct assignments.
// - Peeled batch axes aren't key axes and don't appear.
// Fails, with an error at `op`, when an axis doesn't line up with one contract
// digit or is held by different mesh digits on different tensors.
FailureOr<CanonicalString> contractString(Operation *op,
                                          const GrammarDescription &refined,
                                          ArrayRef<KeyAxisRef> axisMap,
                                          ArrayRef<uint64_t> keyExtents,
                                          const TermAssignment &contract);

// `contract` on the prime mesh: each mesh digit factored into its primes,
// nondecreasing major-first (the strides continue from the digit's own, minor
// digit last), and every tensor digit a mesh digit holds split into the same
// primes, each held by its prime mesh digit. A mesh digit of extent 1 is kept.
// Unheld digits and the device-to-tile map are unchanged. choosePlan places a
// plan on this, so a held digit rides atoms of any prime extent.
TermAssignment refineToPrimeMesh(const TermAssignment &contract);

// `contract`, whose mesh is prime (refineToPrimeMesh), with every digit cut
// into its primes, major-first. Held digits stay whole.
TermAssignment refineToPrimeDigits(const TermAssignment &contract);

// Warns, once per unit and digit, that `contract` has a mesh digit whose extent
// is not a power of two: plans split it into nondecreasing primes (a mixed
// radix is not supported). Every plan source that reads a unit's contract warns
// through this.
void warnNonPowerOfTwoDigits(Operation *op, const TermAssignment &contract);

// The plan of the unit whose one body op is `op`, at `contract`
// (assignmentFromIR of `op`). Fails, with an error at `op`, when neither the
// base string nor any frontier string dominates the contract ("no derivation of
// <kind> admits this contract"), when the operator has no derivation rules, or
// when no dominating string's derivation places ("no derivation of <kind>
// places this contract", listing why each failed).
//
// The plan is placed on the prime mesh (refineToPrimeMesh), so its
// assignments' mesh digits are the primes of `contract`'s; the contract as
// read stays the unit's boundary, which the prime form leaves an identity. A
// mesh digit that isn't a power of two warns at `op`: mixed radices aren't
// supported, and the plan goes on with its nondecreasing primes.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<MaterializedPlan> choosePlan(Operation *op,
                                       const TermAssignment &contract);

// A short form of `tensor` for printing: per dimension, its digit extents, a
// held digit suffixed `@<mesh digit>`, e.g. `(2@0 2@1 4)(2)`.
std::string describeTensorPlacement(const TensorAssignment &tensor);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H
