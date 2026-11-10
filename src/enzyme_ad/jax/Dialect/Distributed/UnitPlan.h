#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H

#include "DerivationCache.h"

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
// - takes the key's frontier strings that dominate the contract's string
//   (contractString), in frontier order;
// - for each in turn, materializes the derivation witnessing it into
//   derivation IR and places the contract's mesh digits on each of its tensors
//   (see placeTerms in UnitPlan.cpp), and stops at the first whose terms all
//   admit their assignments.
//
// Dominance looks at the key's strings only, so a dominating string can still
// fail to place (it ignores the unit's peeled batch axes and the placement
// rule); a later dominating string may place. The plan is cost-blind: it is
// the first dominating string that places, not the cheapest.

// What a plan records, value-only: everything in it stays valid as long as the
// context's DerivationCache, which lives on the dialect.
struct Plan {
  // The refined key, and the index of the chosen string in its frontier.
  KeyId key;
  unsigned frontierIndex;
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

// A plan together with its derivation IR, which the plan's terms live in.
struct MaterializedPlan {
  Plan plan;
  // The contract's string and the chosen string, on the key's axes.
  CanonicalString contract;
  CanonicalString chosen;
  // The derivation, printed step by step (printStep), children in brackets.
  std::string derivationText;
  // The instance the derivation was materialized into, holding the terms.
  OwningOpRef<func::FuncOp> derivationIR;
  // Per term, in IR order, the op its kind's base case lowers at the term's
  // assignment: the term itself, or for a dft a copy whose roles also list the
  // batch dimensions (a dft's base case reads its batch from its roles),
  // held in `batchedTerms`.
  SmallVector<Operation *> loweringOps;
  OwningOpRef<func::FuncOp> batchedTerms;
};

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

// The plan of the unit whose one body op is `op`, at `contract`
// (assignmentFromIR of `op`). Fails, with an error at `op`, when no frontier
// string dominates the contract ("no derivation of <kind> admits this
// contract"), when the operator has no derivation rules, or when no dominating
// string's derivation places ("no derivation of <kind> places this contract",
// listing why each failed).
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<MaterializedPlan> choosePlan(Operation *op,
                                       const TermAssignment &contract);

// A short form of `tensor` for printing: per dimension, its digit extents, a
// held digit suffixed `@<mesh digit>`, e.g. `(2@0 2@1 4)(2)`.
std::string describeTensorPlacement(const TensorAssignment &tensor);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H
