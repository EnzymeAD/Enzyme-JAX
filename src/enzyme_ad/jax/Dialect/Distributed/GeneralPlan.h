#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GENERAL_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GENERAL_PLAN_H

#include "UnitPlanPlacement.h"

#include <string>

namespace mlir::enzyme::distributed {

// General plans: a derivation of any registered operator, chosen step by
// step, with every tensor node of its derivation IR held explicitly. Unlike
// choosePlan, nothing is derived from a contract, and terms may have several
// inputs and outputs.
//
// - The derivation is materialized into an instance of the operator's own
//   description, batch included: its key's derivation is spliced into the
//   instance's term, and the batch reaches the spliced terms by dependence.
// - Plan digits are the atoms of the derivation IR, each cut into its primes,
//   so a mesh digit of a prime extent holds one plan digit.
// - The mesh digits are each physical axis's primes, nondecreasing
//   major-first; the mask digits are those of extent at least 2.

// One step of a derivation, as the user chooses it: the base step, or choice
// `choice` (in the rule's own order) of the rule named `rule`.
struct StepChoice {
  // Empty for the base step.
  std::string rule;
  unsigned choice = 0;
};

// Parses a derivation written as its steps in pre-order, separated by `,`:
// each step is `base`, `<rule>` (its choice 0) or `<rule>:<choice>`, and a
// rule step is followed by the derivations of its terms in IR order. Fails,
// with an error from `emitError`, on an empty step or a choice that isn't a
// number.
FailureOr<SmallVector<StepChoice>>
parseStepChoices(StringRef text, function_ref<InFlightDiagnostic()> emitError);

// The tie classes (DerivationRule::ties) that rule step `step` declares over
// its occurrences, as occurrence indices. Empty for a rule without ties.
SmallVector<SmallVector<unsigned>> getStepTies(BottomUpExpander &expander,
                                               StepRef step);

// The derivation of `key` that `choices` spell (parseStepChoices). Fails,
// with an error at `loc`, when a rule isn't one of its key's kind, a choice
// isn't one its key keeps (every choice, at stride 1), or the choices end
// early or go on after the derivation.
FailureOr<Derivation> buildDerivation(BottomUpExpander &expander, KeyId key,
                                      ArrayRef<StepChoice> choices,
                                      Location loc);

// Appends to `choices` the steps of `derivation`, a derivation of a related
// key of the same operator (a refined or batch-peeled key), re-expressed as
// steps of `key`: each rule step maps to the step of `key` with the same rule
// and choice attribute, and each child recurses on the matching child key. A
// leaf appends the base step. Fails when `key` has no such step or the step
// has a different number of children.
LogicalResult translateDerivation(BottomUpExpander &expander,
                                  const Derivation &derivation, KeyId key,
                                  SmallVector<StepChoice> &choices);

// A derivation of one operator, materialized.
struct GeneralPlan {
  // A module holding a copy of the mesh and the function the derivation IR
  // is in, so that terms resolve the mesh symbol (getAssignmentMesh).
  OwningOpRef<ModuleOp> module;
  func::FuncOp derivationIR;
  std::string derivationText;
  // In IR order. Each term is a base step of the derivation; `producers[i]`
  // prints the rule step whose term terms[i] is, or is `operator` when the
  // derivation is the base step alone.
  SmallVector<GrammarTermOp> terms;
  SmallVector<std::string> producers;
  SmallVector<std::string> keys;
  // Every tensor node, in IR order.
  SmallVector<DerivationTensorOp> tensors;
  // The operator's own roles, and the tensor nodes at its input and output
  // positions: the derivation's boundary inputs and the tensors it returns.
  // Operator axis i is instance root i, whose plan digits are
  // `digits.rootAtoms[i]`.
  OperatorAxesAttr operatorRoles;
  SmallVector<DerivationTensorOp> inputs, outputs;
  PlanDigits digits;
  TermMesh mesh;
  // The mesh digits of extent at least 2, as indices into `mesh.digits`.
  SmallVector<size_t> maskDigits;
};

// The derivation of `op` (an op that recognizeRegistered describes, a
// program-form term included) that `choices` spell, on `mesh`. Fails, with
// an error at `op`, as buildDerivation does.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<GeneralPlan> materializeGeneralPlan(Operation *op,
                                              PhysicalMeshOp mesh,
                                              ArrayRef<StepChoice> choices);

// The assignment of `term` of `plan` when each of its tensor nodes is held as
// `holdingOf` gives, each tensor position laid out over its view
// (getGeneralTermViews). With one input and one output this is assignTerm's
// layout.
TermAssignment
assignGeneralTerm(const GeneralPlan &plan, GrammarTermOp term,
                  function_ref<const Holding &(DerivationTensorOp)> holdingOf);

// The dimensions assignGeneralTerm lays `term`'s tensors out over, as plan
// digits: per tensor position, inputs then outputs, its role dimensions, then
// one dimension per batch digit it carries (in its own digit order on an
// input, and on an output in the order its inputs carry them, so that a batch
// digit is at the same place on both sides). A digit's place (dimension, index)
// in a view is its place in the tensor's assignment, so a view names each digit
// of the assignment by its plan digit, whatever the holdings.
SmallVector<PlanView> getGeneralTermViews(const GeneralPlan &plan,
                                          GrammarTermOp term);

// The batch digits of `term`'s input `position`, in the input's digit order:
// the dimensions its assignment lists after its role dimensions
// (assignGeneralTerm).
SmallVector<PlanDigit> getInputBatchDigits(const GeneralPlan &plan,
                                           GrammarTermOp term,
                                           int64_t position);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GENERAL_PLAN_H
