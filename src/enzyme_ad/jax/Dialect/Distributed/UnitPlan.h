#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UNIT_PLAN_H

#include "DerivationCache.h"

#include <array>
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

  // How the plan is lowered and priced, once placed (placeChain).
  // - Per term, in IR order, alongside `plan`'s kinds and assignments: the
  //   term in the derivation IR, which its kind's base case lowers at its
  //   assignment, and the views of its input and output (the dimensions of
  //   its assignment's tensors: its role dimensions, then its batch).
  // - The views of the contract's input and output: each contract digit is
  //   the plan digits it stands for, none for a digit of extent 1.
  SmallVector<GrammarTermOp> terms;
  SmallVector<std::array<PlanView, 2>> termViews;
  std::array<PlanView, 2> boundaryViews;
  SmallVector<uint64_t> digitExtents;
};

// One term of a unit's plan, other than a relayout, with the views its kernel
// takes and yields (UnitTermKernel.h). The manifest builds that kernel, and
// pricing prices it.
struct UnitTerm {
  // The term in its plan's derivation IR.
  GrammarTermOp term;
  // Per tensor position (inputs, then outputs), the term's view of it: its
  // assignment's dimensions, role dimensions first.
  SmallVector<PlanView> views;
  // The views its kernel takes each operand in and yields each result in. The
  // kernel converts between them and the term's own views by reshapes and
  // transposes, its glue; a position whose two views agree has none.
  SmallVector<PlanView> argumentViews, resultViews;
  // The extents of the plan's digits, which the plan owns.
  ArrayRef<uint64_t> digitExtents;

  size_t numInputs() const { return argumentViews.size(); }
  // The view its kernel takes or yields tensor position `position` in.
  const PlanView &kernelView(size_t position) const {
    return position < numInputs() ? argumentViews[position]
                                  : resultViews[position - numInputs()];
  }
};

// Per term of a plan, its unit term; none for a relayout.
using UnitTerms = SmallVector<std::optional<UnitTerm>, 0>;

// A plan placed for the manifest: its terms at their assignments and its
// tensor nodes in their node views, wired by reads. lowerPlan
// (ManifestUnits.cpp) builds a kernel per term other than a relayout and an
// edge per relayout and per end that moves something, and pricing builds the
// same kernels (getUnitTerms).
//
// A tensor node is one value between the unit's kernels, a global tensor in
// its node view, the first of these that applies:
// - a boundary tensor: the contract's view of its position, since the program
//   around the unit fixes its type;
// - the output of a relayout: the relayout's output view;
// - a tensor a relayout reads: the relayout's input view, since an edge
//   carries no glue;
// - any other: its producer's view of that output.
// Every reader converts the node's value to its own view in its kernel. Node
// views depend on the derivation alone, not on where the plan holds its
// tensors, so a term's kernel is a function of its term and its assignment.
struct PlacedPlan {
  struct Term {
    // The term in its plan's derivation IR, and its assignment.
    GrammarTermOp term;
    TermAssignment assignment;
    // Per tensor position (inputs, then outputs): its view (its assignment's
    // dimensions: its role dimensions, then its batch dimensions), and its
    // tensor node.
    SmallVector<PlanView> views;
    SmallVector<unsigned> nodes;

    size_t numInputs() const { return GrammarTermOp(term).getInputs().size(); }
  };
  // A tensor node: a unit operand or a term's output.
  struct Node {
    PlanView view;
    // The terms reading it, with the input position each reads it at, in IR
    // order.
    SmallVector<std::pair<unsigned, unsigned>> readers;
  };
  // A boundary tensor, which the unit relays from the contract (an input) or
  // to it (an output). Its relayout moves something when its two sides
  // differ.
  struct End {
    // The boundary position: the inputs, then the outputs.
    size_t position = 0;
    bool isOutput = false;
    unsigned node = 0;
    // The contract's tensor, and that tensor held as the plan holds the
    // boundary tensor.
    TensorAssignment contract, held;

    bool moves() const;
  };
  // Terms in derivation IR order, which is a topological order.
  SmallVector<Term, 0> terms;
  SmallVector<Node, 0> nodes;
  // The inputs, then the outputs.
  SmallVector<End, 0> ends;
  // The extents of the plan's digits, which the plan's source owns along with
  // its derivation IR.
  ArrayRef<uint64_t> digitExtents;

  size_t numInputEnds() const;
  // Whether the plan is a chain: one input and one output, and each term has
  // one input and one output and reads the tensor the term before it writes.
  bool isChain() const;
};

// `plan`, choosePlan's chain, as a placed plan, valid while `plan` lives. Its
// derivation starts and ends at the contract, so its ends move nothing.
PlacedPlan placeChain(const MaterializedPlan &plan);

// Why the manifest can't lower `plan`'s relayouts, or none when it can. Each
// of these is refused as not yet implemented, and no registered rule makes
// one:
// - a relayout next to another edge: one reading or writing a boundary
//   tensor, whose end may be an edge, or one reading or read first by another
//   relayout. Two edges back to back need an anchor between them that
//   declares the tensor's layout;
// - a relayout right after another in IR order: a sparse entry lists its
//   relayouts in order without what each reads, so check-parts couldn't tell
//   two edges from a run lowerPlan merges into one;
// - a relayout reading its input in another view than its input node's (two
//   relayouts reading one tensor in different views): an edge carries no
//   glue, so it needs a kernel holding only glue.
// It reads the plan's views and wiring only, so a skeleton's plans share it.
std::optional<std::string> getRelayoutRejection(const PlacedPlan &plan);

// The unit terms of `plan`'s terms, each taking its inputs in their nodes'
// views and yielding its outputs in theirs. Reads only the plan's views and
// wiring, not its assignments. `plan`'s relayouts must be lowerable
// (getRelayoutRejection). The unit terms are valid while `plan`'s source
// lives.
UnitTerms getUnitTerms(const PlacedPlan &plan);

// `roles`, the roles of a term, with its batch as axes of their own: the roles
// of the term applied to tensors that carry a batch. `views` are the term's
// views per tensor position (inputs, then outputs), on digits of
// `digitExtents`; a position's dimensions after its role dimensions are its
// batch dimensions. Each batch dimension becomes an axis, one per distinct
// list of digits in order of first appearance, listed as a dimension of every
// position that carries it. A derivation term lists its batch in its
// assignment, after its role dimensions; a program term (ManifestUnits) lists
// it in its roles.
OperatorAxesAttr getBatchedRoles(OperatorAxesAttr roles,
                                 ArrayRef<PlanView> views,
                                 ArrayRef<uint64_t> digitExtents);

// Fails, with an error at `errorLocation`, when the base case of `term`'s kind
// doesn't admit `assignment`. `term` must be of a registered kind.
LogicalResult checkTermAdmits(GrammarTermOp term,
                              const TermAssignment &assignment,
                              Location errorLocation);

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
