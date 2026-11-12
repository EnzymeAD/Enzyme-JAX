#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHAINS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHAINS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include <map>
#include <vector>

namespace mlir::enzyme::distributed {

// Where a key edge holds a factor of a step's digit: the key axis and the
// sub-digits the factor covers.
struct Anchor {
  // The sides of the key whose tensors carry the axis.
  bool onInput = false;
  bool onOutput = false;
  size_t axis = 0;
  // The sub-digits of the factor, as the key's opinion reads them
  // (atomSubDigits), major-first.
  SmallVector<SubDigit> pieces;
};

// The factors of a step's digits that move together through the step: a
// connected component over the step's links.
//
// Every factor of every digit is in exactly one chain. A factor that no link
// touches is a chain of its own.
//
// The key's edges anchor some factors, which fixes their layout. The rest are
// free: the ones a plan chooses.
struct Chain {
  // Ordered by digit, then major-first within it.
  SmallVector<DigitSlice> members;
  // The links among the members, in the graph's order, over factors.
  SmallVector<DigitLink> links;
  // The members that are atoms of the key's axes, or runs of them.
  std::map<DigitSlice, Anchor> anchors;

  // The members that no key edge anchors.
  SmallVector<DigitSlice> freeFactors() const;
};

// The chains of `graph`, ordered by their first member. `sides` are the key's
// sides (keySidesOf), and `opinion` gives the anchors their sub-digits.
//
// The cuts that the links put on one digit must form a divisibility chain, and
// no cut may fall inside a sub-digit of an anchored digit. Both are asserted.
std::vector<Chain> chainsOf(const StepGraph &graph, const KeySides &sides,
                            const Opinion &opinion);

// What constrain decides about one factor: the logical position of the key it
// is held as, local (L), or nothing yet.
//
// A position is a run of the key axis's sub-digits, major-first: the pieces an
// anchored factor covers. The two ends of a role that passes a factor through
// (a batch axis on both sides of the key) address the same key axis, so the
// positions a step identifies are always equal runs; meeting them leaves the
// run as it is. Two different runs are never identified.
struct Assignment {
  enum class Kind { Unset, Local, Position };
  Kind kind = Kind::Unset;
  // Position only.
  Run position;

  static Assignment local() { return {Kind::Local, {}}; }
  static Assignment held(Run position) {
    return {Kind::Position, std::move(position)};
  }

  bool operator==(const Assignment &other) const {
    return kind == other.kind && position == other.position;
  }
};

// The meeting of two assignments of one factor.
// - Unset yields the other.
// - Local with a position is Local on an internal factor. On an anchored
//   factor the key holds a position there, which a legal rule application
//   never overrides with Local, so this asserts.
// - Equal positions are one position.
// - Different positions conflict. On an internal factor both become Local. On
//   an anchored factor the step would hold two external positions on one
//   piece, which a legal rule application never does, so this asserts.
Assignment meetAssignments(const Assignment &lhs, const Assignment &rhs,
                           bool anchored);

// The assignment of every member of `chains`, each meeting its priors:
// - the position of its anchor, when it is anchored (the key's input and
//   output ends address the same axis, so there is one);
// - `priors`, which a caller gives for a factor fixed by the parent key or by
//   an earlier choice.
//
// Factors meet only their own priors. Nothing propagates across a link, since
// a link is where a relayout is free to change the layout.
std::map<DigitSlice, Assignment>
constrain(ArrayRef<Chain> chains,
          const std::map<DigitSlice, Assignment> &priors = {});

// Prints the links and chains of each rule step of `key` as `chains of <step>`
// lines, each starting on a new line (see the `chains` option of
// distributed-print-explore). A slice is `d<id>:<extent>` for a whole digit of
// the step and `d<id>[<extent>@<stride>]` for a factor of one. With
// `showAssignments`, each chain also lists the constrain assignment of its
// members from their anchors.
void printChains(raw_ostream &os, BottomUpExpander &expander, KeyId key,
                 const Opinion &opinion, bool showAssignments = false);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHAINS_H
