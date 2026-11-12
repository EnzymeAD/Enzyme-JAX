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

// Prints the links and chains of each rule step of `key` as `chains of <step>`
// lines, each starting on a new line (see the `chains` option of
// distributed-print-explore). A slice is `d<id>:<extent>` for a whole digit of
// the step and `d<id>[<extent>@<stride>]` for a factor of one.
void printChains(raw_ostream &os, BottomUpExpander &expander, KeyId key,
                 const Opinion &opinion);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHAINS_H
