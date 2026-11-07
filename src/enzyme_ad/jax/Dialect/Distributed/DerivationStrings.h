#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_STRINGS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_STRINGS_H

#include "DerivationExpander.h"

#include <optional>
#include <utility>

namespace mlir::enzyme::distributed {

// A string is the shape of an operator's achievable union (class) and conflict
// (overlap) relation over its labels: which pieces must share a sharding
// assignment and which must not, independent of what the labels are called.
//
// - A string covers a set of labels: a key's axes, or a step's digits. Each
//   label is cut into pieces, major-first.
// - Pieces of one class are unioned, so one assignment covers them all.
// - Two overlapping classes can't take the same assignment.
// - A local piece is never sharded. Local is the only fixed identity; a class
//   exists only through the pieces and overlaps that mention it.
//
// Tensor uses aren't part of a string. The axes a tensor shares with a term,
// and the roles mapping a term's axes to a tensor's positions, turn into
// unions and overlaps while deriving.

struct StringPiece {
  uint64_t extent;
  // None for a local piece.
  std::optional<unsigned> stringClass;

  bool operator==(const StringPiece &other) const {
    return extent == other.extent && stringClass == other.stringClass;
  }
};

// A string in canonical form, immutable and free of any context, so strings
// differing only in the names of their classes are equal.
class CanonicalString {
public:
  using Label = size_t;
  using Overlap = std::pair<unsigned, unsigned>;

  // Canonicalizes:
  // - labels ascending (and distinct);
  // - classes numbered by first appearance over them;
  // - adjacent local pieces coalesced, extent-1 pieces dropped;
  // - overlaps kept only between classes that still have a piece and share a
  //   factor of their extents, each once.
  // Pieces of one label always overlap, since merging two digits of one axis
  // would be a diagonal, so those overlaps are added here.
  //
  // Callers must give the pieces of one class equal extents, and at most one
  // piece of a label per class.
  static CanonicalString get(SmallVector<Label> labels,
                             SmallVector<SmallVector<StringPiece>> pieces,
                             ArrayRef<Overlap> overlaps);

  ArrayRef<Label> getLabels() const { return labels; }
  // The pieces of the label at `index` in getLabels().
  ArrayRef<StringPiece> getPieces(size_t index) const { return pieces[index]; }
  // The product of the label's pieces.
  uint64_t getLabelExtent(size_t index) const;
  // Sorted, each with its smaller class first.
  ArrayRef<Overlap> getOverlaps() const { return overlaps; }

  bool operator==(const CanonicalString &other) const {
    return labels == other.labels && pieces == other.pieces &&
           overlaps == other.overlaps;
  }
  bool operator!=(const CanonicalString &other) const {
    return !(*this == other);
  }

  void print(raw_ostream &os) const;

private:
  SmallVector<Label> labels;
  SmallVector<SmallVector<StringPiece>> pieces;
  SmallVector<Overlap> overlaps;
};

// Everything a derivation traversal does with strings. A traversal treats
// `Value` as opaque and goes through these operations only.
struct StringDomain {
  using Value = CanonicalString;

  // The string of `key`'s base step, on its key axes. An axis the base case
  // shards by itself gets its own class and any other is local, since a
  // string claims only what its own derivation satisfies. Axes sharing a
  // tensor overlap.
  static Value terminal(const PropagationKey &key);

  // Lifts a value on key axes onto a step's digits: `axisDigits` gives each
  // key axis its digits, major-first. Pieces cut at the digits' borders where
  // those nest, and whatever doesn't align is local.
  static Value relabel(const Value &value,
                       ArrayRef<SmallVector<DigitId>> axisDigits,
                       ArrayRef<uint64_t> digitExtents);

  // The tensor rule: the given digits, on one tensor, stay mutually distinct.
  static Value overlap(ArrayRef<DigitId> digits,
                       ArrayRef<uint64_t> digitExtents);

  // The meet: what both strings admit, on the union of their labels. It adds
  // no constraint of its own, and never fails: a class that ends up
  // overlapping itself, or a stretch of a label whose factorings don't align,
  // is local.
  static Value combine(const Value &lhs, const Value &rhs);

  // Removes labels. A class survives through its other pieces, with its
  // overlaps. Otherwise it was only constrained by what is gone, and can
  // always be local.
  static Value hide(const Value &value, ArrayRef<DigitId> digits);

  // The value on a key's axes: `external` gives each key axis its digits,
  // major-first. Every other digit is hidden. The tensors of the step must be
  // combined in first: they give every external digit a label, and their
  // overlaps keep two digits of one key axis out of one class.
  static Value finish(const Value &value,
                      ArrayRef<SmallVector<DigitId>> external);

  // Whether every assignment `rhs` admits, `lhs` admits too, so that `rhs` can
  // be pruned. Equal strings dominate each other, and each of two strings
  // admitting something the other doesn't dominates neither. Both must cover
  // the same labels.
  static bool dominates(const Value &lhs, const Value &rhs);

  // A total order, best first: less local extent, then fewer merges (pieces
  // beyond one per class), then fewer overlaps. Remaining ties break on
  // structure, so the order doesn't depend on how the strings were reached.
  static bool rankLess(const Value &lhs, const Value &rhs);
};

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const CanonicalString &value);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_STRINGS_H
