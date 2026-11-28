#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLOREKEY_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLOREKEY_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include <optional>

namespace mlir::enzyme::distributed {

// Where the mesh digits sit on one side of a key: per mesh digit, the sub-digit
// of the key's tensor it holds, or none when the tensor is replicated (or
// reduced) over it. Mesh digits are prime (the plan's mesh is refined to
// primes), so a held sub-digit has its mesh digit's extent.
using EndLayout = SmallVector<std::optional<SubDigit>>;

// A non-batched sub-problem of the lowering search: a propagation key with its
// end layouts, on anonymous mesh digits.
//
// - The key's batch is peeled, as propagation's keys peel it, and a mesh digit
//   holding a batch digit is not in the sub-problem's mesh. So `in` and `out`
//   only ever name sub-digits of the key's own axes, and a sub-problem cannot
//   use a digit that something above it already owns.
// - A mesh digit is known by its extent and where it sits at the two ends.
//   `meshExtents` lists every digit of the sub-problem's mesh, including those
//   that hold nothing at either end: a derivation may still use them between
//   the ends.
//
// - `opinion` is how the key's axes are read as primes (see Opinion): the
//   sub-digits the key's ends address, and what Structure and the charges
//   build over, are those of the opinion. Keys of one KeyId under different
//   opinions are different sub-problems.
//
// The key identifies the sub-problem only through canonicalExploreKey: the
// digits' order is arbitrary until then.
struct ExploreKey {
  KeyId key;
  Opinion opinion;
  SmallVector<uint64_t> meshExtents;
  EndLayout in, out;

  bool operator==(const ExploreKey &other) const {
    return key == other.key && opinion == other.opinion &&
           meshExtents == other.meshExtents && in == other.in &&
           out == other.out;
  }

  size_t numMeshDigits() const { return meshExtents.size(); }

  // One line per mesh digit: its extent and the sub-digits it holds. The
  // opinion is printed by printOpinion.
  void print(raw_ostream &os) const;
};

llvm::hash_code hash_value(const ExploreKey &key);

// The key with its mesh digits relabeled by (extent, sub-digit held at `in`,
// sub-digit held at `out`), none first. Sub-digits are addressed by the key's
// own axes and strides, so only the mesh digits are renamed: two keys that
// differ in nothing but the names of their mesh digits are equal afterwards.
ExploreKey canonicalExploreKey(ExploreKey key);

// A sub-problem entered from a parent key, in canonical form, and where its
// mesh digits came from.
struct ChildExploreKey {
  ExploreKey key;
  // The parent's mesh digit that each of `key`'s mesh digits is.
  SmallVector<size_t> parentDigit;
};

// What a parent mesh digit holds at the two ends of a child sub-problem. A
// digit that the child only carries as batch at both ends is not in the child's
// mesh and is described by nullopt instead.
struct ChildEnds {
  std::optional<SubDigit> in, out;
};

// The canonical explore key of the sub-problem `key` read as `opinion`, entered
// from a parent whose mesh digits have extents `parentExtents`, with
// `ends[digit]` what parent mesh digit `digit` holds at the child's ends
// (nullopt: not in the child's mesh). Digits tied in the canonical order keep
// the parent's order.
ChildExploreKey childExploreKey(KeyId key, Opinion opinion,
                                ArrayRef<uint64_t> parentExtents,
                                ArrayRef<std::optional<ChildEnds>> ends);

// A unit's contract read as an explore key, in canonical form. `description`
// is the operator the unit lowers, interned as `key` with `axisMap` (see
// BottomUpExpander::intern); `contract` is its assignment on a prime mesh
// (refineToPrimeMesh); `opinion` is how the unit reads the key's axes
// (opinionOfUnit). The result's `parentDigit` maps each of the key's mesh
// digits to the contract's mesh digit it came from.
//
// Mesh digits of extent 1 are dropped, and so is a mesh digit that holds the
// same peeled batch digit at both ends, which isn't part of the sub-problem.
//
// Fails, with an error at `op`, when:
//
// - the operator has more than one input or output;
// - a held digit straddles two axes of its tensor's dimension;
// - a mesh digit holds a batch digit at either end and anything different at
//   the other (the batch would be relaid out, which the key can't describe).
FailureOr<ChildExploreKey>
exploreKeyOfContract(Operation *op, const GrammarDescription &description,
                     KeyId key, ArrayRef<KeyAxisRef> axisMap,
                     const TermAssignment &contract, const Opinion &opinion);

// A binding of an explore key's mesh digits to a target's physical axes: the
// physical axis, by index, each mesh digit is on. Digits may share an axis
// (co-axial), as long as their extents multiply into the axis's.
using MeshBinding = SmallVector<size_t>;

// How many bindings `samples` returns at most.
inline constexpr unsigned kSamplesPerKey = 8;

// Bindings of `key`'s mesh digits to `axes`, the target's physical axes: all
// binding classes when there are at most kSamplesPerKey of them, and otherwise
// that many drawn at random. `key` must be canonical.
//
// A class is a binding up to swapping mesh digits that agree in extent and in
// both ends. Explore treats no two physical axes as interchangeable, even when
// they share a type, because on a dense mesh any two axes of extent 2 or more
// differ in id stride. Co-axial bindings are included. The result is
// deterministic: it depends only on the extents and ends of the key's mesh
// digits and on the axes.
SmallVector<MeshBinding> samples(const ExploreKey &key,
                                 ArrayRef<PhysicalCommAxisType> axes);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_EXPLOREKEY_H
