#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"

#include <tuple>
#include <unordered_map>

namespace mlir::enzyme::distributed {

// A prime piece of one axis of a key, the unit the lowering search places
// mesh digits on. It is addressed by its stride, which does not depend on
// how the rest of the axis is factored, so applications that cut the axis in
// different places still name the same piece the same way.
//
// An axis of extent e has the canonical pieces of getPrimeFactors(e),
// nondecreasing major-first. A step's atom (one of the pieces its cuts leave)
// is a run of canonical pieces when its borders fall on theirs. Otherwise
// (mixed radix, such as the atoms 3*4 of an axis of 12, whose canonical pieces
// are 2*2*3) the atom's own primes, nondecreasing major-first, are its pieces;
// they are only guaranteed to be pieces of this atom, though one may coincide
// with another application's piece.
struct SubDigit {
  // The key axis.
  size_t axis;
  uint64_t stride;
  uint64_t extent;

  bool operator==(const SubDigit &other) const {
    return axis == other.axis && stride == other.stride &&
           extent == other.extent;
  }
  bool operator<(const SubDigit &other) const {
    return std::tie(axis, stride, extent) <
           std::tie(other.axis, other.stride, other.extent);
  }
};

// What a root star does at one occurrence of a step.
struct OccurrenceRole {
  enum class Kind {
    // The star's digits are not on the occurrence's tensors.
    Idle,
    // The occurrence's tensors carry them outside its key's axes.
    Batch,
    // Some of the occurrence's key axes hold them.
    Used,
  };
  Kind kind = Kind::Idle;
  // Used: how many of the occurrence's key axes hold the star's digits,
  // capped at 2, and the AxisSignature::Kinds of those axes as a bit set
  // (bit k for Kind k).
  unsigned uses = 0;
  unsigned signatureKinds = 0;

  bool operator==(const OccurrenceRole &other) const {
    return kind == other.kind && uses == other.uses &&
           signatureKinds == other.signatureKinds;
  }
};

// One role per occurrence of the step, in IR order.
using RoleTuple = SmallVector<OccurrenceRole>;

// A run of adjacent SubDigits of one key axis, major-first.
using Run = SmallVector<SubDigit>;

// The sub-digits of one application that its root stars give the same role
// tuple.
struct Class {
  RoleTuple role;
  // Per key axis, its runs of members, major-first. Input and output axes
  // of the key are in one class when their digits share a star.
  SmallVector<SmallVector<Run>> members;
};

// One rule step of a key, as the lowering search sees it.
struct Application {
  StepRef step;
  // In order of the first member on the key's first axis that has one.
  SmallVector<Class> classes;
  // The step's relayout occurrences, by occurrence index: the only places a
  // layout can change, so the stages of the application lie between them.
  SmallVector<unsigned> breaks;
};

// A summary of the rule steps of a key, independent of the key's table.
struct Structure {
  // The key's rule steps, base step excluded.
  size_t applicationCount = 0;
  // At most kSelectedPerRule applications of each rule, in step order.
  SmallVector<Application> selected;
};

// The most applications of one rule that a Structure keeps.
inline constexpr unsigned kSelectedPerRule = 3;
// The most classes a selected application may have; more is a fatal error.
inline constexpr unsigned kMaxClasses = 6;

// The structures of the keys of one expander, memoised on KeyId. It lives on
// the DistributedDialect beside the DerivationCache, whose expander it reads;
// callers pass their access to that cache, which holds its lock for them.
class StructureCache {
public:
  // The structure of `key`, built on first use. References stay valid for the
  // life of the cache.
  const Structure &structure(DerivationCache::Access &derivation, KeyId key);

private:
  std::unordered_map<KeyId, Structure> memo;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
StructureCache &getStructureCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H
