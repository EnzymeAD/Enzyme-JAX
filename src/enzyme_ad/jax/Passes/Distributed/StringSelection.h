#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_STRINGSELECTION_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_STRINGSELECTION_H

#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationStrings.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

// Choosing an operator's string among its derivation frontier, against what
// its settled neighbours already say. ShardyLogicalAxisAnalysis gathers the
// neighbourhood and instantiates the choice.

namespace mlir::enzyme::distributed {

// A tensor of an operator and what its settled neighbour across one edge says
// about it (see ShardyLogicalAxisAnalysis::getNeighbourTensors).
struct NeighbourTensor {
  bool isResult;
  int64_t tensor;
  // The tensor's size, which weighs a break on it.
  double bytes;
  // Per dimension, the neighbour's current root digits, major-first.
  llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> digits;
};

// What scoring a candidate string needs to know about an operator and its
// settled neighbours.
struct Neighbourhood {
  // The description the key was made from, and where its axes went in the key.
  const GrammarDescription &description;
  llvm::ArrayRef<KeyAxisRef> axisMap;
  llvm::ArrayRef<NeighbourTensor> tensors;
};

// How a candidate string fares against the state of the neighbourhood, to be
// minimized lexicographically, in the order of the fields: the global digits
// newly made local, then the breaks, then the fusions, then the added
// overlaps. Breaks compare by the sizes of the tensors they break, largest
// first, and by the digits broken only when those sizes are all equal.
struct SandboxScore {
  // The product of the extents of the distinct global roots the candidate
  // newly makes local; 0 if none.
  uint64_t newLocalExtent = 0;
  // Per tensor the candidate breaks, its bytes and the product of the extents
  // of the digits broken on it; the largest tensor first. A shorter list
  // that is a prefix of a longer one is smaller.
  llvm::SmallVector<std::pair<double, uint64_t>> breaks;
  // Merges of distinct global classes.
  uint64_t fusions = 0;
  // Pairs of distinct global classes the candidate newly makes overlap.
  uint64_t addedOverlaps = 0;

  bool operator<(const SandboxScore &other) const;
};

// Applies `candidate`, a string on the key's axes, to a sandbox copy of the
// neighbourhood in `solution`, as a visit would: instantiates it on fresh
// symbols and merges each neighbour dimension with a partial meet. Measures
// what that does to the neighbours' digits (the global classes). `solution` is
// not changed.
SandboxScore scoreCandidate(axis::IncrementalAxisConstraints &solution,
                            const Neighbourhood &hood,
                            const CanonicalString &candidate);

// Selects among the frontier of the operator's key: the first string that
// dominates `incoming` (the state of the neighbours on the key's axes), which
// accepts what the neighbours say unchanged. If there is none, the string that
// scores best (scoreCandidate), the earliest on a tie.
size_t selectString(axis::IncrementalAxisConstraints &solution,
                    llvm::ArrayRef<ParetoEntry> frontier,
                    const CanonicalString &incoming, const Neighbourhood &hood);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_STRINGSELECTION_H
