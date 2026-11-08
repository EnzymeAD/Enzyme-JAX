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

// A conflicting stretch of a neighbour dimension: the tensor stays distinct
// across the edge over those digits, so moving it between the two sides costs
// a collective once the digits are bound to the mesh. The source is the
// producer's side of the edge, the destination the consumer's.
struct BreakTerm {
  enum class Kind {
    // The source's digits are local: each device takes its part. Free.
    Slice,
    // The destination's digits are local: each device gathers the whole.
    Gather,
    // Both sides are global and distinct.
    Reshard,
  };
  // The global bytes of the broken tensor.
  double bytes;
  Kind kind;
  // The extents of each side's non-local digits in the stretch, major-first:
  // the digits a binding can put mesh atoms on.
  llvm::SmallVector<uint64_t> source, destination;
};

// The largest divisor of `extent` whose prime factors are all in `primes`.
uint64_t largestSmoothDivisor(uint64_t extent, llvm::ArrayRef<uint64_t> primes);

// What a break could cost in bytes moved once its digits are bound:
// `bytes * (1 - 1/p)`, where p is the most of the mesh a binding could put on
// the source's non-local digits, the product of their largest
// `meshPrimes`-smooth divisors. A digit no mesh axis can split (65 against {2})
// adds nothing, and a Slice is free.
double potential(const BreakTerm &term, llvm::ArrayRef<uint64_t> meshPrimes);

// How a candidate string fares against the state of the neighbourhood, to be
// minimized lexicographically, in the order of the fields: the global digits
// newly made local, then the breaks, then the fusions, then the added
// overlaps.
struct SandboxScore {
  // The product of the extents of the distinct global roots the candidate
  // newly makes local; 0 if none.
  uint64_t newLocalExtent = 0;
  // The summed potential of the candidate's breaks.
  double breaks = 0;
  // Merges of distinct global classes.
  uint64_t fusions = 0;
  // Pairs of distinct global classes the candidate newly makes overlap.
  uint64_t addedOverlaps = 0;

  bool operator<(const SandboxScore &other) const;
};

// Applies `candidate`, a string on the key's axes, to a sandbox copy of the
// neighbourhood in `solution`, as a visit would: instantiates it on fresh
// symbols and merges each neighbour dimension with a partial meet. Measures
// what that does to the neighbours' digits (the global classes), pricing
// breaks against the mesh's prime atoms `meshPrimes`. `solution` is not
// changed.
SandboxScore scoreCandidate(axis::IncrementalAxisConstraints &solution,
                            const Neighbourhood &hood,
                            const CanonicalString &candidate,
                            llvm::ArrayRef<uint64_t> meshPrimes);

// Selects among the frontier of the operator's key: the first string that
// dominates `incoming` (the state of the neighbours on the key's axes), which
// accepts what the neighbours say unchanged. If there is none, the string that
// scores best (scoreCandidate), the earliest on a tie.
size_t selectString(axis::IncrementalAxisConstraints &solution,
                    llvm::ArrayRef<ParetoEntry> frontier,
                    const CanonicalString &incoming, const Neighbourhood &hood,
                    llvm::ArrayRef<uint64_t> meshPrimes);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_STRINGSELECTION_H
