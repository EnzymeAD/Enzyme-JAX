#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_OPINION_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_OPINION_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationExpander.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/Hashing.h"

#include <tuple>

namespace mlir::enzyme::distributed {

struct KernelReading;

// How a unit's operator reads each of its axes as primes, the granularity at
// which blame, Structure's tables and explore place mesh digits.
//
// An axis is the sequence of the symbols (the factors of the unit kernel's
// slots) that its tensors are cut into, major-first. Within a symbol a
// single-prime power splits into its primes and a mixed extent puts its 2s at
// the top and its odd primes at the local side. Adjacent runs of one prime then
// merge, since a position inside a run of 2s is the same whether or not a
// symbol boundary falls there, so `[4][8]` and `[32]` read alike while
// `[17][64]` and `[1088]` do not: the first is `[17][2^6]`, the second
// `[2^6][17]`.
//
// An axis whose symbols are all powers of two reads canonically.

// `count` successive digits of extent `prime`.
struct PrimeRun {
  uint64_t prime;
  unsigned count;

  bool operator==(const PrimeRun &other) const {
    return prime == other.prime && count == other.count;
  }
  bool operator<(const PrimeRun &other) const {
    return std::tie(prime, count) < std::tie(other.prime, other.count);
  }
};

// One axis, as its runs major-first.
using AxisOpinion = SmallVector<PrimeRun>;

// Per key axis.
using Opinion = SmallVector<AxisOpinion>;

// `primes` (major-first) as runs.
AxisOpinion opinionOfPrimes(ArrayRef<uint64_t> primes);
// The primes of `axis`, major-first.
SmallVector<uint64_t> primesOf(const AxisOpinion &axis);

// The opinion with each axis at its extent's prime factors, nondecreasing
// major-first.
Opinion canonicalOpinion(ArrayRef<int64_t> axisExtents);

llvm::hash_code hash_value(const Opinion &opinion);

// One line per axis, each after `indent`: `opinion axis <index>: [17][2^6]`,
// runs of one digit without an exponent. An axis of extent 1 prints `[]`.
void printOpinion(raw_ostream &os, const Opinion &opinion,
                  StringRef indent = "");

// The opinion of the unit whose body op is `op`, a key's axes at `axisMap`
// (as internKey returns it) and `keyExtents`: read from the slots of the
// derivation-unit kernel `reading` gives and the shardings `op` carries, as
// assignmentFromIR does. A tensor dimension is cut at every slot factor
// (device-local ones included, replication ones not), and the cuts of the
// dimension's axes lie on those borders. What is left of the dimension after
// its factors is no symbol: it is cut at the axis borders and carries no
// opinion, so an axis takes the opinion of whichever tensor has symbols on it,
// and is canonical when none does.
//
// Asserted, as the search relies on both:
// - a symbol is global, so tensors that both have symbols on an axis agree;
// - an axis border never falls inside a symbol's primes.
//
// A null `reading` (an op outside a kernel), or an op without both sharding
// attributes, has the canonical opinion.
Opinion opinionOfUnit(Operation *op, const KernelReading *reading,
                      const GrammarDescription &description,
                      ArrayRef<KeyAxisRef> axisMap,
                      ArrayRef<int64_t> keyExtents);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_OPINION_H
