#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_PARETO_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_PARETO_H

#include "DerivationExpander.h"
#include "DerivationStrings.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace mlir::enzyme::distributed {

// The traversal layer of the derivation engine: for each key, the strings its
// derivations achieve that no other derivation's string dominates. Values go
// through StringDomain only and are never looked into here.

// A string with the choices that give it: a step of its key, and for each of
// the step's occurrences an index into the occurrence key's set.
struct Witness {
  StepRef step;
  SmallVector<unsigned> children;
};

struct ParetoEntry {
  StringDomain::Value value;
  Witness witness;
};

struct ParetoOptions {
  // The most strings kept per key and per elimination frontier; 0 keeps every
  // non-dominated string, which can grow without bound.
  unsigned maxSetSize = 8;
  // A derivation more than this many keys deep, counting the requested key,
  // fails the request.
  unsigned maxDepth = 64;
  // How many of each rule's choices, in its preference order, to expand per
  // key; 0 expands every choice.
  unsigned stepsPerRule = 0;
};

// Counts of the work derivation does, for finding where its time goes.
struct DerivationStatistics {
  // Rule steps eliminated.
  uint64_t steps = 0;
  // Pairwise products of factors, and the strings they form before pruning.
  uint64_t products = 0;
  uint64_t productStrings = 0;
  // Dominance tests while pruning.
  uint64_t dominanceChecks = 0;

  DerivationStatistics &operator+=(const DerivationStatistics &other) {
    steps += other.steps;
    products += other.products;
    productStrings += other.productStrings;
    dominanceChecks += other.dominanceChecks;
    return *this;
  }
};

// One string a step achieves on its key's axes, and the index into each
// occurrence's set it was derived from.
struct EliminatedString {
  StringDomain::Value value;
  SmallVector<unsigned> children;
};

// The non-dominated strings of one rule step: `sets` gives, per occurrence of
// `graph`, the strings its key can take, on its key axes. The result is on the
// step's external digits laid out on its key's axes (StringDomain::finish),
// ordered best first by StringDomain::rankLess.
//
// Each occurrence's strings are relabelled onto the step's digits, and each
// tensor contributes the overlap of its digits. Digits shared by name
// identify; nothing else links occurrences.
//
// Over `maxSetSize` (0: unbounded), a frontier keeps its best strings by rank
// and reports how many it dropped to `onEvict`. The work done is added to
// `statistics` if given.
std::vector<EliminatedString>
eliminate(const StepGraph &graph,
          ArrayRef<SmallVector<StringDomain::Value>> sets, unsigned maxSetSize,
          llvm::function_ref<void(size_t dropped)> onEvict = {},
          DerivationStatistics *statistics = nullptr);

// Prints a step as `base` or `<rule>(<choice>)`.
void printStep(raw_ostream &os, BottomUpExpander &expander, StepRef ref);

// A memoized bottom-up traversal over a BottomUpExpander, keeping for each key
// its non-dominated strings: the base step's terminal string and every rule
// step's eliminated strings, pruned together.
//
// - Sets are final once returned, so a witness's indices into its children's
//   sets stay valid for the engine's lifetime.
// - A key whose kind drops some of its params for derivation takes its
//   twin's set (BottomUpExpander::derivationTwin), so a dft and its inverse
//   are derived once.
// - An eviction is a real loss of freedom and counts toward evictions(). The
//   engine warns about evictions once, for the first outermost set() request
//   that has any: the strings dropped, the keys that dropped them, and where
//   the first drop happened. Later evictions only count, since a large tree
//   can drop at very many frontiers. A truncated set is still sound and is
//   cached.
// - With maxSetSize = 1 each key keeps one string, which is the best one only
//   when combining strings is monotone in rank.
// - A key reached again while it is being derived, or deeper than maxDepth,
//   is an error naming the chain of keys. Every key on the chain fails, and
//   none of them is cached.
class ParetoDerivationEngine {
public:
  ParetoDerivationEngine(BottomUpExpander &expander,
                         ParetoOptions options = {});

  // The key's set, best first by rank. Diagnostics raised while deriving it
  // are reported at `loc`.
  FailureOr<ArrayRef<ParetoEntry>> set(KeyId id, Location loc);

  // Whether the key's set has been derived, so that set(id) returns it
  // without deriving.
  bool isDerived(KeyId id) const { return sets.count(id) != 0; }

  // How many strings were evicted while deriving the key's own set, at its
  // set or at one of its steps' frontiers. A key derived from its twin
  // reports its twin's count.
  unsigned evictions(KeyId id) const { return evictionCounts.lookup(id); }

  // The derivation entry `index` of the key's set stands for. set(id) must
  // have succeeded.
  Derivation derivation(KeyId id, unsigned index);

  // Statistics. Every set() call is a lookup; one that finds its key already
  // derived is a hit, any other is a miss.
  uint64_t setLookups() const { return lookups; }
  uint64_t setHits() const { return hits; }
  // The keys derived so far, each when its set was complete, so a key comes
  // after the keys it derived on the way.
  ArrayRef<KeyId> derivedKeys() const { return derivationOrder; }
  // The work deriving the key's own set took, not counting its sub-keys'.
  const DerivationStatistics &statistics(KeyId id) const {
    return keyStatistics.at(id);
  }

private:
  FailureOr<std::vector<ParetoEntry>> derive(KeyId id, Location loc);
  FailureOr<std::vector<ParetoEntry>> deriveFromTwin(KeyId id, KeyId twin,
                                                     Location loc);
  // Whether a step of a key derived from its twin matches the twin's step of
  // the same index (GrammarKindEntry::derivationParams). For debug checks.
  LogicalResult checkTwinStep(StepRef ref);
  void printChain(raw_ostream &os, KeyId last) const;
  // Warns about requestDrops at `loc` unless the engine has warned before,
  // and clears them. Called when an outermost request ends.
  void reportDrops(Location loc);

  BottomUpExpander &expander;
  ParetoOptions options;
  // Node-based, so a set handed out stays put while later keys are added.
  std::unordered_map<KeyId, std::vector<ParetoEntry>> sets;
  DenseMap<KeyId, unsigned> evictionCounts;
  uint64_t lookups = 0, hits = 0;
  SmallVector<KeyId> derivationOrder;
  DenseMap<KeyId, DerivationStatistics> keyStatistics;
  // The keys being derived, outermost first.
  SmallVector<KeyId> stack;
  // The evictions of the outermost request being derived: the strings
  // dropped, the keys that dropped any, and where the first drop happened.
  struct Drops {
    uint64_t strings = 0;
    unsigned keys = 0;
    std::string first;
  };
  Drops requestDrops;
  bool reportedDrops = false;
};

// The string of one fixed derivation.
StringDomain::Value evaluate(BottomUpExpander &expander,
                             const Derivation &derivation);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DERIVATION_PARETO_H
