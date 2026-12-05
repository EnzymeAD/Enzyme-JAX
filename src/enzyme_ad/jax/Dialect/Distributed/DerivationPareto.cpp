#include "DerivationPareto.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>

namespace mlir::enzyme::distributed {
namespace {

using Value = StringDomain::Value;

// An occurrence no choice has been made for yet.
constexpr unsigned kUnchosen = std::numeric_limits<unsigned>::max();

// Drops every item another item dominates (keeping the first of equal ones),
// orders the rest best first, and over `maxSetSize` keeps the best. Counts
// its dominance tests in `statistics`.
template <typename T, typename GetValue>
void prune(std::vector<T> &items, GetValue valueOf, unsigned maxSetSize,
           llvm::function_ref<void(size_t dropped)> onEvict,
           DerivationStatistics &statistics) {
  auto dominates = [&](const Value &lhs, const Value &rhs) {
    ++statistics.dominanceChecks;
    return StringDomain::dominates(lhs, rhs);
  };
  std::vector<T> kept;
  for (T &item : items) {
    const Value &value = valueOf(item);
    if (llvm::any_of(kept, [&](const T &other) {
          return dominates(valueOf(other), value);
        }))
      continue;
    llvm::erase_if(
        kept, [&](const T &other) { return dominates(value, valueOf(other)); });
    kept.push_back(std::move(item));
  }
  // No two kept strings are equal, and rankLess is total on distinct ones.
  llvm::sort(kept, [&](const T &lhs, const T &rhs) {
    return StringDomain::rankLess(valueOf(lhs), valueOf(rhs));
  });
  if (maxSetSize != 0 && kept.size() > maxSetSize) {
    size_t dropped = kept.size() - maxSetSize;
    kept.erase(kept.begin() + maxSetSize, kept.end());
    if (onEvict)
      onEvict(dropped);
  }
  items = std::move(kept);
}

// One factor of a step being eliminated: alternative strings over the same
// labels, each with the occurrence choices that give it (kUnchosen for the
// occurrences the factor doesn't cover).
struct Factor {
  axis::AtomSet labels;
  std::vector<EliminatedString> items;

  bool mentions(DigitId digit) const {
    return llvm::binary_search(labels, digit);
  }
};

// Variable elimination over the factors of a step.
// - Internal digits are eliminated one at a time: the factors that mention a
//   digit are combined, and every internal digit no remaining factor mentions
//   is hidden. Components that share no digit are combined only at the end.
// - Strings that differ only on internal digits may become equal once those are
//   hidden, so maxSetSize caps a frontier only after a hide and at finish;
//   before that only dominated strings are dropped.
class Eliminator {
public:
  Eliminator(const StepGraph &graph, unsigned maxSetSize,
             llvm::function_ref<void(size_t)> onEvict,
             DerivationStatistics &statistics)
      : graph(graph), maxSetSize(maxSetSize), onEvict(onEvict),
        statistics(statistics) {}

  std::vector<EliminatedString> run(ArrayRef<SmallVector<Value>> sets) {
    assert(sets.size() == graph.occurrences.size() && "one set per occurrence");
    ++statistics.steps;
    SmallVector<Factor> factors = buildFactors(sets);

    if (llvm::all_of(factors, [](const Factor &factor) {
          return factor.items.size() == 1;
        })) {
      // Every factor is fixed: one meet of all of them gives the step's only
      // string, with nothing to prune along the way.
      return finish(productOf(factors));
    }

    axis::AtomSet external;
    for (ArrayRef<DigitId> digits : graph.external)
      llvm::append_range(external, digits);
    llvm::sort(external);
    axis::AtomSet internal;
    for (const Factor &factor : factors)
      internal = axis::atomSetUnion(internal, factor.labels);
    internal = axis::atomSetMinus(internal, external);

    while (!internal.empty()) {
      DigitId digit = minDegreeDigit(factors, internal);
      SmallVector<Factor> bucket, rest;
      for (Factor &factor : factors)
        (factor.mentions(digit) ? bucket : rest).push_back(std::move(factor));
      Factor merged = productOf(bucket);

      // Hide every internal digit of the merged factor that nothing else
      // mentions; `digit` is one of them.
      axis::AtomSet hidden;
      for (DigitId label : merged.labels)
        if (llvm::binary_search(internal, label) &&
            llvm::none_of(rest, [&](const Factor &factor) {
              return factor.mentions(label);
            }))
          hidden.push_back(label);
      internal = axis::atomSetMinus(internal, hidden);
      merged.labels = axis::atomSetMinus(merged.labels, hidden);
      for (EliminatedString &item : merged.items)
        item.value = StringDomain::hide(item.value, hidden);
      pruneItems(merged.items, /*capped=*/true);

      rest.push_back(std::move(merged));
      factors = std::move(rest);
    }

    // What remains is on external digits only, possibly in components that
    // share none.
    return finish(productOf(factors));
  }

private:
  SmallVector<Factor> buildFactors(ArrayRef<SmallVector<Value>> sets) {
    size_t numOccurrences = graph.occurrences.size();
    SmallVector<Factor> factors;
    for (auto [occurrenceIndex, occurrence] :
         llvm::enumerate(graph.occurrences)) {
      assert(!sets[occurrenceIndex].empty() && "a key's set is never empty");
      Factor &factor = factors.emplace_back();
      for (ArrayRef<DigitId> digits : occurrence.axes)
        llvm::append_range(factor.labels, digits);
      llvm::sort(factor.labels);
      factor.labels.erase(llvm::unique(factor.labels), factor.labels.end());
      for (auto [index, value] : llvm::enumerate(sets[occurrenceIndex])) {
        SmallVector<unsigned> children(numOccurrences, kUnchosen);
        children[occurrenceIndex] = index;
        factor.items.push_back(
            {StringDomain::relabel(value, occurrence.axes, graph.digitExtents),
             std::move(children)});
      }
      pruneItems(factor.items, /*capped=*/false);
    }
    for (const axis::AtomSet &tensor : graph.tensors) {
      Factor &factor = factors.emplace_back();
      factor.labels = tensor;
      factor.items.push_back(
          {StringDomain::overlap(tensor, graph.digitExtents),
           SmallVector<unsigned>(numOccurrences, kUnchosen)});
    }
    return factors;
  }

  // The digit whose elimination combines factors over the fewest labels.
  static DigitId minDegreeDigit(ArrayRef<Factor> factors,
                                const axis::AtomSet &internal) {
    DigitId best = internal.front();
    size_t bestDegree = std::numeric_limits<size_t>::max();
    for (DigitId digit : internal) {
      axis::AtomSet neighbourhood;
      for (const Factor &factor : factors)
        if (factor.mentions(digit))
          neighbourhood = axis::atomSetUnion(neighbourhood, factor.labels);
      if (neighbourhood.size() < bestDegree) {
        best = digit;
        bestDegree = neighbourhood.size();
      }
    }
    return best;
  }

  // Every combination of the factors' strings, met. Only dominated strings are
  // dropped: before the digits it was formed for are hidden, a product would be
  // capped by rank on digits that are about to go.
  Factor productOf(MutableArrayRef<Factor> factors) {
    Factor result = std::move(factors.front());
    for (Factor &factor : factors.drop_front())
      result = product(result, factor);
    return result;
  }

  Factor product(const Factor &lhs, const Factor &rhs) {
    Factor result;
    result.labels = axis::atomSetUnion(lhs.labels, rhs.labels);
    for (const EliminatedString &left : lhs.items)
      for (const EliminatedString &right : rhs.items) {
        SmallVector<unsigned> children(left.children);
        for (auto [child, other] : llvm::zip_equal(children, right.children))
          if (other != kUnchosen)
            child = other;
        result.items.push_back({StringDomain::combine(left.value, right.value),
                                std::move(children)});
      }
    ++statistics.products;
    statistics.productStrings += result.items.size();
    pruneItems(result.items, /*capped=*/false);
    return result;
  }

  std::vector<EliminatedString> finish(Factor all) {
    for (EliminatedString &item : all.items) {
      assert(llvm::none_of(item.children,
                           [](unsigned child) { return child == kUnchosen; }) &&
             "every occurrence is chosen");
      item.value = StringDomain::finish(item.value, graph.external);
    }
    pruneItems(all.items, /*capped=*/true);
    return std::move(all.items);
  }

  // Drops dominated strings, and when `capped`, keeps at most maxSetSize.
  void pruneItems(std::vector<EliminatedString> &items, bool capped) {
    prune(
        items,
        [](const EliminatedString &item) -> const Value & {
          return item.value;
        },
        capped ? maxSetSize : 0, onEvict, statistics);
  }

  const StepGraph &graph;
  unsigned maxSetSize;
  llvm::function_ref<void(size_t)> onEvict;
  DerivationStatistics &statistics;
};

} // namespace

std::vector<EliminatedString>
eliminate(const StepGraph &graph, ArrayRef<SmallVector<Value>> sets,
          unsigned maxSetSize, llvm::function_ref<void(size_t)> onEvict,
          DerivationStatistics *statistics) {
  DerivationStatistics ignored;
  return Eliminator(graph, maxSetSize, onEvict,
                    statistics ? *statistics : ignored)
      .run(sets);
}

void printStep(raw_ostream &os, BottomUpExpander &expander, StepRef ref) {
  const Step &step = expander.step(ref);
  if (step.isBase()) {
    os << "base";
    return;
  }
  MLIRContext *context = expander.key(ref.key).getKind().getContext();
  os << getGrammarRegistry(context).getRule(*step.rule).name << "("
     << step.choice << ")";
}

ParetoDerivationEngine::ParetoDerivationEngine(BottomUpExpander &expander,
                                               ParetoOptions options)
    : expander(expander), options(options) {}

FailureOr<ArrayRef<ParetoEntry>> ParetoDerivationEngine::set(KeyId id,
                                                             Location loc) {
  ++lookups;
  auto it = sets.find(id);
  if (it != sets.end()) {
    ++hits;
    return ArrayRef<ParetoEntry>(it->second);
  }

  bool reentered = llvm::is_contained(stack, id);
  if (reentered || stack.size() >= options.maxDepth) {
    InFlightDiagnostic diagnostic = emitError(loc);
    if (reentered)
      diagnostic << "derivation reaches a key it is still deriving";
    else
      diagnostic << "derivation is deeper than " << options.maxDepth << " keys";
    std::string chain;
    llvm::raw_string_ostream os(chain);
    printChain(os, id);
    diagnostic << ":" << chain;
    return failure();
  }

  stack.push_back(id);
  FailureOr<std::vector<ParetoEntry>> derived = derive(id, loc);
  stack.pop_back();
  if (stack.empty())
    reportDrops(loc);
  if (failed(derived))
    return failure();
  auto [position, inserted] = sets.try_emplace(id, std::move(*derived));
  assert(inserted && "a key is derived once");
  derivationOrder.push_back(id);
  return ArrayRef<ParetoEntry>(position->second);
}

FailureOr<std::vector<ParetoEntry>>
ParetoDerivationEngine::derive(KeyId id, Location loc) {
  KeyId twin = expander.derivationTwin(id);
  if (twin != id)
    return deriveFromTwin(id, twin, loc);

  const PropagationKey &key = expander.key(id);
  ArrayRef<Step> steps = expander.steps(id);
  assert(steps.front().isBase() && "a key's first step is its base step");

  unsigned evicted = 0;
  // Counts this key's own work; sub-keys derived meanwhile keep their own.
  DerivationStatistics statistics;
  auto countEviction = [&](size_t dropped, StepRef where) {
    if (evicted == 0)
      ++requestDrops.keys;
    evicted += dropped;
    requestDrops.strings += dropped;
    // Only the request's first drop is described; empty means none yet.
    if (!requestDrops.first.empty())
      return;
    llvm::raw_string_ostream os(requestDrops.first);
    if (where.index == 0) {
      os << "the set of ";
    } else {
      os << "a frontier of step ";
      printStep(os, expander, where);
      os << " of ";
    }
    key.print(os);
  };

  std::vector<ParetoEntry> entries;
  entries.push_back({StringDomain::terminal(key), Witness{{id, 0}, {}}});

  SmallVector<unsigned> chosen;
  DenseMap<RuleId, unsigned> perRule;
  for (unsigned index = 1; index < steps.size(); ++index)
    if (options.stepsPerRule == 0 ||
        perRule[*steps[index].rule]++ < options.stepsPerRule)
      chosen.push_back(index);

  // Deriving sub-keys never builds graphs of this key, so these stay valid.
  SmallVector<const StepGraph *> graphs = expander.graphs(id, chosen);
  for (auto [stepIndex, graph] : llvm::zip_equal(chosen, graphs)) {
    SmallVector<SmallVector<Value>> childSets;
    for (const StepGraph::Occurrence &occurrence : graph->occurrences) {
      FailureOr<ArrayRef<ParetoEntry>> childSet = set(occurrence.key, loc);
      if (failed(childSet))
        return failure();
      childSets.push_back(llvm::map_to_vector(
          *childSet, [](const ParetoEntry &entry) { return entry.value; }));
    }
    StepRef ref{id, stepIndex};
    for (EliminatedString &string : eliminate(
             *graph, childSets, options.maxSetSize,
             [&](size_t dropped) { countEviction(dropped, ref); }, &statistics))
      entries.push_back(
          {std::move(string.value), Witness{ref, std::move(string.children)}});
  }

  prune(
      entries,
      [](const ParetoEntry &entry) -> const Value & { return entry.value; },
      options.maxSetSize,
      [&](size_t dropped) {
        countEviction(dropped, StepRef{id, 0});
      },
      statistics);
  if (evicted != 0)
    evictionCounts[id] = evicted;
  keyStatistics[id] = statistics;
  return entries;
}

// The twin's set, its witnesses moved onto the same steps of `id`. A
// witness's children index the sets of the key's occurrences, which are the
// twins of the twin's occurrences (GrammarKindEntry::derivationParams), so
// they hold the same sets once derived; derivation() derives them on demand.
FailureOr<std::vector<ParetoEntry>>
ParetoDerivationEngine::deriveFromTwin(KeyId id, KeyId twin, Location loc) {
  FailureOr<ArrayRef<ParetoEntry>> twinSet = set(twin, loc);
  if (failed(twinSet))
    return failure();
  std::vector<ParetoEntry> entries(twinSet->begin(), twinSet->end());
  for (ParetoEntry &entry : entries)
    entry.witness.step.key = id;
  if (unsigned evicted = evictions(twin))
    evictionCounts[id] = evicted;
  keyStatistics[id] = DerivationStatistics();
  return entries;
}

void ParetoDerivationEngine::reportDrops(Location loc) {
  if (requestDrops.strings != 0 && !reportedDrops) {
    emitWarning(loc) << "derivation dropped " << requestDrops.strings
                     << " strings over max-set-size " << options.maxSetSize
                     << " at " << requestDrops.keys << " keys, first at "
                     << requestDrops.first << "; later drops are not reported";
    reportedDrops = true;
  }
  requestDrops = Drops();
}

void ParetoDerivationEngine::printChain(raw_ostream &os, KeyId last) const {
  for (KeyId id : llvm::concat<const KeyId>(stack, ArrayRef(last))) {
    os << "\n  ";
    expander.key(id).print(os);
  }
}

Derivation ParetoDerivationEngine::derivation(KeyId id, unsigned index) {
  auto found = sets.find(id);
  if (found == sets.end()) {
    // Only an occurrence in a step of a key derived from its twin can lack a
    // set: the twin's step derived the twin's occurrences, not these. Derive
    // it now, from its own twin.
    MLIRContext *context = expander.key(id).getKind().getContext();
    [[maybe_unused]] FailureOr<ArrayRef<ParetoEntry>> derived =
        set(id, UnknownLoc::get(context));
    assert(succeeded(derived) && expander.derivationTwin(id) != id &&
           "an unset witness child is derived from its derived twin");
    found = sets.find(id);
  }
  const Witness &witness = found->second[index].witness;
  Derivation result{witness.step, {}};
  if (expander.step(witness.step).isBase())
    return result;
  const StepGraph &graph = expander.graph(witness.step);
  assert(succeeded(checkTwinStep(witness.step)) &&
         "a key's step builds the twins of its twin's step's occurrences");
  for (auto [occurrence, child] :
       llvm::zip_equal(graph.occurrences, witness.children))
    result.children.push_back(derivation(occurrence.key, child));
  return result;
}

LogicalResult ParetoDerivationEngine::checkTwinStep(StepRef ref) {
  KeyId twin = expander.derivationTwin(ref.key);
  if (twin == ref.key)
    return success();
  const Step &step = expander.step(ref);
  const Step &twinStep = expander.step(StepRef{twin, ref.index});
  if (step.rule != twinStep.rule || step.choice != twinStep.choice)
    return failure();
  ArrayRef<StepGraph::Occurrence> occurrences = expander.graph(ref).occurrences;
  ArrayRef<StepGraph::Occurrence> twinOccurrences =
      expander.graph(StepRef{twin, ref.index}).occurrences;
  if (occurrences.size() != twinOccurrences.size())
    return failure();
  for (auto [occurrence, twinOccurrence] :
       llvm::zip_equal(occurrences, twinOccurrences))
    if (expander.derivationTwin(occurrence.key) !=
        expander.derivationTwin(twinOccurrence.key))
      return failure();
  return success();
}

Value evaluate(BottomUpExpander &expander, const Derivation &derivation) {
  StepRef ref = derivation.step;
  if (expander.step(ref).isBase())
    return StringDomain::terminal(expander.key(ref.key));
  SmallVector<SmallVector<Value>> sets;
  for (const Derivation &child : derivation.children)
    sets.push_back({evaluate(expander, child)});
  std::vector<EliminatedString> strings =
      eliminate(expander.graph(ref), sets, /*maxSetSize=*/0);
  assert(strings.size() == 1 && "one derivation has one string");
  return std::move(strings.front().value);
}

} // namespace mlir::enzyme::distributed
