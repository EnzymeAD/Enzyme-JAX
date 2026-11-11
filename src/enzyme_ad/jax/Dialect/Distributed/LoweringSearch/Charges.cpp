#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

namespace mlir::enzyme::distributed {

namespace {

//===----------------------------------------------------------------------===//
// Policies
//===----------------------------------------------------------------------===//

// One summary: the least local cost and, per sub-digit, the least entry over
// the candidates, so it charges no more than any candidate does. It stands
// for all of their steps in equal shares.
class PointwiseMinPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "pointwise-min"; }

  SmallVector<ChargeSummary> reduce(SmallVector<ChargeSummary> candidates,
                                    unsigned) const override {
    ChargeSummary merged = candidates.front();
    merged.origin.clear();
    double share = 1.0 / candidates.size();
    for (const ChargeSummary &candidate : candidates) {
      merged.local = std::min(merged.local, candidate.local);
      for (auto [entry, other] : llvm::zip_equal(merged.input, candidate.input))
        entry = std::min(entry, other);
      for (auto [entry, other] :
           llvm::zip_equal(merged.output, candidate.output))
        entry = std::min(entry, other);
      for (auto [step, weight] : candidate.origin) {
        auto found = llvm::find_if(merged.origin, [&](const auto &known) {
          return known.first.key == step.key && known.first.index == step.index;
        });
        if (found == merged.origin.end())
          merged.origin.emplace_back(step, weight * share);
        else
          found->second += weight * share;
      }
    }
    return {std::move(merged)};
  }
};

// The `size` candidates with the least local cost, earlier ones first among
// equals.
class EvictByLocalPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "evict-by-local"; }

  SmallVector<ChargeSummary> reduce(SmallVector<ChargeSummary> candidates,
                                    unsigned size) const override {
    llvm::stable_sort(candidates,
                      [](const ChargeSummary &lhs, const ChargeSummary &rhs) {
                        return lhs.local < rhs.local;
                      });
    if (candidates.size() > size)
      candidates.truncate(size);
    return candidates;
  }
};

const SmallVector<std::unique_ptr<FrontierPolicy>> &policies() {
  static const SmallVector<std::unique_ptr<FrontierPolicy>> registered = [] {
    SmallVector<std::unique_ptr<FrontierPolicy>> all;
    all.push_back(std::make_unique<PointwiseMinPolicy>());
    all.push_back(std::make_unique<EvictByLocalPolicy>());
    return all;
  }();
  return registered;
}

//===----------------------------------------------------------------------===//
// Entry rule (provisional)
//
// How a candidate's per-sub-digit move counts follow from the chosen child
// summaries and the way the application uses each root sub-digit. The rule
// lives in ApplicationUses (the uses) and candidateEntries() (the counts). The
// candidate enumeration, the policies and the cache do not depend on it.
//
// The rule: a root sub-digit held at an end of the key is held, in the
// stage nearest that end, by every occurrence its star reaches before (input)
// or after (output) the application's relayouts. It costs min(1, the
// occurrence's entry for the corresponding sub-digit of the occurrence's key)
// at each, summed, and nothing where an occurrence only carries it as batch or
// does not touch it. Every such occurrence counts, interior ones included, so a
// sub-digit used only by an interior occurrence is charged. At the root depth
// every use costs one move.
//===----------------------------------------------------------------------===//

// The position of a sub-digit in the end lists of an occurrence's key's table.
struct ChildEntryRef {
  bool isOutput;
  size_t index;
};

// How one non-relayout occurrence of an application uses a root sub-digit.
struct Use {
  // Index among the application's non-relayout occurrences.
  unsigned occurrence;
  // The corresponding sub-digit of the occurrence's key. Absent when no
  // correspondence is known (a differently factored digit), which charges one
  // move.
  std::optional<ChildEntryRef> childEntry;
};

// Per side, per end sub-digit of the key (aligned with its table), the
// occurrences that use it. A sub-digit the application has no piece for is
// not held: the application cannot hold it.
struct ApplicationUses {
  struct Side {
    SmallVector<SmallVector<Use>> uses;
    SmallVector<bool> held;
  };
  Side input, output;
};

// An occurrence's key table and the sub-digits of its key's axes' atoms.
struct ChildPieces {
  const Table &table;
  // Per key axis of the occurrence's key, per atom (the digits of
  // StepGraph::Occurrence::axes), the sub-digits.
  SmallVector<SmallVector<SmallVector<SubDigit>>> axes;
};

ChildPieces childPiecesOf(DerivationCache::Access &derivation,
                          StructureCache &structures, const StepGraph &graph,
                          const StepGraph::Occurrence &occurrence) {
  ArrayRef<int64_t> axisExtents =
      derivation.expander.key(occurrence.key).getRoles().getAxisExtents();
  ChildPieces child{structures.table(derivation, occurrence.key), {}};
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes)) {
    SmallVector<uint64_t> extents = llvm::map_to_vector(
        digits, [&](DigitId digit) { return graph.digitExtents[digit]; });
    child.axes.push_back(subDigitsOfAtoms(axis, axisExtents[axis], extents));
  }
  return child;
}

// How an occurrence uses one piece of a root atom.
struct PieceUse {
  // Some digit of the piece's star is on the occurrence's key's axes.
  bool touched = false;
  std::optional<ChildEntryRef> childEntry;
};

// How `occurrence` uses piece `piece` of a root atom with `pieceCount`
// pieces, whose star's leader is `leader`: whether it touches the star, and
// the corresponding sub-digit of its key where known. Of several, the first on
// the side `preferOutput` names (the side of the key's end the piece is held
// at) wins over the other side.
PieceUse useOf(const llvm::IntEqClasses &stars, unsigned leader,
               const StepGraph::Occurrence &occurrence,
               const ChildPieces &child, size_t piece, size_t pieceCount,
               bool preferOutput) {
  PieceUse use;
  std::optional<ChildEntryRef> preferred, other;
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes))
    for (auto [atom, digit] : llvm::enumerate(digits)) {
      if (stars.findLeader(digit) != leader)
        continue;
      use.touched = true;
      const SmallVector<SubDigit> &pieces = child.axes[axis][atom];
      if (pieces.size() != pieceCount)
        continue;
      for (bool isOutput : {false, true}) {
        ArrayRef<SubDigit> list =
            isOutput ? child.table.outputs : child.table.inputs;
        const SubDigit *found = llvm::find(list, pieces[piece]);
        if (found == list.end())
          continue;
        auto &slot = isOutput == preferOutput ? preferred : other;
        if (!slot)
          slot = ChildEntryRef{isOutput, size_t(found - list.begin())};
      }
    }
  use.childEntry = preferred ? preferred : other;
  return use;
}

ApplicationUses applicationUses(DerivationCache::Access &derivation,
                                StructureCache &structures, KeyId key,
                                const StepGraph &graph, const Table &table,
                                ArrayRef<unsigned> children) {
  BottomUpExpander &expander = derivation.expander;
  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  SmallVector<ChildPieces> childPieces =
      llvm::map_to_vector(children, [&](unsigned occurrence) {
        return childPiecesOf(derivation, structures, graph,
                             graph.occurrences[occurrence]);
      });

  // The children an end reaches: those before the first relayout on the input
  // side and after the last on the output side.
  size_t firstBreak = graph.occurrences.size();
  int64_t lastBreak = -1;
  for (auto [index, occurrence] : llvm::enumerate(graph.occurrences))
    if (expander.key(occurrence.key).getKind() == kRelayoutKind) {
      firstBreak = std::min(firstBreak, index);
      lastBreak = index;
    }
  auto reaches = [&](bool isOutput, unsigned occurrence) {
    return isOutput ? static_cast<int64_t>(occurrence) > lastBreak
                    : occurrence < firstBreak;
  };

  ApplicationUses result;
  result.input.uses.resize(table.inputs.size());
  result.input.held.assign(table.inputs.size(), false);
  result.output.uses.resize(table.outputs.size());
  result.output.held.assign(table.outputs.size(), false);

  ArrayRef<int64_t> axisExtents = expander.key(key).getRoles().getAxisExtents();
  for (auto [axis, digits] : llvm::enumerate(graph.external)) {
    SmallVector<SmallVector<SubDigit>> atoms =
        atomSubDigits(graph, axisExtents, axis);
    for (auto [digit, pieces] : llvm::zip_equal(digits, atoms)) {
      unsigned leader = stars.findLeader(digit);
      for (auto [piece, subDigit] : llvm::enumerate(pieces))
        for (bool isOutput : {false, true}) {
          ArrayRef<SubDigit> list = isOutput ? table.outputs : table.inputs;
          const SubDigit *found = llvm::find(list, subDigit);
          if (found == list.end())
            continue;
          size_t index = found - list.begin();
          ApplicationUses::Side &side = isOutput ? result.output : result.input;
          side.held[index] = true;
          for (auto [position, occurrence] : llvm::enumerate(children)) {
            if (!reaches(isOutput, occurrence))
              continue;
            PieceUse use =
                useOf(stars, leader, graph.occurrences[occurrence],
                      childPieces[position], piece, pieces.size(), isOutput);
            if (use.touched)
              side.uses[index].push_back(
                  {static_cast<unsigned>(position), use.childEntry});
          }
        }
    }
  }
  return result;
}

// The move counts of a candidate that chooses `chosen[i]` for the i-th
// non-relayout occurrence (unused at the root depth), aligned with the key's
// table.
void candidateEntries(const ApplicationUses &uses, ChargeDepth depth,
                      ArrayRef<const ChargeSummary *> chosen,
                      ChargeSummary &candidate) {
  auto fill = [&](const ApplicationUses::Side &side,
                  SmallVector<MoveCount> &entries) {
    for (auto [index, held] : llvm::enumerate(side.held)) {
      MoveCount moves = held ? 0 : kUnshardable;
      for (const Use &use : side.uses[index]) {
        MoveCount entry = 1;
        if (depth == ChargeDepth::Recursive && use.childEntry) {
          const ChargeSummary &summary = *chosen[use.occurrence];
          entry = std::min<MoveCount>(
              1, (use.childEntry->isOutput
                      ? summary.output
                      : summary.input)[use.childEntry->index]);
        }
        moves += entry;
      }
      entries.push_back(moves);
    }
  };
  fill(uses.input, candidate.input);
  fill(uses.output, candidate.output);
}

// What the base step charges for holding `subDigit`, by the signature kind of
// its axis: a Local axis cannot be held, a Parallel one is held for free, and
// a CustomTerminal one costs a move.
MoveCount baseEntry(const PropagationKey &key, SubDigit subDigit) {
  switch (key.getSpec().description.signature.axes[subDigit.axis].getKind()) {
  case AxisSignature::Kind::Local:
    return kUnshardable;
  case AxisSignature::Kind::Parallel:
    return 0;
  case AxisSignature::Kind::CustomTerminal:
    return 1;
  case AxisSignature::Kind::Reduce:
  case AxisSignature::Kind::Custom:
    llvm::report_fatal_error(
        "not yet implemented: charges of a key with a reduce or custom axis");
  }
  llvm_unreachable("covered switch");
}

} // namespace

const FrontierPolicy *lookupFrontierPolicy(StringRef name) {
  for (const auto &policy : policies())
    if (policy->name() == name)
      return policy.get();
  return nullptr;
}

SmallVector<StringRef> frontierPolicyNames() {
  return llvm::map_to_vector(policies(),
                             [](const auto &policy) { return policy->name(); });
}

Pricer countPricer(BottomUpExpander &expander) {
  return [&expander](KeyId key) -> Cost {
    return expander.key(key).getKind() == kRelayoutKind ? 0 : 1;
  };
}

Cost estimate(const ChargeFrontier &frontier, const ChargeSummary &summary,
              ArrayRef<SubDigit> heldInputs, ArrayRef<SubDigit> heldOutputs,
              Cost movePrice) {
  MoveCount moves = 0;
  auto add = [&](ArrayRef<SubDigit> list, ArrayRef<SubDigit> held,
                 ArrayRef<MoveCount> entries) {
    for (SubDigit subDigit : held) {
      const SubDigit *found = llvm::find(list, subDigit);
      moves +=
          found == list.end() ? kUnshardable : entries[found - list.begin()];
    }
  };
  add(frontier.inputs, heldInputs, summary.input);
  add(frontier.outputs, heldOutputs, summary.output);
  if (std::isinf(moves))
    return kUnshardable;
  return summary.local + movePrice * moves;
}

Cost estimate(const ChargeFrontier &frontier, ArrayRef<SubDigit> heldInputs,
              ArrayRef<SubDigit> heldOutputs, Cost movePrice) {
  Cost best = kUnshardable;
  for (const ChargeSummary &summary : frontier.summaries)
    best = std::min(
        best, estimate(frontier, summary, heldInputs, heldOutputs, movePrice));
  return best;
}

ChargeCache::Entry ChargeCache::build(DerivationCache::Access &derivation,
                                      KeyId key, ChargeDepth depth,
                                      const FrontierPolicy &policy,
                                      unsigned size, const Pricer &pricer) {
  BottomUpExpander &expander = derivation.expander;
  const PropagationKey &propagationKey = expander.key(key);
  const Table &table = structures.table(derivation, key);
  Entry result;
  result.frontier.inputs = table.inputs;
  result.frontier.outputs = table.outputs;

  // The base step: the key's term with every mesh digit local.
  SmallVector<unsigned> ruleIndexes = ruleStepIndexesOf(expander, key);
  for (auto [index, step] : llvm::enumerate(expander.steps(key))) {
    if (!step.isBase())
      continue;
    ChargeSummary base;
    base.local = pricer(key);
    for (SubDigit subDigit : table.inputs)
      base.input.push_back(baseEntry(propagationKey, subDigit));
    for (SubDigit subDigit : table.outputs)
      base.output.push_back(baseEntry(propagationKey, subDigit));
    base.origin.emplace_back(StepRef{key, static_cast<unsigned>(index)}, 1.0);
    result.candidates.push_back(std::move(base));
  }

  SmallVector<const StepGraph *> graphs = expander.graphs(key, ruleIndexes);
  for (auto [stepIndex, graph] : llvm::zip_equal(ruleIndexes, graphs)) {
    SmallVector<unsigned> children;
    SmallVector<const ChargeFrontier *> childFrontiers;
    for (auto [index, occurrence] : llvm::enumerate(graph->occurrences)) {
      if (expander.key(occurrence.key).getKind() == kRelayoutKind)
        continue;
      children.push_back(index);
      childFrontiers.push_back(
          &entry(derivation, occurrence.key, depth, policy, size, pricer)
               .frontier);
    }
    ApplicationUses uses =
        applicationUses(derivation, structures, key, *graph, table, children);

    // Every choice of one summary per child. At the root depth each child has a
    // single choice: its bestLocal is the local cost, and its entries are not
    // read.
    auto choices = [&](size_t child) -> size_t {
      return depth == ChargeDepth::Root
                 ? 1
                 : childFrontiers[child]->summaries.size();
    };
    SmallVector<size_t> chosen(children.size(), 0);
    while (true) {
      ChargeSummary candidate;
      candidate.local = 0;
      for (auto [child, frontier] : llvm::enumerate(childFrontiers))
        candidate.local += depth == ChargeDepth::Root
                               ? frontier->bestLocal
                               : frontier->summaries[chosen[child]].local;
      SmallVector<const ChargeSummary *> summaries;
      for (auto [child, frontier] : llvm::enumerate(childFrontiers))
        summaries.push_back(&frontier->summaries[chosen[child]]);
      candidateEntries(uses, depth, summaries, candidate);
      candidate.origin.emplace_back(
          StepRef{key, static_cast<unsigned>(stepIndex)}, 1.0);
      result.candidates.push_back(std::move(candidate));

      size_t position = 0;
      while (position < chosen.size() &&
             ++chosen[position] == choices(position))
        chosen[position++] = 0;
      if (position == chosen.size())
        break;
    }
  }

  result.frontier.bestLocal = result.candidates.front().local;
  for (const ChargeSummary &candidate : result.candidates)
    result.frontier.bestLocal =
        std::min(result.frontier.bestLocal, candidate.local);
  result.frontier.summaries = policy.reduce(result.candidates, size);
  return result;
}

const ChargeCache::Entry &
ChargeCache::entry(DerivationCache::Access &derivation, KeyId key,
                   ChargeDepth depth, const FrontierPolicy &policy,
                   unsigned size, const Pricer &pricer) {
  assert(size >= 1 && "a frontier holds at least one summary");
  if (!pricerType)
    pricerType = &pricer.target_type();
  else if (*pricerType != pricer.target_type())
    llvm::report_fatal_error(
        "a ChargeCache memoises frontiers for one pricer; got a different "
        "pricer than the one it was first used with");
  MemoKey memoKey{key, depth, policy.name().str(), size};
  auto found = memo.find(memoKey);
  if (found != memo.end())
    return found->second;
  if (llvm::is_contained(charging, key))
    llvm::report_fatal_error("the charges of a key reach the key itself");
  charging.push_back(key);
  Entry built = build(derivation, key, depth, policy, size, pricer);
  charging.pop_back();
  return memo.emplace(std::move(memoKey), std::move(built)).first->second;
}

const ChargeFrontier &ChargeCache::frontier(DerivationCache::Access &derivation,
                                            KeyId key, ChargeDepth depth,
                                            const FrontierPolicy &policy,
                                            unsigned size,
                                            const Pricer &pricer) {
  return entry(derivation, key, depth, policy, size, pricer).frontier;
}

ArrayRef<ChargeSummary>
ChargeCache::candidates(DerivationCache::Access &derivation, KeyId key,
                        ChargeDepth depth, const FrontierPolicy &policy,
                        unsigned size, const Pricer &pricer) {
  return entry(derivation, key, depth, policy, size, pricer).candidates;
}

SmallVector<std::pair<StepRef, Cost>>
ChargeCache::orderApplications(DerivationCache::Access &derivation, KeyId key,
                               ChargeDepth depth, const FrontierPolicy &policy,
                               unsigned size, const Pricer &pricer,
                               ArrayRef<SubDigit> heldInputs,
                               ArrayRef<SubDigit> heldOutputs, Cost movePrice) {
  const Entry &built = entry(derivation, key, depth, policy, size, pricer);
  SmallVector<std::pair<StepRef, Cost>> ordered;
  for (const ChargeSummary &candidate : built.candidates) {
    StepRef step = candidate.origin.front().first;
    if (derivation.expander.step(step).isBase())
      continue;
    Cost cost =
        estimate(built.frontier, candidate, heldInputs, heldOutputs, movePrice);
    auto found = llvm::find_if(ordered, [&](const auto &known) {
      return known.first.index == step.index;
    });
    if (found == ordered.end())
      ordered.emplace_back(step, cost);
    else
      found->second = std::min(found->second, cost);
  }
  llvm::stable_sort(ordered, [](const auto &lhs, const auto &rhs) {
    return lhs.second < rhs.second;
  });
  return ordered;
}

ChargeCache &getChargeCache(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getChargeCache();
}

} // namespace mlir::enzyme::distributed
