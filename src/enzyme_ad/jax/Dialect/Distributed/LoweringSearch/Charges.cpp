#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include <deque>

namespace mlir::enzyme::distributed {

namespace {

//===----------------------------------------------------------------------===//
// Policies
//===----------------------------------------------------------------------===//

// Every candidate is a seat.
class AllPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "all"; }

  SmallVector<unsigned> seats(ArrayRef<BlameSummary> candidates,
                              unsigned) const override {
    return llvm::to_vector(llvm::seq<unsigned>(0, candidates.size()));
  }
};

const SmallVector<std::unique_ptr<FrontierPolicy>> &policies() {
  static const SmallVector<std::unique_ptr<FrontierPolicy>> registered = [] {
    SmallVector<std::unique_ptr<FrontierPolicy>> all;
    all.push_back(std::make_unique<AllPolicy>());
    return all;
  }();
  return registered;
}

//===----------------------------------------------------------------------===//
// Composition
//
// A rule step is a chain of occurrences from the key's input tensor to its
// output tensor. A candidate of the key applies one step and chooses, for each
// occurrence that reads the input tensor or writes the output tensor, a seat of
// that occurrence's key's frontier. The candidate's items are:
//
//   - the rule's compute overhead: what the occurrences cost together over the
//     key's all-local cost, on every sub-digit the base step cannot hold;
//   - the chosen seats' items, restricted to the side the occurrence touches,
//     remapped to the key's sub-digits and scaled by how many times the
//     occurrence runs;
//   - per relayout, one communication item over every sub-digit not carried
//     through it as batch: a relayout is where the layout changes, so holding
//     any of them pays its exchange once.
//
// Its support is the sub-digits that every occurrence using them can hold. An
// occurrence that batches a sub-digit, or does not touch it, does not use it.
// An occurrence between the ends chooses no seat and adds no end. Relayouts
// there still pay their exchanges, and all-Parallel stages (a twiddle) hold
// every sub-digit.
//===----------------------------------------------------------------------===//

// Marks a table bit with no counterpart in the step's key.
constexpr int kNoBit = -1;

// An occurrence that reads the step's input tensor or writes its output
// tensor, and how its key's sub-digits correspond to the step's key's.
struct EndOccurrence {
  unsigned occurrence;
  // How many times the occurrence runs over the key's operand: the extent of
  // the digits its tensors carry as batch.
  uint64_t batch;
  // Per bit of the occurrence's key's table, the bit of the step's key it is a
  // piece of on the side the occurrence touches, or kNoBit.
  SmallVector<int> keyBit;
  // The (occurrence bit, key bit) pairs of the sub-digits the occurrence uses.
  SmallVector<std::pair<unsigned, unsigned>> uses;
};

// A relayout of the step: its exchange is paid once by any sub-digit in `mask`.
struct RelayoutExchange {
  SubDigitMask mask;
  Cost amount;
};

// What a rule step contributes to every candidate that applies it, whatever
// seats it chooses.
struct ApplicationFacts {
  // The key's sub-digits the step has a piece for. The others cannot be held
  // by the step.
  SubDigitMask held;
  // The sub-digits an end occurrence uses without a corresponding sub-digit of
  // its own key to hold: no seat can support them.
  SubDigitMask blocked;
  SmallVector<EndOccurrence> ends;
  // The overhead of the step's occurrences over the key's all-local cost.
  Cost ruleAmount = 0;
  SmallVector<RelayoutExchange> exchanges;
};

// A piece of a root atom: its bit and the star it travels with.
struct RootPiece {
  unsigned bit;
  bool isOutput;
  unsigned leader;
  // The index of the piece in its atom, and the atom's piece count.
  size_t index, count;
  SubDigit subDigit;
};

// How many times `occurrence` runs: the extent of the digits its input tensor
// carries as batch.
uint64_t batchExtentOf(const StepGraph &graph,
                       const StepGraph::Occurrence &occurrence) {
  uint64_t extent = 1;
  for (DigitId digit : replicatedDigits(graph, occurrence, 0))
    extent *= graph.digitExtents[digit];
  return extent;
}

// Whether the star with leader `leader` is carried through `relayout` as batch
// on both its tensors, so that it moves with no exchange.
bool passesAsBatch(const llvm::IntEqClasses &stars, const StepGraph &graph,
                   const StepGraph::Occurrence &relayout, unsigned leader) {
  auto inStar = [&](DigitId digit) {
    return stars.findLeader(digit) == leader;
  };
  for (const auto &digits : relayout.axes)
    if (llvm::any_of(digits, inStar))
      return false;
  return llvm::any_of(replicatedDigits(graph, relayout, 0), inStar) &&
         llvm::any_of(replicatedDigits(graph, relayout, 1), inStar);
}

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

// How `occurrence` uses a root piece: whether it touches the piece's star and,
// of its key's table on the piece's side, the bit of the sub-digit that is the
// same piece of the same extent. A differently factored digit has no such
// sub-digit.
struct PieceUse {
  bool touched = false;
  std::optional<unsigned> childBit;
};

PieceUse useOf(const llvm::IntEqClasses &stars,
               const StepGraph::Occurrence &occurrence,
               const ChildPieces &child, const RootPiece &piece) {
  PieceUse use;
  ArrayRef<SubDigit> list =
      piece.isOutput ? child.table.outputs : child.table.inputs;
  unsigned offset = piece.isOutput ? child.table.inputs.size() : 0;
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes))
    for (auto [atom, digit] : llvm::enumerate(digits)) {
      if (stars.findLeader(digit) != piece.leader)
        continue;
      use.touched = true;
      const SmallVector<SubDigit> &pieces = child.axes[axis][atom];
      if (pieces.size() != piece.count ||
          pieces[piece.index].extent != piece.subDigit.extent)
        continue;
      const SubDigit *found = llvm::find(list, pieces[piece.index]);
      if (found != list.end() && !use.childBit)
        use.childBit = offset + (found - list.begin());
    }
  return use;
}

// The sub-digits the base step of `key` holds: those on its Parallel axes. A
// Local axis cannot be held and a CustomTerminal one only by a rule.
SubDigitMask baseSupportOf(const PropagationKey &key, const Table &table) {
  SubDigitMask support(table.inputs.size() + table.outputs.size());
  unsigned bit = 0;
  for (ArrayRef<SubDigit> list :
       {ArrayRef(table.inputs), ArrayRef(table.outputs)})
    for (SubDigit subDigit : list) {
      switch (
          key.getSpec().description.signature.axes[subDigit.axis].getKind()) {
      case AxisSignature::Kind::Parallel:
        support.set(bit);
        break;
      case AxisSignature::Kind::Local:
      case AxisSignature::Kind::CustomTerminal:
        break;
      case AxisSignature::Kind::Reduce:
      case AxisSignature::Kind::Custom:
        llvm::report_fatal_error(
            "not yet implemented: charges of a key with a reduce or custom "
            "axis");
      }
      ++bit;
    }
  return support;
}

// Whether every axis of `key` is Parallel, so that its base step holds every
// sub-digit.
bool isAllParallel(const PropagationKey &key) {
  return llvm::all_of(key.getSpec().description.signature.axes,
                      [](const AxisSignature &axis) {
                        return axis.getKind() == AxisSignature::Kind::Parallel;
                      });
}

// The base candidates of `key`: its term with every mesh digit local, which
// carries no items.
SmallVector<BlameSummary> baseCandidatesOf(BottomUpExpander &expander,
                                           KeyId key, const Table &table) {
  SubDigitMask support = baseSupportOf(expander.key(key), table);
  SmallVector<BlameSummary> candidates;
  for (auto [index, step] : llvm::enumerate(expander.steps(key)))
    if (step.isBase())
      candidates.push_back(
          {support, {}, {}, StepRef{key, static_cast<unsigned>(index)}});
  return candidates;
}

ApplicationFacts applicationFacts(DerivationCache::Access &derivation,
                                  StructureCache &structures, KeyId key,
                                  const StepGraph &graph, const Table &table,
                                  const Pricer &pricer) {
  BottomUpExpander &expander = derivation.expander;
  assert(graph.inputs.size() == 1 && graph.outputs.size() == 1 &&
         "a step with an occurrence chain has one input and one output");
  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  size_t numBits = table.inputs.size() + table.outputs.size();

  // The step's pieces of the key's sub-digits.
  ApplicationFacts facts;
  facts.held = SubDigitMask(numBits);
  facts.blocked = SubDigitMask(numBits);
  SmallVector<RootPiece> pieces;
  ArrayRef<int64_t> axisExtents = expander.key(key).getRoles().getAxisExtents();
  for (auto [axis, digits] : llvm::enumerate(graph.external)) {
    SmallVector<SmallVector<SubDigit>> atoms =
        atomSubDigits(graph, axisExtents, axis);
    for (auto [digit, atom] : llvm::zip_equal(digits, atoms))
      for (auto [index, subDigit] : llvm::enumerate(atom))
        for (bool isOutput : {false, true}) {
          ArrayRef<SubDigit> list = isOutput ? table.outputs : table.inputs;
          const SubDigit *found = llvm::find(list, subDigit);
          if (found == list.end())
            continue;
          unsigned bit =
              (isOutput ? table.inputs.size() : 0) + (found - list.begin());
          facts.held.set(bit);
          pieces.push_back({bit, isOutput, stars.findLeader(digit), index,
                            atom.size(), subDigit});
        }
  }

  Cost occurrencesCost = 0;
  for (auto [index, occurrence] : llvm::enumerate(graph.occurrences)) {
    const PropagationKey &occurrenceKey = expander.key(occurrence.key);
    assert(occurrence.tensorIndices.size() == 2 &&
           "an occurrence in a chain has one input and one output");
    uint64_t batch = batchExtentOf(graph, occurrence);
    occurrencesCost += batch * pricer(occurrence.key);

    if (occurrenceKey.getKind() == kRelayoutKind) {
      SubDigitMask mask(numBits);
      mask.set();
      for (const RootPiece &piece : pieces)
        if (passesAsBatch(stars, graph, occurrence, piece.leader))
          mask.reset(piece.bit);
      facts.exchanges.push_back(
          {std::move(mask), static_cast<Cost>(volumeOf(occurrenceKey)) *
                                static_cast<Cost>(batch)});
      continue;
    }

    bool readsInput = occurrence.tensorIndices.front() == graph.inputs.front();
    bool writesOutput =
        occurrence.tensorIndices.back() == graph.outputs.front();
    if (!readsInput && !writesOutput) {
      if (!isAllParallel(occurrenceKey))
        llvm::report_fatal_error(
            "not yet implemented: charges of a step with an interior stage "
            "that is not all-Parallel");
      continue;
    }

    ChildPieces child =
        childPiecesOf(derivation, structures, graph, occurrence);
    EndOccurrence end;
    end.occurrence = index;
    end.batch = batch;
    end.keyBit.assign(child.table.inputs.size() + child.table.outputs.size(),
                      kNoBit);
    for (const RootPiece &piece : pieces) {
      if (!(piece.isOutput ? writesOutput : readsInput))
        continue;
      PieceUse use = useOf(stars, occurrence, child, piece);
      if (!use.touched)
        continue;
      if (!use.childBit) {
        facts.blocked.set(piece.bit);
        continue;
      }
      end.keyBit[*use.childBit] = piece.bit;
      end.uses.emplace_back(*use.childBit, piece.bit);
    }
    facts.ends.push_back(std::move(end));
  }
  facts.ruleAmount = std::max<Cost>(0, occurrencesCost - pricer(key));
  return facts;
}

// The bits of `mask`, a mask over an end occurrence's key's table, in the
// step's key's table; those with no counterpart are dropped.
SubDigitMask remap(const SubDigitMask &mask, ArrayRef<int> keyBit,
                   size_t numBits) {
  SubDigitMask result(numBits);
  for (unsigned bit : mask.set_bits())
    if (keyBit[bit] != kNoBit)
      result.set(keyBit[bit]);
  return result;
}

// Adds `amount` over `mask` to `items`, merging it into the item with the same
// mask. Empty masks and zero amounts are dropped.
void addItem(SmallVector<BlameItem> &items, SubDigitMask mask, Cost amount) {
  if (mask.none() || amount == 0)
    return;
  BlameItem *same = llvm::find_if(
      items, [&](const BlameItem &item) { return item.mask == mask; });
  if (same != items.end())
    same->amount += amount;
  else
    items.push_back({std::move(mask), amount});
}

// The candidate that applies `step` and chooses `chosen[i]` for the i-th end
// occurrence. `notBase` is every sub-digit the key's base step cannot hold.
BlameSummary compose(const ApplicationFacts &facts,
                     ArrayRef<const BlameSummary *> chosen, StepRef step,
                     const SubDigitMask &notBase) {
  size_t numBits = facts.held.size();
  BlameSummary candidate{facts.held, {}, {}, step};
  candidate.support.reset(facts.blocked);
  for (auto [end, seat] : llvm::zip_equal(facts.ends, chosen))
    for (auto [childBit, keyBit] : end.uses)
      if (!seat->support[childBit])
        candidate.support.reset(keyBit);
  const SubDigitMask &support = candidate.support;

  auto restricted = [&](SubDigitMask mask) {
    mask &= support;
    return mask;
  };
  addItem(candidate.compute, restricted(notBase), facts.ruleAmount);
  for (const RelayoutExchange &exchange : facts.exchanges)
    addItem(candidate.communication, restricted(exchange.mask),
            exchange.amount);
  for (auto [end, seat] : llvm::zip_equal(facts.ends, chosen)) {
    for (const BlameItem &item : seat->compute)
      addItem(candidate.compute,
              restricted(remap(item.mask, end.keyBit, numBits)),
              item.amount * end.batch);
    for (const BlameItem &item : seat->communication)
      addItem(candidate.communication,
              restricted(remap(item.mask, end.keyBit, numBits)),
              item.amount * end.batch);
  }
  return candidate;
}

SubDigitMask heldMaskOf(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs, unsigned &outside) {
  SubDigitMask held(frontier.inputs.size() + frontier.outputs.size());
  auto add = [&](ArrayRef<SubDigit> list, ArrayRef<SubDigit> subDigits,
                 unsigned offset) {
    for (SubDigit subDigit : subDigits) {
      const SubDigit *found = llvm::find(list, subDigit);
      if (found == list.end())
        ++outside;
      else
        held.set(offset + (found - list.begin()));
    }
  };
  add(frontier.inputs, heldInputs, 0);
  add(frontier.outputs, heldOutputs, frontier.inputs.size());
  return held;
}

// The estimate of `summary` for the held sub-digits `held`, of which `outside`
// more have no bit in the frontier.
ChargeEstimate estimateOf(const ChargeFrontier &frontier,
                          const BlameSummary &summary, const SubDigitMask &held,
                          unsigned outside) {
  SubDigitMask unsupported = held;
  unsupported.reset(summary.support);
  // Items lie inside the support, so the unsupported sub-digits add nothing.
  return {outside + static_cast<unsigned>(unsupported.count()),
          blameOf(summary, held, frontier.linkPrice)};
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

uint64_t volumeOf(const PropagationKey &key) {
  OperatorAxesAttr roles = key.getRoles();
  uint64_t volume = 1;
  for (size_t axis : keySidesOf(roles).inputs)
    volume *= roles.getAxisExtents()[axis];
  return volume;
}

Pricer elementPricer(BottomUpExpander &expander) {
  return [&expander](KeyId key) -> Cost {
    return static_cast<Cost>(volumeOf(expander.key(key)));
  };
}

Cost blameOf(const BlameSummary &summary, const SubDigitMask &held,
             Cost linkPrice) {
  Cost total = 0;
  for (const BlameItem &item : summary.compute)
    if (item.mask.anyCommon(held))
      total += item.amount;
  for (const BlameItem &item : summary.communication)
    if (item.mask.anyCommon(held))
      total += linkPrice * item.amount;
  return total;
}

ChargeEstimate estimate(const ChargeFrontier &frontier,
                        const BlameSummary &summary,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs) {
  unsigned outside = 0;
  SubDigitMask held = heldMaskOf(frontier, heldInputs, heldOutputs, outside);
  return estimateOf(frontier, summary, held, outside);
}

ChargeEstimate estimate(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs) {
  std::optional<ChargeEstimate> best;
  for (unsigned seat : frontier.seats) {
    ChargeEstimate candidate =
        estimate(frontier, frontier.candidates[seat], heldInputs, heldOutputs);
    if (!best || candidate < *best)
      best = candidate;
  }
  assert(best && "a frontier has a seat");
  return *best;
}

ChargeFrontier ChargeCache::build(DerivationCache::Access &derivation,
                                  KeyId key, ChargeDepth depth,
                                  const FrontierPolicy &policy, unsigned size,
                                  Cost linkPrice, const Pricer &pricer) {
  BottomUpExpander &expander = derivation.expander;
  const Table &table = structures.table(derivation, key);
  ChargeFrontier result;
  result.inputs = table.inputs;
  result.outputs = table.outputs;
  result.local = pricer(key);
  result.linkPrice = linkPrice;

  result.candidates = baseCandidatesOf(expander, key, table);
  SubDigitMask notBase = baseSupportOf(expander.key(key), table);
  notBase.flip();

  // Storage for the base candidates of the root depth, which stay valid while
  // pointers to them are held.
  std::deque<BlameSummary> rootBases;
  SmallVector<unsigned> ruleIndexes = ruleStepIndexesOf(expander, key);
  SmallVector<const StepGraph *> graphs = expander.graphs(key, ruleIndexes);
  for (auto [stepIndex, graph] : llvm::zip_equal(ruleIndexes, graphs)) {
    ApplicationFacts facts =
        applicationFacts(derivation, structures, key, *graph, table, pricer);

    // The candidates each end occurrence chooses among: at the root depth only
    // its key's base candidate, which needs no frontier.
    SmallVector<SmallVector<const BlameSummary *>> choices;
    for (const EndOccurrence &end : facts.ends) {
      KeyId child = graph->occurrences[end.occurrence].key;
      if (depth == ChargeDepth::Root) {
        rootBases.push_back(
            baseCandidatesOf(expander, child,
                             structures.table(derivation, child))
                .front());
        choices.push_back({&rootBases.back()});
        continue;
      }
      const ChargeFrontier &frontier =
          entry(derivation, child, depth, policy, size, linkPrice, pricer);
      choices.emplace_back();
      for (unsigned seat : frontier.seats)
        choices.back().push_back(&frontier.candidates[seat]);
    }

    // Every choice of one candidate per end occurrence.
    SmallVector<size_t> chosen(facts.ends.size(), 0);
    StepRef step{key, static_cast<unsigned>(stepIndex)};
    while (true) {
      SmallVector<const BlameSummary *> seats;
      for (auto [end, options] : llvm::zip_equal(chosen, choices))
        seats.push_back(options[end]);
      result.candidates.push_back(compose(facts, seats, step, notBase));

      size_t position = 0;
      while (position < chosen.size() &&
             ++chosen[position] == choices[position].size())
        chosen[position++] = 0;
      if (position == chosen.size())
        break;
    }
  }

  result.seats = policy.seats(result.candidates, size);
  return result;
}

const ChargeFrontier &ChargeCache::entry(DerivationCache::Access &derivation,
                                         KeyId key, ChargeDepth depth,
                                         const FrontierPolicy &policy,
                                         unsigned size, Cost linkPrice,
                                         const Pricer &pricer) {
  assert(size >= 1 && "a frontier holds at least one seat");
  if (!pricerType)
    pricerType = &pricer.target_type();
  else if (*pricerType != pricer.target_type())
    llvm::report_fatal_error(
        "a ChargeCache memoises frontiers for one pricer; got a different "
        "pricer than the one it was first used with");
  MemoKey memoKey{key, depth, policy.name().str(), size, linkPrice};
  auto found = memo.find(memoKey);
  if (found != memo.end())
    return found->second;
  if (llvm::is_contained(charging, key))
    llvm::report_fatal_error("the charges of a key reach the key itself");
  charging.push_back(key);
  ChargeFrontier built =
      build(derivation, key, depth, policy, size, linkPrice, pricer);
  charging.pop_back();
  return memo.emplace(std::move(memoKey), std::move(built)).first->second;
}

const ChargeFrontier &ChargeCache::frontier(DerivationCache::Access &derivation,
                                            KeyId key, ChargeDepth depth,
                                            const FrontierPolicy &policy,
                                            unsigned size, Cost linkPrice,
                                            const Pricer &pricer) {
  return entry(derivation, key, depth, policy, size, linkPrice, pricer);
}

SmallVector<std::pair<StepRef, ChargeEstimate>> ChargeCache::orderApplications(
    DerivationCache::Access &derivation, KeyId key, ChargeDepth depth,
    const FrontierPolicy &policy, unsigned size, Cost linkPrice,
    const Pricer &pricer, ArrayRef<SubDigit> heldInputs,
    ArrayRef<SubDigit> heldOutputs) {
  const ChargeFrontier &built =
      entry(derivation, key, depth, policy, size, linkPrice, pricer);
  unsigned outside = 0;
  SubDigitMask held = heldMaskOf(built, heldInputs, heldOutputs, outside);
  SmallVector<std::pair<StepRef, ChargeEstimate>> ordered;
  for (const BlameSummary &candidate : built.candidates) {
    if (derivation.expander.step(candidate.origin).isBase())
      continue;
    ChargeEstimate cost = estimateOf(built, candidate, held, outside);
    auto found = llvm::find_if(ordered, [&](const auto &known) {
      return known.first.index == candidate.origin.index;
    });
    if (found == ordered.end())
      ordered.emplace_back(candidate.origin, cost);
    else if (cost < found->second)
      found->second = cost;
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
