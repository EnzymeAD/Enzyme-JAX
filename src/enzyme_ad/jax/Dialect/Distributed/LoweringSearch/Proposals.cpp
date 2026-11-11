#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Proposals.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"

#include <cmath>
#include <map>

namespace mlir::enzyme::distributed {

namespace {

constexpr unsigned kImpossible = Table::kImpossible;

// The index of `subDigit` in `list`, or nullopt when it is not listed.
std::optional<size_t> indexIn(ArrayRef<SubDigit> list, SubDigit subDigit) {
  auto found = llvm::find(list, subDigit);
  if (found == list.end())
    return std::nullopt;
  return found - list.begin();
}

// Whether the class's stars are on the relayout's tensors, as batch or as
// digits of the occurrence's key axes.
bool classIsOnRelayout(const Application &application, size_t classIndex,
                       unsigned relayout) {
  return application.classes[classIndex].role[relayout].kind !=
         OccurrenceRole::Kind::Idle;
}

//===----------------------------------------------------------------------===//
// Mask proposals and placement
//===----------------------------------------------------------------------===//

// Every on/off pattern over the classes that are on the relayout's tensors:
// the slots of the classes that are on. The two end copies, which hold the
// slots of the key's own input and output sub-digits, are added after them.
// Masks are deduplicated.
class ClassPatternsProposal : public MaskProposal {
public:
  StringRef name() const override { return "class-patterns"; }

  SmallVector<SlotMask> propose(const BreakSite &site) const override {
    SmallVector<size_t> classes;
    for (size_t index = 0; index < site.application.classes.size(); ++index)
      if (classIsOnRelayout(site.application, index, site.relayout))
        classes.push_back(index);
    if (classes.size() > kMaxClasses)
      llvm::report_fatal_error(
          "not yet implemented: class patterns of an application with more "
          "than " +
          Twine(kMaxClasses) + " classes on its relayout");

    SmallVector<SlotMask> masks;
    auto add = [&](SlotMask mask) {
      llvm::sort(mask);
      mask.erase(llvm::unique(mask), mask.end());
      if (!llvm::is_contained(masks, mask))
        masks.push_back(std::move(mask));
    };
    for (uint64_t pattern = 0; pattern < (uint64_t{1} << classes.size());
         ++pattern) {
      SlotMask mask;
      for (auto [slot, info] : llvm::enumerate(site.slots.slots))
        for (auto [bit, classIndex] : llvm::enumerate(classes))
          if (info.classIndex == classIndex && ((pattern >> bit) & 1))
            mask.push_back(slot);
      add(std::move(mask));
    }
    for (const SlotLayout &layout : {site.input, site.outputEnd}) {
      SlotMask mask;
      for (std::optional<unsigned> slot : layout)
        if (slot)
          mask.push_back(*slot);
      add(std::move(mask));
    }
    return masks;
  }
};

// Each mesh digit, in canonical order, takes the free slot of the mask and of
// its extent that costs it the fewest events (to the slot from its sub-digit at
// the key's input, and from it to its sub-digit at the key's output), or holds
// nothing when that is cheaper. Ties go to the slot its input sub-digit has,
// then the one its output sub-digit has, then any other slot, then nothing.
class GreedyPlacement : public PlacementPolicy {
public:
  StringRef name() const override { return "greedy"; }

  SlotLayout place(const BreakSite &site, const SlotMask &mask) const override {
    SlotLayout layout(site.key.numMeshDigits());
    SmallVector<unsigned> free = mask;
    for (size_t digit = 0; digit < layout.size(); ++digit) {
      using Score = std::tuple<unsigned, unsigned>;
      std::optional<unsigned> bestSlot;
      std::optional<Score> best;
      auto consider = [&](std::optional<unsigned> slot, unsigned preference) {
        unsigned events =
            addEvents(site.toBreak(digit, slot), site.fromBreak(digit, slot));
        if (events == kImpossible)
          return;
        Score score{events, preference};
        if (!best || score < *best) {
          best = score;
          bestSlot = slot;
        }
      };
      for (unsigned slot : free) {
        if (site.slots.slots[slot].extent != site.key.meshExtents[digit])
          continue;
        consider(slot, site.input[digit] == slot       ? 0
                       : site.outputEnd[digit] == slot ? 1
                                                       : 2);
      }
      consider(std::nullopt, 3);
      layout[digit] = bestSlot;
      if (bestSlot)
        free.erase(llvm::find(free, *bestSlot));
    }
    return layout;
  }
};

const SmallVector<std::unique_ptr<MaskProposal>> &maskProposals() {
  static const SmallVector<std::unique_ptr<MaskProposal>> registered = [] {
    SmallVector<std::unique_ptr<MaskProposal>> policies;
    policies.push_back(std::make_unique<ClassPatternsProposal>());
    return policies;
  }();
  return registered;
}

const SmallVector<std::unique_ptr<PlacementPolicy>> &placementPolicies() {
  static const SmallVector<std::unique_ptr<PlacementPolicy>> registered = [] {
    SmallVector<std::unique_ptr<PlacementPolicy>> policies;
    policies.push_back(std::make_unique<GreedyPlacement>());
    return policies;
  }();
  return registered;
}

//===----------------------------------------------------------------------===//
// The relayout's price
//===----------------------------------------------------------------------===//

struct RelayoutCollective {
  Mask mask;
  // The mesh digit of each digit of `mask`.
  SmallVector<size_t> meshDigits;
  int64_t payloadBytes;
};

// The collective that takes `pair.in` to `pair.out` on `meshExtents`, and the
// per-device bytes of its input tile. A slot is one piece of the data that
// moves: the mesh digit holding it at the input (or the input tile, when none
// does) sends it to the mesh digit holding it at the output (or the output
// tile). `elements` are those of the whole input tensor.
RelayoutCollective relayoutCollective(const ApplicationSlots &slots,
                                      ArrayRef<uint64_t> meshExtents,
                                      const BreakPair &pair,
                                      int64_t elementBytes, int64_t elements) {
  size_t numDigits = meshExtents.size();
  SmallVector<std::optional<size_t>> holderIn(slots.slots.size()),
      holderOut(slots.slots.size());
  int64_t inputHeld = 1;
  for (size_t digit = 0; digit < numDigits; ++digit) {
    if (pair.in[digit]) {
      holderIn[*pair.in[digit]] = digit;
      inputHeld *= meshExtents[digit];
    }
    if (pair.out[digit])
      holderOut[*pair.out[digit]] = digit;
  }

  // A digit that feeds itself, or is replicated at both ends with extent below
  // 3, is left out, as maskFromNormalized leaves it out.
  auto isDropped = [&](size_t digit) {
    if (!pair.in[digit] && !pair.out[digit])
      return meshExtents[digit] < 3;
    return pair.in[digit] && pair.in[digit] == pair.out[digit];
  };
  RelayoutCollective result;
  SmallVector<std::optional<size_t>> maskDigit(numDigits);
  for (size_t digit = 0; digit < numDigits; ++digit) {
    if (isDropped(digit))
      continue;
    maskDigit[digit] = result.mask.digits.size();
    result.meshDigits.push_back(digit);
    result.mask.digits.push_back({meshExtents[digit], {}, {}});
  }
  // A tile atom for each side of a slot that no mesh digit holds.
  std::map<std::pair<bool, unsigned>, size_t> tileOf;
  auto tileRole = [&](bool isInput, unsigned slot, size_t holder) {
    auto [found, fresh] =
        tileOf.try_emplace({isInput, slot}, result.mask.tiles.size());
    if (fresh)
      result.mask.tiles.push_back(
          {isInput, slots.slots[slot].extent,
           MaskRole{RoleKind::Mesh, *maskDigit[holder], 0}, std::nullopt});
    return MaskRole{RoleKind::Tile, found->second, 0};
  };
  for (size_t digit = 0; digit < numDigits; ++digit) {
    if (!maskDigit[digit])
      continue;
    MaskDigit &masked = result.mask.digits[*maskDigit[digit]];
    if (std::optional<unsigned> slot = pair.in[digit]) {
      masked.in = holderOut[*slot] ? MaskRole{RoleKind::Mesh,
                                              *maskDigit[*holderOut[*slot]], 0}
                                   : tileRole(/*isInput=*/false, *slot, digit);
    } else {
      masked.in = MaskRole{RoleKind::Replicate, 0, 0};
    }
    if (std::optional<unsigned> slot = pair.out[digit]) {
      masked.out = holderIn[*slot] ? MaskRole{RoleKind::Mesh,
                                              *maskDigit[*holderIn[*slot]], 0}
                                   : tileRole(/*isInput=*/true, *slot, digit);
    } else {
      masked.out = MaskRole{RoleKind::Replicate, 0, 0};
    }
  }
  int64_t payloadElements = elements / inputHeld;
  result.mask.elementBytes = elementBytes;
  result.mask.divisibility = payloadElements % divisibilityModulus(result.mask);
  result.payloadBytes = payloadElements * elementBytes;
  return result;
}

// The relayout's price at each binding, averaged.
class RelayoutSurrogate {
public:
  RelayoutSurrogate(BottomUpExpander &expander, const SurrogateTarget &target,
                    const ExploreKey &key)
      : expander(expander), target(target), key(key),
        bindings(samples(key, target.axes)) {
    assert(!bindings.empty() && "a key has at least one sample");
  }

  // Infinite when a binding cannot plan the relayout.
  double price(const Application &application, const ApplicationSlots &slots,
               const BreakPair &pair) const {
    // The relayout's own input tensor sets the payload.
    const StepGraph &graph = expander.graph(application.step);
    const StepGraph::Occurrence &occurrence =
        graph.occurrences[pair.relayout];
    int64_t elements = 1;
    for (size_t digit : graph.tensors[occurrence.tensorIndices.front()])
      elements *= graph.digitExtents[digit];
    int64_t elementBytes = elementBytesOf(
        expander.key(occurrence.key).getInputElementTypes().front());
    RelayoutCollective collective = relayoutCollective(
        slots, key.meshExtents, pair, elementBytes, elements);
    if (collective.mask.digits.empty())
      return 0;
    double total = 0;
    for (const MeshBinding &binding : bindings) {
      CostBinding costBinding;
      costBinding.launch = target.params.launchLatency;
      std::map<size_t, size_t> denseAxis;
      for (size_t digit : collective.meshDigits) {
        size_t axis = binding[digit];
        auto [found, fresh] = denseAxis.try_emplace(axis, denseAxis.size());
        if (fresh) {
          costBinding.lambda.push_back(target.params.roundLatency[axis]);
          costBinding.beta.push_back(target.params.bandwidth[axis]);
        }
        costBinding.axisOf.push_back(found->second);
      }
      std::optional<int64_t> price = target.memo.price(
          collective.mask, costBinding, collective.payloadBytes);
      if (!price)
        return INFINITY;
      total += *price;
    }
    return total / bindings.size();
  }

private:
  BottomUpExpander &expander;
  const SurrogateTarget &target;
  const ExploreKey &key;
  SmallVector<MeshBinding> bindings;
};

} // namespace

//===----------------------------------------------------------------------===//
// Slots
//===----------------------------------------------------------------------===//

ApplicationSlots slotsOf(BottomUpExpander &expander,
                         const Application &application) {
  const StepGraph &graph = expander.graph(application.step);
  OperatorAxesAttr roles = expander.key(application.step.key).getRoles();
  ArrayRef<int64_t> axisExtents = roles.getAxisExtents();
  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  KeySides sides = keySidesOf(roles);

  auto classOf = [&](SubDigit subDigit) {
    for (auto [index, cls] : llvm::enumerate(application.classes))
      for (const Run &run : cls.members[subDigit.axis])
        if (llvm::is_contained(run, subDigit))
          return index;
    llvm_unreachable("a sub-digit of an atom is in one of the classes");
  };

  ApplicationSlots result;
  // A slot is a piece of a star: its digit's leader, the piece within the
  // digit and its extent.
  std::map<std::tuple<unsigned, size_t, uint64_t>, size_t> slotOf;
  auto addSide = [&](ArrayRef<size_t> axes, bool isInput) {
    for (size_t axis : axes) {
      SmallVector<SmallVector<SubDigit>> pieces =
          atomSubDigits(graph, axisExtents, axis);
      for (auto [digit, digitPieces] :
           llvm::zip_equal(graph.external[axis], pieces))
        for (auto [piece, subDigit] : llvm::enumerate(digitPieces)) {
          auto [found, fresh] = slotOf.try_emplace(
              {stars.findLeader(digit), piece, subDigit.extent},
              result.slots.size());
          if (fresh)
            result.slots.push_back({subDigit.extent, std::nullopt, std::nullopt,
                                    classOf(subDigit)});
          Slot &slot = result.slots[found->second];
          std::optional<SubDigit> &member = isInput ? slot.input : slot.output;
          assert(!member && "a star piece has one digit per side");
          member = subDigit;
        }
    }
  };
  addSide(sides.inputs, /*isInput=*/true);
  addSide(sides.outputs, /*isInput=*/false);
  return result;
}

//===----------------------------------------------------------------------===//
// Break sites
//===----------------------------------------------------------------------===//

unsigned BreakSite::toBreak(size_t meshDigit,
                            std::optional<unsigned> slot) const {
  std::optional<size_t> row = table.noneInput();
  if (key.in[meshDigit])
    row = indexIn(table.inputs, *key.in[meshDigit]);
  std::optional<size_t> column = table.noneOutput();
  if (slot && slots.slots[*slot].output)
    column = indexIn(table.outputs, *slots.slots[*slot].output);
  if (!row || !column)
    return kImpossible;
  return table.at(*row, *column);
}

unsigned BreakSite::fromBreak(size_t meshDigit,
                              std::optional<unsigned> slot) const {
  std::optional<size_t> row = table.noneInput();
  if (slot && slots.slots[*slot].input)
    row = indexIn(table.inputs, *slots.slots[*slot].input);
  std::optional<size_t> column = table.noneOutput();
  if (key.out[meshDigit])
    column = indexIn(table.outputs, *key.out[meshDigit]);
  if (!row || !column)
    return kImpossible;
  return table.at(*row, *column);
}

std::optional<unsigned> excessOf(const BreakSite &site, const SlotLayout &out) {
  unsigned total = 0;
  for (size_t digit = 0; digit < out.size(); ++digit)
    total = addEvents(total, addEvents(site.toBreak(digit, out[digit]),
                                       site.fromBreak(digit, out[digit])));
  if (total == kImpossible)
    return std::nullopt;
  return total;
}

namespace {

// The input and output-end layouts of `key`'s mesh digits over `slots`, as
// BreakSite describes them. Nullopt when the key's input holds a sub-digit
// that the application has no slot for: the application cannot hold it.
std::optional<std::pair<SlotLayout, SlotLayout>>
endSlotsOf(const ExploreKey &key, const Application &application,
           const ApplicationSlots &slots, unsigned relayout) {
  auto find = [&](std::optional<SubDigit> subDigit,
                  bool isInput) -> std::optional<unsigned> {
    for (auto [index, slot] : llvm::enumerate(slots.slots))
      if ((isInput ? slot.input : slot.output) == subDigit)
        return index;
    return std::nullopt;
  };
  SlotLayout input(key.numMeshDigits()), outputEnd(key.numMeshDigits());
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
    if (key.in[digit]) {
      std::optional<unsigned> slot = find(key.in[digit], true);
      if (!slot)
        return std::nullopt;
      if (classIsOnRelayout(application, slots.slots[*slot].classIndex,
                            relayout))
        input[digit] = slot;
    }
    if (key.out[digit]) {
      std::optional<unsigned> slot = find(key.out[digit], false);
      if (slot &&
          classIsOnRelayout(application, slots.slots[*slot].classIndex,
                            relayout))
        outputEnd[digit] = slot;
    }
  }
  return std::make_pair(std::move(input), std::move(outputEnd));
}

const Application &applicationOf(ArrayRef<Application> applications,
                                 StepRef step) {
  return *llvm::find_if(applications, [&](const Application &application) {
    return application.step.index == step.index;
  });
}

} // namespace

const MaskProposal *lookupMaskProposal(StringRef name) {
  for (const auto &policy : maskProposals())
    if (policy->name() == name)
      return policy.get();
  return nullptr;
}

SmallVector<StringRef> maskProposalNames() {
  return llvm::map_to_vector(maskProposals(),
                             [](const auto &policy) { return policy->name(); });
}

const PlacementPolicy *lookupPlacementPolicy(StringRef name) {
  for (const auto &policy : placementPolicies())
    if (policy->name() == name)
      return policy.get();
  return nullptr;
}

SmallVector<StringRef> placementPolicyNames() {
  return llvm::map_to_vector(placementPolicies(),
                             [](const auto &policy) { return policy->name(); });
}

Proposals proposeBreaks(DerivationCache::Access &derivation,
                        MLIRContext *context, const ExploreKey &key,
                        const ProposalOptions &options, const Pricer &pricer,
                        const SurrogateTarget &target) {
  assert(options.frontierPolicy && options.masks && options.placement &&
         "the options name their policies");
  BottomUpExpander &expander = derivation.expander;
  StructureCache &structures = getStructureCache(context);
  ChargeCache &charges = getChargeCache(context);
  const Table &table = structures.table(derivation, key.key);
  const ChargeFrontier &frontier =
      charges.frontier(derivation, key.key, options.depth,
                       *options.frontierPolicy, options.frontierSize, pricer);

  // The charge frontiers name only sub-digits of the key's table, so a held
  // sub-digit they do not name is left out of the ordering.
  SmallVector<SubDigit> heldInputs, heldOutputs;
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
    if (key.in[digit] && llvm::is_contained(frontier.inputs, *key.in[digit]))
      heldInputs.push_back(*key.in[digit]);
    if (key.out[digit] && llvm::is_contained(frontier.outputs, *key.out[digit]))
      heldOutputs.push_back(*key.out[digit]);
  }

  Proposals result;
  result.applications = charges.orderApplications(
      derivation, key.key, options.depth, *options.frontierPolicy,
      options.frontierSize, pricer, heldInputs, heldOutputs, options.movePrice);

  SmallVector<Application> applications = allApplications(expander, key.key);
  for (const auto &expanded :
       ArrayRef(result.applications).take_front(options.applications)) {
    StepRef step = expanded.first;
    const Application &application = applicationOf(applications, step);
    const ApplicationSlots &slots =
        result.slots.try_emplace(step.index, slotsOf(expander, application))
            .first->second;
    for (unsigned relayout : application.breaks) {
      auto ends = endSlotsOf(key, application, slots, relayout);
      if (!ends)
        continue;
      BreakSite site{key,
                     table,
                     application,
                     slots,
                     relayout,
                     std::move(ends->first),
                     std::move(ends->second)};
      for (const SlotMask &mask : options.masks->propose(site)) {
        SlotLayout out = options.placement->place(site, mask);
        std::optional<unsigned> excess = excessOf(site, out);
        if (!excess)
          continue;
        bool known = llvm::any_of(result.pool, [&](const Candidate &other) {
          return other.step.index == step.index &&
                 other.breakPair.relayout == relayout &&
                 other.breakPair.out == out;
        });
        if (!known)
          result.pool.push_back(
              {step, BreakPair{relayout, site.input, std::move(out)}, *excess});
      }
    }
  }
  if (result.pool.empty())
    return result;

  result.minimumExcess =
      llvm::min_element(result.pool, [](const Candidate &lhs,
                                        const Candidate &rhs) {
        return lhs.excess < rhs.excess;
      })->excess;

  RelayoutSurrogate surrogate(expander, target, key);
  for (const Candidate &candidate : result.pool) {
    if (candidate.excess != *result.minimumExcess)
      continue;
    StepRef step = candidate.step;
    const Application &application = applicationOf(applications, step);
    result.survivors.push_back(
        {candidate, surrogate.price(application, result.slots.at(step.index),
                                    candidate.breakPair)});
  }
  llvm::stable_sort(result.survivors, [](const auto &lhs, const auto &rhs) {
    return lhs.surrogate < rhs.surrogate;
  });
  llvm::append_range(result.chosen,
                     ArrayRef(result.survivors).take_front(options.layouts));
  return result;
}

} // namespace mlir::enzyme::distributed
