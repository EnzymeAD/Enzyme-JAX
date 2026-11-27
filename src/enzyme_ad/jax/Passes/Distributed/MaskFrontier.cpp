#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <chrono>

#define DEBUG_TYPE "mask-frontier"

namespace mlir::enzyme::distributed::lns {

namespace {

std::string formatHeld(std::optional<Position> position) {
  return position ? std::to_string(*position) : "-";
}

} // namespace

// A solve breaks ties by mask digit index: Pool::ranked keeps the first
// cheapest placement, the alphabet is sorted, and the DP keeps the lower
// layout. On the view those ties break over slots, alike on every unit of the
// key, so a frontier doesn't depend on which unit solved it. Materializing a
// layout pairs each mask digit with its mesh digit, not its index, so a plan
// materialized on the view is its fromCanonicalSlots materialized on the
// unit.
FlatPlanUnit onCanonicalSlots(const FlatPlanUnit &unit,
                              const FrontierKey &key) {
  FlatPlanUnit view = unit;
  for (auto [slot, digit] : llvm::enumerate(key.slotOf)) {
    view.maskDigits[slot] = unit.maskDigits[digit];
    view.lin[slot] = unit.lin[digit];
    view.lout[slot] = unit.lout[digit];
  }
  return view;
}

namespace {

// `links`, the asking unit's, moved onto the solving unit's axes: the solving
// unit's axis for anonymous axis i gets the bandwidth and round latency of the
// asking unit's axis for i (`askingAxes`, its key's axisOf). The launch
// latency is `links`'; axes outside the key have extent 1 and keep the median
// setting.
MeshCostParams movedLinks(const MaskFrontier &frontier,
                          ArrayRef<size_t> askingAxes,
                          const MeshCostParams &links) {
  MeshCostParams moved = frontier.settings.front();
  moved.launchLatency = links.launchLatency;
  for (auto [solvingAxis, askingAxis] :
       llvm::zip_equal(frontier.key.axisOf, askingAxes)) {
    moved.bandwidth[solvingAxis] = links.bandwidth[askingAxis];
    moved.roundLatency[solvingAxis] = links.roundLatency[askingAxis];
  }
  return moved;
}

// Per run of `plan`, a solution over `tables`, its dft and twiddles as the
// tables priced them.
SmallVector<double> tableRunKernels(const PathTables &tables,
                                    const FlatPlanUnit &unit,
                                    const FlatPlan &plan) {
  SmallVector<double> runKernels;
  Point from(unit.numPositions.size(), 0);
  for (const FlatPlan::Run &run : plan.runs) {
    const Point *fromPoint = llvm::find(tables.points, from);
    const Point *toPoint = llvm::find(tables.points, run.end);
    const LatticeMove *move =
        llvm::find_if(tables.moves, [&](const LatticeMove &candidate) {
          return candidate.from == size_t(fromPoint - tables.points.begin()) &&
                 candidate.to == size_t(toPoint - tables.points.begin());
        });
    const Layout *layout = llvm::find(tables.alphabet, run.layout);
    assert(move != tables.moves.end() && layout != tables.alphabet.end() &&
           "a solved plan's runs are moves at layouts of its tables");
    runKernels.push_back(tables.runs[move - tables.moves.begin()]
                                    [layout - tables.alphabet.begin()]);
    from = run.end;
  }
  return runKernels;
}

} // namespace

FrontierKey frontierKeyOf(const FlatPlanUnit &unit, size_t cap,
                          ArrayRef<PhysicalCommAxisType> physicalAxes) {
  // Per physical axis of extent 2 or more, in physical order: its line and
  // its mask digits, major-first.
  struct AxisPart {
    size_t axis;
    int64_t extent = 1;
    std::string digits;
    SmallVector<size_t> maskDigits;
  };
  SmallVector<AxisPart> parts;
  const TensorAssignment &input = unit.contract.inputs.front();
  // A term mesh's digits cover each physical axis whole, in axis order and
  // major-first within an axis.
  for (auto [meshDigit, digit] : llvm::enumerate(unit.contract.mesh.digits)) {
    if (digit.extent < 2)
      continue;
    if (parts.empty() || parts.back().axis != digit.axis)
      parts.push_back({digit.axis});
    AxisPart &part = parts.back();
    part.extent *= digit.extent;
    part.digits += " [" + std::to_string(digit.extent) + " stride " +
                   std::to_string(digit.stride);
    const size_t *mask = llvm::find(unit.maskDigits, meshDigit);
    if (mask != unit.maskDigits.end()) {
      size_t index = mask - unit.maskDigits.begin();
      part.maskDigits.push_back(index);
      part.digits += " mask in " + formatHeld(unit.lin[index]) + " out " +
                     formatHeld(unit.lout[index]) + "]";
      continue;
    }
    // getFlatPlanUnit leaves out of the mask, among digits of extent 2 or
    // more, exactly those holding a batch digit, the same on both ends.
    std::optional<DigitPlace> place = input.layout[meshDigit];
    assert(place && "a mesh digit outside the mask holds a batch digit");
    part.digits += " batch " + std::to_string(place->dimension) + "." +
                   std::to_string(place->digit) + "]";
  }
  // On a mesh that doesn't number its devices densely, two axes with equal
  // lines can still price apart: term prices there depend on which mesh
  // digits share a device stride (termKeysApply). Each line then also names
  // its axis's id stride, so only axes of one type stay interchangeable.
  bool namesIdStrides = !termKeysApply(physicalAxes);
  SmallVector<std::string> lines;
  for (const AxisPart &part : parts) {
    std::string idStride =
        namesIdStrides
            ? " id stride " +
                  std::to_string(physicalAxes[part.axis].getIdStride())
            : "";
    lines.push_back("axis " + std::to_string(part.extent) + idStride + ":" +
                    part.digits);
  }
  SmallVector<size_t> order =
      llvm::to_vector(llvm::seq<size_t>(0, parts.size()));
  llvm::stable_sort(order, [&](size_t first, size_t second) {
    return lines[first] < lines[second];
  });

  FrontierKey key;
  key.cap = cap;
  llvm::raw_string_ostream os(key.text);
  os << shapeKeyOf(unit).text;
  for (size_t index : order) {
    os << "\n" << lines[index];
    key.axisOf.push_back(parts[index].axis);
    llvm::append_range(key.slotOf, parts[index].maskDigits);
  }
  os << "\ncap " << cap;
  assert(key.slotOf.size() == unit.maskDigits.size() &&
         "every mask digit is on an axis of extent 2 or more");
  return key;
}

MaskKey linkFreeMaskKey(const FlatPlanUnit &unit) {
  const TermMesh &mesh = unit.contract.mesh;
  const TensorAssignment &input = unit.contract.inputs.front();
  SmallVector<MaskDigitCell> cells;
  for (auto [index, meshDigit] : llvm::enumerate(unit.maskDigits)) {
    auto position = [](std::optional<Position> held) -> std::optional<int64_t> {
      if (!held)
        return std::nullopt;
      return static_cast<int64_t>(*held);
    };
    cells.push_back(
        {meshDigit, position(unit.lin[index]), position(unit.lout[index])});
  }
  // Every mesh digit of extent 2 or more outside the mask holds a batch
  // digit, the same on both ends, as frontierKeyOf assumes.
  SmallVector<FrozenBatchDigit> batch;
  for (auto [meshDigit, place] : llvm::enumerate(input.layout))
    if (mesh.digits[meshDigit].extent >= 2 &&
        !llvm::is_contained(unit.maskDigits, meshDigit)) {
      assert(place && "a mesh digit outside the mask holds a batch digit");
      batch.push_back({meshDigit, *place});
    }
  std::vector<uint64_t> axisExtents(
      mesh.digits.empty() ? 0 : mesh.digits.back().axis + 1, 1);
  for (const distributed::MeshDigit &digit : mesh.digits)
    axisExtents[digit.axis] *= digit.extent;
  return maskKey(shapeKeyOf(unit).text, mesh, cells, batch,
                 linkClassesOf(MeshCostParams(axisExtents), mesh));
}

FlatPlan toCanonicalSlots(const FlatPlan &plan, const FrontierKey &key) {
  SmallVector<size_t> slotOfDigit(key.slotOf.size());
  for (auto [slot, digit] : llvm::enumerate(key.slotOf))
    slotOfDigit[digit] = slot;
  return placedOn(plan, slotOfDigit, key.slotOf.size());
}

FlatPlan fromCanonicalSlots(const FlatPlan &plan, const FrontierKey &key) {
  return placedOn(plan, key.slotOf, key.slotOf.size());
}

FailureOr<double> priceMember(const FrontierMember &member,
                              const MeshCostParams &params, Operation *op) {
  double price = member.kernels;
  for (const NormalizedCollective &form : member.relayouts) {
    FailureOr<double> relayout = priceForm(form, params, op);
    if (failed(relayout))
      return failure();
    price += *relayout;
  }
  return price;
}

FailureOr<const MaskFrontier *> MaskFrontiers::get(const FlatPlanUnit &unit,
                                                   const PathBudget &budget) {
  const UnitKey *unitKey = nullptr;
  return find(unit, budget, unitKey);
}

FailureOr<const MaskFrontier *> MaskFrontiers::find(const FlatPlanUnit &unit,
                                                    const PathBudget &budget,
                                                    const UnitKey *&unitKey) {
  // replicationCap sizes a layout per replication count. With keepUnitKeys
  // the cap is kept per (op, byte budget), as the key is per (op, cap);
  // otherwise both are derived on every call.
  std::optional<size_t> cap = unit.maskDigits.size();
  if (budget.maxBytes && options.keepUnitKeys) {
    auto [capIndex, capDerived] =
        replicationCaps.try_emplace({unit.op, *budget.maxBytes});
    if (capDerived)
      capIndex->second = replicationCap(unit, budget.maxBytes);
    cap = capIndex->second;
  } else if (budget.maxBytes) {
    cap = replicationCap(unit, budget.maxBytes);
  }
  if (!cap)
    return static_cast<const MaskFrontier *>(nullptr);
  if (budget.maxReplicated)
    cap = std::min(*cap, *budget.maxReplicated);
  UnitKey *keyOfUnit = &derivedKey;
  if (options.keepUnitKeys) {
    auto [index, derived] =
        unitKeyIndices.try_emplace({unit.op, *cap}, unitKeys.size());
    if (derived)
      unitKeys.push_back(
          {frontierKeyOf(unit, *cap, physicalAxes), std::nullopt});
    keyOfUnit = &unitKeys[index->second];
  } else {
    derivedKey = {frontierKeyOf(unit, *cap, physicalAxes), std::nullopt};
  }
  UnitKey &kept = *keyOfUnit;
  unitKey = &kept;
  if (!kept.frontier) {
    auto [frontierIndex, inserted] =
        frontierIndices.try_emplace(kept.key.text, frontierList.size());
    if (inserted) {
      FailureOr<std::unique_ptr<MaskFrontier>> built = build(unit, kept.key);
      if (failed(built)) {
        frontierIndices.erase(frontierIndex);
        return failure();
      }
      frontierList.push_back(std::move(*built));
    }
    kept.frontier = frontierIndex->second;
  }
  const MaskFrontier &frontier = *frontierList[*kept.frontier];
  assert((!budget.maxBytes || llvm::all_of(frontier.members,
                                           [&](const FrontierMember &member) {
                                             return member.peak.bytes <=
                                                    *budget.maxBytes;
                                           })) &&
         "a frontier's members fit every budget of its cap");
  return &frontier;
}

FrontierStats MaskFrontiers::stats() const {
  FrontierStats stats = statistics;
  stats.runColumns = runColumnCounts(setup, storeOptions.termKey);
  if (!options.keyCounters)
    return stats;
  DenseKeyCounters &counters =
      getTermPricer(setup, /*dumpKernelModulesTo=*/"")->getKeyCounters();
  stats.keys = {counters.terms,
                counters.termSignatures.size(),
                counters.kernelTexts.size(),
                counters.termLatencies.size(),
                counters.relayoutPatterns,
                counters.relayoutForms.size(),
                counters.relayoutAtoms.size(),
                counters.relayoutSameAxisPatterns.size(),
                counters.termConflicts,
                counters.relayoutConflicts,
                statistics.frontiers,
                maskKeys.size()};
  return stats;
}

FailureOr<std::unique_ptr<MaskFrontier>>
MaskFrontiers::build(const FlatPlanUnit &unit, FrontierKey key) {
  double storeStart = processSeconds();
  FailureOr<GuideStore *> store = GuideStore::get(unit, setup, storeOptions);
  statistics.storeSeconds += processSeconds() - storeStart;
  if (failed(store))
    return failure();
  double start = processSeconds();
  auto frontier = std::make_unique<MaskFrontier>();
  frontier->key = std::move(key);
  const FrontierKey &frontierKey = frontier->key;
  FlatPlanUnit solving = onCanonicalSlots(unit, frontierKey);

  // The settings on the key's anonymous axes, placed on the unit's.
  MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
  MeshCostParams median = atMedianLink(machine);
  SmallVector<std::string> settingKeys;
  auto addSetting = [&](MeshCostParams params) {
    std::string settingKey = meshParamsKey(params);
    if (llvm::is_contained(settingKeys, settingKey))
      return;
    settingKeys.push_back(std::move(settingKey));
    frontier->settings.push_back(std::move(params));
  };
  addSetting(median);
  for (size_t sample = 0; sample < options.samples; ++sample)
    addSetting(drawLinks(
        machine, frontierKey.text + "\nsample " + std::to_string(sample),
        frontierKey.axisOf, median));

  auto alphabetStart = std::chrono::steady_clock::now();
  PathPricing &medianPricing =
      pricingAt(setup, median, storeOptions.relayoutKey, storeOptions.termKey);
  FailureOr<GuideAlphabet> alphabet =
      (*store)->alphabet(solving, medianPricing, frontierKey.cap);
  if (failed(alphabet))
    return failure();
  [[maybe_unused]] double alphabetSeconds = secondsSince(alphabetStart);
  [[maybe_unused]] auto tablesStart = std::chrono::steady_clock::now();
  FailureOr<PathTables> tables = PathTables::build(
      solving, alphabet->layouts, PathBudget{std::nullopt, frontierKey.cap},
      medianPricing, storeOptions.tables);
  if (failed(tables))
    return failure();
  frontier->alphabet = tables->alphabet;
  LLVM_DEBUG(
      llvm::dbgs() << "mask frontier: alphabet of " << alphabet->layouts.size()
                   << " layouts (" << tables->alphabet.size() << " within cap "
                   << frontierKey.cap << ") in " << alphabetSeconds
                   << " s, tables in " << secondsSince(tablesStart) << " s\n");

  for (auto [index, params] : llvm::enumerate(frontier->settings)) {
    [[maybe_unused]] auto solveStart = std::chrono::steady_clock::now();
    PathPricing &pricing = pricingAt(setup, params, storeOptions.relayoutKey,
                                     storeOptions.termKey);
    FailureOr<Solution> solution =
        solvePath(solving, *tables, pricing, storeOptions.prune);
    if (failed(solution))
      return failure();
    ++statistics.solves;
    statistics.statesSolved += solution->states;
    LLVM_DEBUG(llvm::dbgs()
               << "mask frontier: setting " << index << " solved in "
               << secondsSince(solveStart) << " s\n");
    if (!solution->placed)
      continue;
    const FlatPlan &plan = solution->plan;
    if (llvm::any_of(frontier->members, [&](const FrontierMember &member) {
          return samePlan(member.plan, plan);
        }))
      continue;

    FailureOr<PlanSummary> summary = planSummary(
        solving, plan, tableRunKernels(*tables, solving, plan), pricing);
    if (failed(summary))
      return failure();
    FrontierMember member{std::move(*summary)};
    member.plan = plan;
    member.setting = index;
    member.peak = planPeak(solving, plan);
    member.states = solution->states;

    FailureOr<double> summaryPrice = priceMember(member, params, unit.op);
    if (failed(summaryPrice))
      return failure();
    // The summary prices the member as its solve did, so a difference is a
    // fault of the pricing.
    if (!pricesAgree(*summaryPrice, solution->cost) ||
        pricing.termPricer->forcesFault(PricingCheck::FrontierSummary)) {
      std::string message;
      llvm::raw_string_ostream(message)
          << "the frontier member " << formatPlan(plan) << " costs "
          << llvm::formatv("{0:f6}", solution->cost) << " solved but "
          << llvm::formatv("{0:f6}", *summaryPrice) << " from its summary";
      return pricing.termPricer->emitPricingFault(unit.op->getLoc(),
                                                  std::move(message));
    }
    frontier->members.push_back(std::move(member));
  }
  ++statistics.frontiers;
  if (options.keyCounters)
    maskKeys.insert(linkFreeMaskKey(unit));
  double seconds = processSeconds() - start;
  statistics.buildSeconds += seconds;
  LLVM_DEBUG(llvm::dbgs() << "mask frontier: built with "
                          << frontier->settings.size() << " settings and "
                          << frontier->members.size() << " members in "
                          << seconds << " s\n");
  return frontier;
}

FailureOr<FrontierPrice> MaskFrontiers::price(const FlatPlanUnit &unit,
                                              const PathBudget &budget) {
  return price(unit, budget, meshCostParamsFromPhysicalMesh(setup.mesh));
}

FailureOr<FrontierPrice> MaskFrontiers::price(const FlatPlanUnit &unit,
                                              const PathBudget &budget,
                                              const MeshCostParams &links) {
  // The timing covers finding the unit's key, which a memo hit pays too.
  [[maybe_unused]] auto start = std::chrono::steady_clock::now();
  [[maybe_unused]] size_t built = statistics.frontiers;
  const UnitKey *unitKey = nullptr;
  FailureOr<const MaskFrontier *> found = find(unit, budget, unitKey);
  if (failed(found))
    return failure();
  ++statistics.prices;
  FrontierPrice answer;
  // With `check`, the cap and key `find` kept for the unit's op are derived
  // again, outside the timing.
  auto freshKey = [&]() -> std::optional<std::string> {
    std::optional<size_t> cap = replicationCap(unit, budget.maxBytes);
    if (!cap)
      return std::nullopt;
    if (budget.maxReplicated)
      cap = std::min(*cap, *budget.maxReplicated);
    return frontierKeyOf(unit, *cap, physicalAxes).text;
  };
  // A failed check is kept as well as emitted.
  auto failCheck = [&](std::string message) {
    if (!firstCheckFailure)
      firstCheckFailure = message;
    return unit.op->emitError() << message;
  };
  auto staleKey = [&] {
    return failCheck(
        "the unit's frontier key differs from the one kept for its op");
  };
  // Without keepUnitKeys the key was just derived, so there is nothing to
  // compare.
  bool checkKey = options.check && options.keepUnitKeys;
  if (!*found) {
    if (checkKey && freshKey())
      return staleKey();
    return answer;
  }
  const MaskFrontier &frontier = **found;
  const FrontierKey &key = unitKey->key;

  // The frontier's key holds its cap, and every member fits every budget of
  // that cap (`find` asserts it), so the budget needn't be part of the
  // binding.
  Binding binding{*unitKey->frontier, links.launchLatency, {}};
  for (size_t axis : key.axisOf)
    binding.axes.push_back({links.bandwidth[axis], links.roundLatency[axis]});
  auto [kept, inserted] = priceMemo.try_emplace(std::move(binding));
  if (inserted) {
    MeshCostParams moved = movedLinks(frontier, key.axisOf, links);
    for (auto [index, member] : llvm::enumerate(frontier.members)) {
      assert((!budget.maxBytes || member.peak.bytes <= *budget.maxBytes) &&
             (!budget.maxReplicated ||
              member.peak.replication <= *budget.maxReplicated) &&
             "a frontier's members fit every budget of its cap");
      FailureOr<double> cost = priceMember(member, moved, unit.op);
      if (failed(cost)) {
        priceMemo.erase(kept);
        return failure();
      }
      if (*cost < kept->second.cost)
        kept->second = {index, *cost};
    }
  } else {
    ++statistics.memoHits;
  }
  LLVM_DEBUG(
      llvm::dbgs() << "mask frontier: price "
                   << (inserted ? "cold" : "memoized")
                   << (statistics.frontiers != built ? " with its build" : "")
                   << " in " << secondsSince(start) * 1e3 << " ms\n");
  if (checkKey && freshKey() != key.text)
    return staleKey();
  if (!kept->second.member)
    return answer;
  const FrontierMember &member = frontier.members[*kept->second.member];
  answer.plan = fromCanonicalSlots(member.plan, key);
  answer.cost = kept->second.cost;
  answer.frontier = unitKey->frontier;
  answer.member = kept->second.member;
  answer.axisOf = key.axisOf;
  answer.peak = member.peak;
  if (!options.check)
    return answer;

  ++statistics.checks;
  FailureOr<PlacedFlatPlan> materialized =
      materializeFlatPlan(unit, *answer.plan);
  if (failed(materialized))
    return failure();
  FailureOr<FlatPlanPrice> reprice = priceFlatPlan(
      pricingAt(setup, links, storeOptions.relayoutKey, storeOptions.termKey)
          .query,
      *materialized);
  if (failed(reprice))
    return failure();
  if (!pricesAgree(answer.cost, reprice->total)) {
    std::string keyText = key.text;
    std::replace(keyText.begin(), keyText.end(), '\n', ';');
    return failCheck(llvm::formatv("the frontier of key '{0}' prices member "
                                   "{1} {2} at {3:f6} but its plan costs "
                                   "{4:f6} term by term on this unit",
                                   keyText, *answer.member,
                                   formatPlan(member.plan), answer.cost,
                                   reprice->total)
                         .str());
  }
  answer.reprice = reprice->total;
  return answer;
}

FailureOr<FrontierPrice>
MaskFrontiers::priceWidened(const FlatPlanUnit &unit, PathBudget budget,
                            const MeshCostParams &links) {
  FrontierPrice answer;
  FailureOr<size_t> widenings =
      widenUntilPlanned(unit, budget, [&](const PathBudget &within) {
        FailureOr<FrontierPrice> priced = price(unit, within, links);
        if (failed(priced))
          return FailureOr<bool>(failure());
        answer = std::move(*priced);
        return FailureOr<bool>(answer.plan.has_value());
      });
  if (failed(widenings))
    return failure();
  answer.widenings = *widenings;
  statistics.widened += *widenings;
  return answer;
}

FailureOr<std::vector<CostCache::UnitEntry::Term>>
MaskFrontiers::terms(const FlatPlanUnit &asking, const FrontierPrice &price,
                     const MeshCostParams &links) {
  assert(price.plan && price.frontier && price.member &&
         "only a price with a plan has terms");
  const MaskFrontier &frontier = *frontierList[*price.frontier];
  const FrontierMember &member = frontier.members[*price.member];
  MeshCostParams moved = movedLinks(frontier, price.axisOf, links);

  // A step on the solving unit's axes moved onto the asking unit's. Axes
  // outside the key have extent 1, so no step touches them.
  DenseMap<size_t, size_t> askingAxisOf;
  for (auto [solvingAxis, askingAxis] :
       llvm::zip_equal(frontier.key.axisOf, price.axisOf))
    askingAxisOf[solvingAxis] = askingAxis;
  auto moveBack = [&](const PrimitiveStep &step) {
    PrimitiveStep onAsking = step;
    for (StepAtom &atom : onAsking.atoms) {
      assert(askingAxisOf.contains(atom.axis) &&
             "a relayout's atoms lie on the key's axes");
      atom.axis = askingAxisOf.at(atom.axis);
    }
    // Per physical axis, as `volume` and `rho` are indexed.
    auto moveEntries = [&](const std::vector<double> &entries,
                           std::vector<double> &into) {
      std::fill(into.begin(), into.end(), 0.0);
      for (auto [axis, entry] : llvm::enumerate(entries)) {
        if (entry == 0)
          continue;
        assert(askingAxisOf.contains(axis) &&
               "a relayout moves data only on the key's axes");
        into[askingAxisOf.at(axis)] = entry;
      }
    };
    moveEntries(step.volume, onAsking.volume);
    moveEntries(step.rho, onAsking.rho);
    return onAsking;
  };

  [[maybe_unused]] auto onAskingMesh = [&](const StepAtom &atom) {
    return llvm::any_of(asking.contract.mesh.digits,
                        [&](const distributed::MeshDigit &digit) {
                          return digit.axis == atom.axis &&
                                 uint64_t(digit.stride) == atom.stride;
                        });
  };
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms = summaryTerms(
      asking, *price.plan, member, moved, [&](const PrimitiveStep &step) {
        PrimitiveStep onAsking = moveBack(step);
        assert(llvm::all_of(onAsking.atoms, onAskingMesh) &&
               "a moved step's atoms are mesh digits of the asking unit");
        return onAsking;
      });
  if (failed(terms))
    return failure();
#ifndef NDEBUG
  double total = 0;
  for (const CostCache::UnitEntry::Term &term : *terms)
    total += term.latency;
  assert(pricesAgree(total, price.cost) && "a price's terms sum to it");
#endif
  return terms;
}

} // namespace mlir::enzyme::distributed::lns
