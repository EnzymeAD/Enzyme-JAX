#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"

#include "llvm/Support/FormatVariadic.h"

#include <cmath>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTSPARSEDERIVATIONPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// An operator the pass derives, and its contract as read.
struct PrintedUnit {
  Operation *op;
  TermAssignment contract;
};

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

std::string formatPrice(std::optional<double> price) {
  return price ? formatLatency(*price) : std::string("none");
}

struct PrintSparseDerivationPass
    : public impl::PrintSparseDerivationPassBase<PrintSparseDerivationPass> {
  using PrintSparseDerivationPassBase::PrintSparseDerivationPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(checkOptions(module)))
      return signalPassFailure();
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure();
    FailureOr<SmallVector<PrintedUnit, 0>> printed =
        findUnits(module, setup->mesh);
    if (failed(printed))
      return signalPassFailure();

    lns::DeriverOptions options;
    options.keys = keyOptions();
    options.maxTable = maxTable;
    options.checkMinSum = check;
    KernelCostQuery query(*setup);
    lns::SparseDeriver deriver(query, options);
    if (stage != "first") {
      if (failed(printArchive(module, *printed, *setup, deriver)))
        return signalPassFailure();
      return;
    }
    for (auto [index, unit] : llvm::enumerate(*printed))
      if (failed(printUnit(index, unit, *setup, deriver)))
        return signalPassFailure();
  }

  // Every reduction of the ledger's keys as `atom-key` sets it.
  lns::AtomKeyOptions keyOptions() {
    lns::KeyReduction reduction = atomKey == "off" ? lns::KeyReduction::Off
                                  : atomKey == "check"
                                      ? lns::KeyReduction::Check
                                      : lns::KeyReduction::On;
    return {reduction, reduction, reduction, reduction};
  }

  LogicalResult checkOptions(ModuleOp module) {
    if (stage != "first" && stage != "epoch" && stage != "heavy")
      return module.emitError() << "unknown `stage` '" << stage
                                << "': expected `first`, `epoch` or `heavy`";
    if (traceReads && stage == "first")
      return module.emitError()
             << "`trace` needs `stage=epoch` or `stage=heavy`";
    if (reference != "none" && stage != "first")
      return module.emitError() << "`reference` needs `stage=first`";
    if (reference != "none" && reference != "solve")
      return module.emitError() << "unknown `reference` '" << reference
                                << "': expected `none` or `solve`";
    if (atomKey != "on" && atomKey != "off" && atomKey != "check")
      return module.emitError() << "unknown `atom-key` '" << atomKey
                                << "': expected `on`, `off` or `check`";
    if (maxBytes.hasValue() && maxBytes.getValue() <= 0)
      return module.emitError() << "`max-bytes` is " << maxBytes.getValue()
                                << ": give a byte count of at least 1";
    if (maxBytes.hasValue() && tileDoublings.hasValue())
      return module.emitError() << "`max-bytes` and `tile-doublings` each set "
                                   "the byte budget: give at most one";
    if (tileDoublings.hasValue() &&
        (tileDoublings.getValue() < -62 || tileDoublings.getValue() > 62))
      return module.emitError()
             << "`tile-doublings` is " << tileDoublings.getValue()
             << ": give at most 62 doublings either way";
    if (maxTable == 0)
      return module.emitError()
             << "`max-table` is 0: give a table size of at least 1";
    return success();
  }

  // The body ops of the module's derivation units at their contracts, in
  // module order, or without units its one operator of a registered kind at
  // a contract that holds nothing.
  FailureOr<SmallVector<PrintedUnit, 0>> findUnits(ModuleOp module,
                                                   PhysicalMeshOp mesh) {
    SmallVector<PrintedUnit, 0> units;
    WalkResult walked = module.walk([&](DistributedKernelOp kernel) {
      if (!kernel->hasAttr(kDerivationUnitAttrName))
        return WalkResult::advance();
      FailureOr<KernelReading> reading = meshFromKernel(kernel);
      if (failed(reading))
        return WalkResult::interrupt();
      Operation *op = &kernel.getBody().front().front();
      FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
      if (failed(contract))
        return WalkResult::interrupt();
      units.push_back({op, std::move(*contract)});
      return WalkResult::advance();
    });
    if (walked.wasInterrupted())
      return failure();
    if (!units.empty())
      return units;
    SmallVector<Operation *> operators;
    module.walk([&](Operation *op) {
      if (recognizeRegistered(op))
        operators.push_back(op);
    });
    if (operators.size() != 1)
      return module.emitError()
             << "expected derivation units or exactly one operator of a "
                "registered grammar kind, found "
             << operators.size() << " operators";
    units.push_back(
        {operators.front(), getReplicatedContract(operators.front(), mesh)});
    return units;
  }

  lns::PathBudget budgetOf(const DerivationUnit &unit) {
    lns::PathBudget budget;
    if (maxBytes.hasValue())
      budget.maxBytes = maxBytes.getValue();
    if (tileDoublings.hasValue())
      budget = lns::tileBudget(unit, tileDoublings.getValue());
    if (maxReplicated.hasValue())
      budget.maxReplicated = maxReplicated.getValue();
    return budget;
  }

  LogicalResult printUnit(size_t index, const PrintedUnit &printed,
                          const CostSetup &setup, lns::SparseDeriver &deriver) {
    FailureOr<DerivationUnit> unit =
        getDerivationUnit(printed.op, printed.contract);
    if (failed(unit))
      return failure();
    lns::PathBudget budget = budgetOf(*unit);
    std::string text;
    llvm::raw_string_ostream remark(text);
    remark << "sparse derivation: unit " << index << " mask key [";
    llvm::interleave(deriver.maskKeyOf(*unit).cells, remark, " ");
    remark << "]";
    if (tileDoublings.hasValue())
      remark << "\n  budget: max bytes " << *budget.maxBytes;

    lns::DeriverWork before = deriver.work();
    lns::FirstAnswerTrace trace;
    FailureOr<std::optional<lns::Answer>> answer =
        deriver.firstAnswer(*unit, budget, &trace);
    if (failed(answer))
      return failure();
    lns::DeriverWork work = deriver.work() - before;

    if (trace.memoized) {
      remark << "\n  memoized";
    } else {
      for (unsigned skeleton : trace.ranked)
        remark << "\n  skeleton " << skeleton << ": "
               << deriver.skeleton(*unit, skeleton).plan.derivationText;
      for (const lns::FirstAnswerTrace::Tried &tried : trace.tried)
        remark << "\n  tried skeleton " << tried.skeleton << " default "
               << formatPrice(tried.defaultPrice) << " descended "
               << formatPrice(tried.descendedPrice);
    }
    std::string planText;
    if (*answer) {
      planText = formatSegmentPlan(deriver.skeleton(*unit, (*answer)->skeleton),
                                   (*answer)->plan);
      remark << "\n  answer: " << planText << " price "
             << formatLatency((*answer)->priced.cost) << " skeleton "
             << (*answer)->skeleton << " source "
             << lns::sourceName((*answer)->source);
    } else {
      remark << "\n  answer: refused";
    }
    printWork(remark, work);

    if (failed(checkDescended(*unit, trace)))
      return failure();
    if (*answer) {
      if (failed(checkReprice(*unit, setup, budget, planText, **answer)))
        return failure();
      remark << "\n  re-price agrees";
      if (reference == "solve" && !isDft(*unit)) {
        remark << "\n  no exact reference";
      } else if (reference == "solve") {
        FailureOr<bool> flat = isFlatShaped(*unit, **answer);
        if (failed(flat))
          return failure();
        if (!*flat) {
          remark << "\n  outside the flat plans";
        } else {
          FailureOr<bool> checked =
              checkExact(printed, setup, budget, **answer);
          if (failed(checked))
            return failure();
          remark << (*checked ? "\n  at or above the exact optimum"
                              : "\n  no exact reference");
        }
      }
    }
    printed.op->emitRemark() << text;
    return success();
  }

  void printWork(llvm::raw_ostream &remark, const lns::DeriverWork &work) {
    remark << "\n  work: plans priced " << work.plansPriced
           << " term lowerings " << work.termLowerings << " relayout forms "
           << work.relayoutForms << " relayout sizes " << work.relayoutSizes
           << " table entries " << work.tableEntries << " min-sum calls "
           << work.minSumCalls << " guard trips " << work.guardTrips
           << " fallbacks " << work.fallbacks << " exact stops "
           << work.exactStops << " estimate violations "
           << work.estimateViolations << " min-sum checks " << work.minSumChecks
           << " seeds refused " << work.seedsRefused
           << " witnesses untranslated " << work.witnessesUntranslated
           << " moves refused " << work.movesRefused;
  }

  // A unit of the archive stages, with its budget and key.
  struct ArchivedUnit {
    DerivationUnit unit;
    lns::PathBudget budget;
    lns::ArchiveKey key;
  };

  // Prints and checks stage=epoch and stage=heavy (output and checks are
  // described in Passes.td):
  // - every unit's first answer goes into one archive;
  // - one epoch runs over all units against the frozen first answers;
  // - for `heavy`, the heavy arm then runs over the frozen epoch results.
  LogicalResult printArchive(ModuleOp module, ArrayRef<PrintedUnit> printed,
                             const CostSetup &setup,
                             lns::SparseDeriver &deriver) {
    lns::SparseArchive archive(deriver);
    SmallVector<ArchivedUnit, 0> units;
    for (const PrintedUnit &each : printed) {
      FailureOr<DerivationUnit> unit =
          getDerivationUnit(each.op, each.contract);
      if (failed(unit))
        return failure();
      lns::PathBudget budget = budgetOf(*unit);
      lns::ArchiveKey key = archive.keyOf(*unit, budget);
      units.push_back({std::move(*unit), budget, std::move(key)});
    }
    SmallVector<std::pair<const DerivationUnit *, lns::PathBudget>> listed;
    for (const ArchivedUnit &unit : units) {
      if (failed(archive.answer(unit.unit, unit.budget)))
        return failure();
      listed.push_back({&unit.unit, unit.budget});
    }

    archive.freeze();
    std::map<lns::ArchiveKey, std::optional<lns::ArchiveEntry>> firsts =
        archive.snapshot();
    lns::EpochTrace trace;
    FailureOr<size_t> cheaper =
        archive.epoch(listed, lns::EpochOptions(), &trace);
    if (failed(cheaper))
      return failure();
    if (failed(checkNotDearer(module, firsts, archive)) ||
        failed(checkKeptCheapest(module, trace)) ||
        failed(checkReads(module, trace, archive.snapshot())))
      return failure();

    std::optional<lns::EpochTrace> heavyTrace;
    std::map<lns::ArchiveKey, std::optional<lns::ArchiveEntry>> epochs;
    if (stage == "heavy") {
      archive.freeze();
      epochs = archive.snapshot();
      heavyTrace.emplace();
      if (failed(
              archive.epoch(listed, lns::heavyEpochOptions(), &*heavyTrace)) ||
          failed(checkNotDearer(module, epochs, archive)) ||
          failed(checkKeptCheapest(module, *heavyTrace)) ||
          failed(checkReads(module, *heavyTrace, archive.snapshot())))
        return failure();
    }

    // One record per distinct key, in listing order.
    std::map<lns::ArchiveKey, size_t> recordOf;
    for (const ArchivedUnit &unit : units)
      recordOf.try_emplace(unit.key, recordOf.size());
    std::map<lns::ArchiveKey, size_t> firstUnitOf;
    std::map<lns::ArchiveKey, const lns::ArchiveEntry *> entries =
        archive.entries();
    for (auto [index, unit] : llvm::enumerate(units)) {
      std::string text;
      llvm::raw_string_ostream remark(text);
      remark << "sparse derivation: unit " << index << " mask key [";
      llvm::interleave(std::get<0>(unit.key).cells, remark, " ");
      remark << "]";
      if (tileDoublings.hasValue())
        remark << "\n  budget: max bytes " << *unit.budget.maxBytes;
      // A unit sharing an earlier unit's key prints no entries of its own but
      // is still re-priced, which reads the shared entry through its own slot
      // order.
      auto [firstUnit, isFirst] = firstUnitOf.try_emplace(unit.key, index);
      size_t record = recordOf.at(unit.key);
      if (!isFirst) {
        remark << "\n  same key as unit " << firstUnit->second;
      } else if (stage == "epoch") {
        printEntry(remark, "before", unit, firsts.at(unit.key), deriver,
                   archive);
        printEntry(remark, "after", unit, entries.at(unit.key), deriver,
                   archive);
        printRecord(remark, trace.units[record]);
      } else {
        printEntry(remark, "first", unit, firsts.at(unit.key), deriver,
                   archive);
        printEntry(remark, "epoch", unit, epochs.at(unit.key), deriver,
                   archive);
        printEntry(remark, "heavy", unit, entries.at(unit.key), deriver,
                   archive);
        printRecord(remark, heavyTrace->units[record]);
      }
      if (const lns::ArchiveEntry *entry = entries.at(unit.key)) {
        SegmentPlan plan = archive.planFor(unit.unit, *entry);
        std::string planText = formatSegmentPlan(
            deriver.skeleton(unit.unit, entry->skeleton), plan);
        lns::Answer answer{plan, entry->skeleton, lns::PricedPlan{},
                           entry->source};
        answer.priced.cost = entry->cost;
        if (failed(
                checkReprice(unit.unit, setup, unit.budget, planText, answer)))
          return failure();
        remark << "\n  re-price agrees";
      }
      unit.unit.op->emitRemark() << text;
    }

    std::string text;
    llvm::raw_string_ostream remark(text);
    remark << "sparse derivation: archive entries " << archive.size()
           << " epochs " << archive.epochs() << "\n  epoch: entries cheaper "
           << *cheaper << " offers kept " << trace.offersKept;
    if (heavyTrace)
      remark << "\n  heavy: offers kept " << heavyTrace->offersKept;
    if (traceReads)
      remark << "\n  reads from the snapshot checked";
    module.emitRemark() << text;
    return success();
  }

  // `before` or `after` (or `first`, `epoch`, `heavy`): the entry's plan,
  // price, source and epoch.
  void printEntry(llvm::raw_ostream &remark, StringRef label,
                  const ArchivedUnit &unit, const lns::ArchiveEntry *entry,
                  lns::SparseDeriver &deriver, lns::SparseArchive &archive) {
    remark << "\n  " << label << ": ";
    if (!entry) {
      remark << "refused";
      return;
    }
    remark << formatSegmentPlan(deriver.skeleton(unit.unit, entry->skeleton),
                                archive.planFor(unit.unit, *entry))
           << " price " << formatLatency(entry->cost) << " source "
           << lns::sourceName(entry->source) << " epoch " << entry->epoch;
  }
  void printEntry(llvm::raw_ostream &remark, StringRef label,
                  const ArchivedUnit &unit,
                  const std::optional<lns::ArchiveEntry> &entry,
                  lns::SparseDeriver &deriver, lns::SparseArchive &archive) {
    printEntry(remark, label, unit, entry ? &*entry : nullptr, deriver,
               archive);
  }

  // Per source, the candidates priced and those that improved (see
  // EpochTrace::Unit); then the neighbour and transplant counts, and the
  // work.
  void printRecord(llvm::raw_ostream &remark,
                   const lns::EpochTrace::Unit &record) {
    remark << "\n  candidates:";
    for (size_t source = 1; source < lns::EpochTrace::kNumSources; ++source)
      remark << " " << lns::sourceName(lns::Answer::Source(source)) << " "
             << record.candidates[source] << "/" << record.improved[source];
    remark << "\n  neighbours found " << record.neighboursFound
           << " transplants discarded " << record.transplantsDiscarded;
    printWork(remark, record.work);
  }

  // Every entry of `before` is in `archive`, at most as dear.
  LogicalResult checkNotDearer(
      ModuleOp module,
      const std::map<lns::ArchiveKey, std::optional<lns::ArchiveEntry>> &before,
      const lns::SparseArchive &archive) {
    std::map<lns::ArchiveKey, const lns::ArchiveEntry *> after =
        archive.entries();
    for (const auto &[key, entry] : before) {
      if (!entry)
        continue;
      auto found = after.find(key);
      if (found == after.end() || !found->second)
        return module.emitError() << "an epoch dropped an archive entry of "
                                  << formatLatency(entry->cost);
      if (found->second->cost > entry->cost &&
          !lns::pricesAgree(found->second->cost, entry->cost))
        return module.emitError() << "an epoch made an archive entry dearer: "
                                  << formatLatency(entry->cost) << " became "
                                  << formatLatency(found->second->cost);
    }
    return success();
  }

  // Every entry an epoch listed ends at most as dear as its entry before the
  // epoch and as every plan offered for it during the epoch. This catches a
  // keep that overwrites a cheaper entry written earlier in the same epoch,
  // which checkNotDearer, comparing only with the entry before, can miss.
  LogicalResult checkKeptCheapest(ModuleOp module,
                                  const lns::EpochTrace &trace) {
    for (const lns::EpochTrace::Unit &record : trace.units) {
      std::optional<double> bound = record.before;
      if (record.cheapestOffered &&
          (!bound || *record.cheapestOffered < *bound))
        bound = record.cheapestOffered;
      if (!bound)
        continue;
      if (!record.after ||
          (*record.after > *bound && !lns::pricesAgree(*record.after, *bound)))
        return module.emitError()
               << "an epoch kept an archive entry dearer than its cheapest "
                  "plan: "
               << formatLatency(*bound) << " became "
               << (record.after ? formatLatency(*record.after) : "refused");
    }
    return success();
  }

  // Under `trace`, every plan an epoch read from the snapshot is the plan
  // the snapshot holds under the key it was read from.
  LogicalResult
  checkReads(ModuleOp module, const lns::EpochTrace &trace,
             const std::map<lns::ArchiveKey, std::optional<lns::ArchiveEntry>>
                 &snapshot) {
    if (!traceReads)
      return success();
    for (const lns::EpochTrace::Unit &record : trace.units)
      for (const lns::EpochTrace::Read &read : record.reads) {
        auto found = snapshot.find(read.from);
        if (found == snapshot.end() || !found->second ||
            !(found->second->plan == read.plan))
          return module.emitError()
                 << "a " << lns::sourceName(read.source)
                 << " candidate was read from outside the frozen snapshot";
      }
    return success();
  }

  // Each descended skeleton's price is at most its default plan's.
  LogicalResult checkDescended(const DerivationUnit &unit,
                               const lns::FirstAnswerTrace &trace) {
    for (const lns::FirstAnswerTrace::Tried &tried : trace.tried)
      if (tried.defaultPrice && *tried.descendedPrice > *tried.defaultPrice &&
          !lns::pricesAgree(*tried.descendedPrice, *tried.defaultPrice))
        return unit.op->emitError()
               << "descend from skeleton " << tried.skeleton
               << "'s default plan reached "
               << formatLatency(*tried.descendedPrice)
               << ", dearer than the default's "
               << formatLatency(*tried.defaultPrice);
    return success();
  }

  // Prices `planText` on a fresh query, ledger and skeleton, which must give
  // the answer's price within the budget.
  LogicalResult checkReprice(const DerivationUnit &unit, const CostSetup &setup,
                             const lns::PathBudget &budget, StringRef planText,
                             const lns::Answer &answer) {
    auto emitError = [&] { return unit.op->emitError(); };
    FailureOr<SegmentPlan> derivationOnly =
        parseSegmentPlan(planText, nullptr, emitError);
    if (failed(derivationOnly))
      return failure();
    FailureOr<Skeleton> skeleton =
        buildSkeleton(unit, getAssignmentMesh(unit.op, unit.contract),
                      derivationOnly->choices);
    if (failed(skeleton))
      return failure();
    FailureOr<SegmentPlan> parsed =
        parseSegmentPlan(planText, &*skeleton, emitError);
    if (failed(parsed))
      return failure();
    KernelCostQuery query(setup);
    lns::AtomLedger ledger(query, keyOptions());
    lns::SegmentPricer pricer(query, ledger);
    FailureOr<lns::PricedPlan> priced = pricer.price(
        unit, *skeleton, parsed->layouts, budget, /*withSteps=*/false);
    if (failed(priced))
      return failure();
    if (priced->refused)
      return unit.op->emitError()
             << "the answer " << planText
             << " is refused when priced afresh: " << priced->rejection;
    if (!lns::pricesAgree(priced->cost, answer.priced.cost))
      return unit.op->emitError()
             << "the answer " << planText << " prices "
             << formatLatency(priced->cost) << " afresh but was found at "
             << formatLatency(answer.priced.cost);
    return success();
  }

  // Only a dft unit has flat plans, and so an exact reference.
  static bool isDft(const DerivationUnit &unit) {
    FailureOr<TypedDescription> described = describe(unit.op);
    assert(succeeded(described) && "a derivation unit's op is described");
    return described->description.kind.getValue() == "dft";
  }

  // Whether the answer's derivation has a flat plan's shape
  // (buildFlatPlanShape): a chain of rule steps whose children are base steps
  // but for the last, which is the next step of the chain. Other derivations
  // of a dft (a block nested in a non-last child) aren't flat plans, so the
  // flat-plan optimum doesn't bound them.
  FailureOr<bool> isFlatShaped(const DerivationUnit &unit,
                               const lns::Answer &answer) {
    FailureOr<TypedDescription> described = describe(unit.op);
    assert(succeeded(described) && "a derivation unit's op is described");
    DerivationCache::Access access =
        getDerivationCache(unit.op->getContext()).use();
    KeyId key = internKey(access, unit.op, described->description).id;
    FailureOr<Derivation> derivation = buildDerivation(
        access.expander, key, answer.plan.choices, unit.op->getLoc());
    if (failed(derivation))
      return failure();
    const Derivation *step = &*derivation;
    while (!step->children.empty()) {
      for (const Derivation &child : ArrayRef(step->children).drop_back())
        if (!child.children.empty())
          return false;
      step = &step->children.back();
    }
    return true;
  }

  // The unit's flat plans solved exactly over every layout within `budget`;
  // the answer may not be cheaper. False, with nothing checked, when there is
  // no optimum to check against: the unit has no flat-plan view, too many
  // layouts to solve over, or no flat plan within the budget.
  FailureOr<bool> checkExact(const PrintedUnit &printed, const CostSetup &setup,
                             const lns::PathBudget &budget,
                             const lns::Answer &answer) {
    std::optional<FlatPlanUnit> flatUnit;
    SmallVector<Layout> layouts;
    {
      // Those refusals mean no reference, so their diagnostics are dropped.
      ScopedDiagnosticHandler quiet(printed.op->getContext(),
                                    [](Diagnostic &) { return success(); });
      FailureOr<FlatPlanUnit> viewed =
          getFlatPlanUnit(printed.op, printed.contract);
      if (failed(viewed))
        return false;
      size_t widest = viewed->maskDigits.size();
      if (budget.maxReplicated)
        widest = std::min<size_t>(widest, *budget.maxReplicated);
      FailureOr<SmallVector<Layout>> every = lns::everyLayout(*viewed, widest);
      if (failed(every))
        return false;
      flatUnit = std::move(*viewed);
      layouts = std::move(*every);
    }
    lns::PathPricing pricing(setup);
    FailureOr<lns::Solution> solution =
        lns::solvePath(*flatUnit, layouts, pricing, budget);
    if (failed(solution))
      return failure();
    if (solution->plan.runs.empty())
      return false;
    if (answer.priced.cost < solution->cost &&
        !lns::pricesAgree(answer.priced.cost, solution->cost))
      return printed.op->emitError()
             << "the answer prices " << formatLatency(answer.priced.cost)
             << ", below the exact flat-plan optimum "
             << formatLatency(solution->cost);
    return true;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
