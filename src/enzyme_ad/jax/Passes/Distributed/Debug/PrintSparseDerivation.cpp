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
    if (stage != "first")
      return module.emitError()
             << "unknown `stage` '" << stage << "': expected `first`";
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
             << (*answer)->skeleton << " source first";
    } else {
      remark << "\n  answer: refused";
    }
    remark << "\n  work: plans priced " << work.plansPriced
           << " term lowerings " << work.termLowerings << " relayout forms "
           << work.relayoutForms << " relayout sizes " << work.relayoutSizes
           << " table entries " << work.tableEntries << " min-sum calls "
           << work.minSumCalls << " guard trips " << work.guardTrips
           << " fallbacks " << work.fallbacks << " exact stops "
           << work.exactStops << " estimate violations "
           << work.estimateViolations << " min-sum checks " << work.minSumChecks
           << " seeds refused " << work.seedsRefused
           << " witnesses untranslated " << work.witnessesUntranslated;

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
