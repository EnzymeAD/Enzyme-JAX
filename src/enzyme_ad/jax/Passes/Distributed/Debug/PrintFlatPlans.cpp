#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <chrono>
#include <cmath>

#define DEBUG_TYPE "print-flat-plans"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTFLATPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

// Appends `plan`'s lines to `remark`, from `flat plan: runs` to its peak.
void printPlan(InFlightDiagnostic &remark, const FlatPlanUnit &unit,
               const FlatPlan &plan, const PlacedFlatPlan &placed,
               const lns::FlatPlanPrice &price, const lns::PlanPeak &peak) {
  remark << "flat plan: runs " << plan.runs.size() << " cost "
         << formatLatency(price.total);
  remark << "\n  mask digits ["
         << llvm::join(llvm::map_range(
                           unit.maskDigits,
                           [](size_t digit) { return std::to_string(digit); }),
                       " ")
         << "] in " << formatLayout(unit.lin) << " out "
         << formatLayout(unit.lout);
  remark << "\n  enter " << formatLayout(unit.lin) << " -> "
         << formatLayout(plan.runs.front().layout) << " cost "
         << formatLatency(price.enter);
  for (auto [index, run] : llvm::enumerate(plan.runs)) {
    remark << "\n  run " << index << " to " << formatPoint(run.end) << " at "
           << formatLayout(run.layout) << " cost "
           << formatLatency(price.runs[index]);
    if (index + 1 < plan.runs.size())
      remark << "\n  change " << formatLayout(run.layout) << " -> "
             << formatLayout(plan.runs[index + 1].layout) << " cost "
             << formatLatency(price.changes[index]);
  }
  remark << "\n  leave " << formatLayout(plan.runs.back().layout) << " -> "
         << formatLayout(unit.lout) << " cost " << formatLatency(price.leave);
  remark << "\n  derivation " << placed.materialized.derivationText;
  remark << "\n  peak: replication " << peak.replication << " bytes "
         << peak.bytes;
}

// Appends the run columns' counters to `remark`: what sharing run prices
// across tables saved (RunColumnCache::Counts).
void printRunColumns(InFlightDiagnostic &remark,
                     const lns::RunColumnCache &runColumns) {
  lns::RunColumnCache::Counts counts = runColumns.counts();
  remark << "\n  tables: run keys " << counts.runKeys << " columns priced "
         << counts.columnsPriced << " reused " << counts.columnsReused
         << " probes " << counts.probesBuilt;
}

struct PrintFlatPlansPass
    : public impl::PrintFlatPlansPassBase<PrintFlatPlansPass> {
  using PrintFlatPlansPassBase::PrintFlatPlansPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    std::optional<PathPrune> parsedPrune = parsePathPrune(prune);
    if (!parsedPrune) {
      moduleOp.emitError() << "unknown `prune` '" << prune
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathPrune = *parsedPrune;
    std::optional<RelayoutKey> parsedRelayoutKey =
        parseRelayoutKey(relayoutKey);
    if (!parsedRelayoutKey) {
      moduleOp.emitError() << "unknown `relayout-key` '" << relayoutKey
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathRelayoutKey = *parsedRelayoutKey;
    std::optional<TableReuse> parsedTables = parseTableReuse(tables);
    if (!parsedTables) {
      moduleOp.emitError() << "unknown `tables` '" << tables
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathTables = *parsedTables;
    std::optional<TermKey> parsedTermKey = parseTermKey(termKey);
    if (!parsedTermKey) {
      moduleOp.emitError() << "unknown `term-key` '" << termKey
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathTermKey = *parsedTermKey;
    std::optional<FlatPlan> parsedPlan;
    std::optional<SmallVector<Layout>> alphabet;
    if (!plan.empty()) {
      if (layouts.hasValue() || bruteForce || replicated ||
          maxBytes.hasValue() || maxReplicated.hasValue() || widen != 0) {
        moduleOp.emitError()
            << "`layouts`, `brute-force`, `replicated`, `max-bytes`, "
               "`max-replicated` and `widen` are for solving, so they don't "
               "go with `plan`";
        return signalPassFailure();
      }
      if (settings != 0) {
        moduleOp.emitError() << "`settings` compares solves, so it doesn't go "
                                "with `plan`";
        return signalPassFailure();
      }
      FailureOr<FlatPlan> parsed = lns::parsePlan(StringRef(plan));
      if (failed(parsed)) {
        moduleOp.emitError() << "malformed plan '" << plan << "': expected "
                             << lns::kPlanFormHint;
        return signalPassFailure();
      }
      parsedPlan = std::move(*parsed);
    } else if (layouts.hasValue()) {
      if (replicated) {
        moduleOp.emitError() << "`replicated` widens the default alphabet, so "
                                "it doesn't go with `layouts`";
        return signalPassFailure();
      }
      FailureOr<SmallVector<Layout>> parsed = parseAlphabet(moduleOp);
      if (failed(parsed))
        return signalPassFailure();
      alphabet = std::move(*parsed);
    }
    if (bruteForce && widen != 0) {
      // Brute force over a widened alphabet would exceed its cap on any mask
      // that widening helps.
      moduleOp.emitError() << "`widen` grows the alphabet past what "
                              "`brute-force` covers, so they don't go together";
      return signalPassFailure();
    }
    if (settings != 0 && (bruteForce || widen != 0)) {
      moduleOp.emitError() << "`settings` compares plain solves, so it doesn't "
                              "go with `brute-force` or `widen`";
      return signalPassFailure();
    }
    if (maxBytes.hasValue() && maxBytes.getValue() < 0) {
      moduleOp.emitError() << "`max-bytes` is " << maxBytes.getValue()
                           << ": give a byte count of at least 0";
      return signalPassFailure();
    }

    SmallVector<DistributedKernelOp> units;
    moduleOp->walk([&](DistributedKernelOp kernel) {
      if (kernel->hasAttr(kDerivationUnitAttrName))
        units.push_back(kernel);
    });
    if (units.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(moduleOp);
    if (failed(setup))
      return signalPassFailure();
    lns::PathPricing pricing(*setup, pathRelayoutKey, pathTermKey);

    // The settings' shared solves share one set of forms across every unit,
    // as pricingAt's pricings do.
    auto forms = std::make_shared<lns::RelayoutForms>();
    bool ok = true;
    for (auto [index, unit] : llvm::enumerate(units)) {
      FailureOr<FlatPlanUnit> flatUnit = readUnit(unit);
      if (failed(flatUnit)) {
        ok = false;
        continue;
      }
      if (parsedPlan)
        ok &= succeeded(
            printGivenPlan(unit, *flatUnit, *parsedPlan, pricing.query));
      else if (settings != 0)
        ok &= succeeded(printSettings(unit, *flatUnit, index, alphabet, *setup,
                                      pricing, forms));
      else
        ok &= succeeded(printSolution(unit, *flatUnit, alphabet, pricing));
    }
    if (!ok)
      signalPassFailure();
  }

  // The layouts of `layouts`, separated by `;`, each as lns::parseLayout reads
  // it. Errors at `moduleOp` for an empty alphabet, a malformed one or a layout
  // repeating a position; each layout's length and range are checked against
  // each unit.
  FailureOr<SmallVector<Layout>> parseAlphabet(ModuleOp moduleOp) const {
    SmallVector<Layout> parsedAlphabet;
    if (layouts.empty())
      return moduleOp.emitError()
             << "`layouts` is empty: give at least one layout";
    SmallVector<StringRef> pieces;
    StringRef(layouts).split(pieces, ';');
    for (StringRef piece : pieces) {
      FailureOr<Layout> layout = lns::parseLayout(piece);
      if (failed(layout))
        return moduleOp.emitError()
               << "malformed layouts '" << layouts
               << "': expected layouts separated by `;`, each its entries "
                  "joined by `,`, each a position or `-`";
      for (auto [index, position] : llvm::enumerate(*layout))
        if (position &&
            llvm::is_contained(ArrayRef(*layout).take_front(index), position))
          return moduleOp.emitError()
                 << "layout '" << piece << "' of `layouts` holds position "
                 << *position << " twice";
      parsedAlphabet.push_back(std::move(*layout));
    }
    return parsedAlphabet;
  }

  FailureOr<FlatPlanUnit> readUnit(DistributedKernelOp kernel) {
    FailureOr<KernelReading> reading = meshFromKernel(kernel);
    if (failed(reading))
      return failure();
    Operation *op = &kernel.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
    if (failed(contract))
      return failure();
    return getFlatPlanUnit(op, *contract);
  }

  LogicalResult printGivenPlan(DistributedKernelOp kernel,
                               const FlatPlanUnit &unit, const FlatPlan &parsed,
                               KernelCostQuery &query) {
    FailureOr<PlacedFlatPlan> placed = materializeFlatPlan(unit, parsed);
    if (failed(placed))
      return failure();
    FailureOr<lns::FlatPlanPrice> price = lns::priceFlatPlan(query, *placed);
    if (failed(price))
      return failure();
    InFlightDiagnostic remark = kernel.emitRemark();
    printPlan(remark, unit, parsed, *placed, *price,
              lns::planPeak(unit, parsed));
    return success();
  }

  // The layouts `unit` is solved over and the options' budget. An unset
  // `alphabet` is every injective layout, or with `replicated` every layout.
  // Fails, with an error at the unit's op, when a layout of `alphabet`
  // doesn't fit the unit or there are too many layouts.
  FailureOr<std::pair<SmallVector<Layout>, lns::PathBudget>>
  solveInputs(const FlatPlanUnit &unit,
              const std::optional<SmallVector<Layout>> &alphabet) {
    SmallVector<Layout> layouts;
    if (alphabet) {
      for (const Layout &layout : *alphabet)
        if (layout.size() != unit.maskDigits.size() ||
            llvm::any_of(layout, [&](std::optional<Position> position) {
              return position && *position >= unit.getNumPositions();
            }))
          return unit.op->emitError()
                 << "layout " << formatLayout(layout)
                 << " of `layouts` doesn't fit the unit: it has "
                 << unit.maskDigits.size() << " mask digits and "
                 << unit.getNumPositions() << " positions";
      layouts = *alphabet;
    }
    lns::PathBudget budget;
    if (maxBytes.hasValue())
      budget.maxBytes = maxBytes.getValue();
    if (maxReplicated.hasValue())
      budget.maxReplicated = maxReplicated.getValue();
    if (!alphabet) {
      // Enumerating only up to the replication budget keeps a budget that
      // fits under the layout cap from being refused for the layouts it drops.
      size_t widest = replicated ? unit.maskDigits.size() : 0;
      if (budget.maxReplicated)
        widest = std::min(widest, *budget.maxReplicated);
      FailureOr<SmallVector<Layout>> every = lns::everyLayout(unit, widest);
      if (failed(every))
        return failure();
      layouts = std::move(*every);
    }
    return std::make_pair(std::move(layouts), budget);
  }

  // Solves `unit` over `alphabet` (as solveInputs reads it) within the
  // options' budget, widened for `widen` rounds, and prints the solution, with
  // the brute-force check under `brute-force`.
  LogicalResult
  printSolution(DistributedKernelOp kernel, const FlatPlanUnit &unit,
                const std::optional<SmallVector<Layout>> &alphabet,
                lns::PathPricing &pricing) {
    FailureOr<std::pair<SmallVector<Layout>, lns::PathBudget>> inputs =
        solveInputs(unit, alphabet);
    if (failed(inputs))
      return failure();
    auto &[layouts, budget] = *inputs;

    // The brute force goes first so that an alphabet over its cap fails
    // without paying for a solve.
    std::optional<lns::BruteForce> bruteForced;
    if (bruteForce) {
      FailureOr<lns::BruteForce> result =
          lns::bruteForcePaths(unit, layouts, pricing, budget);
      if (failed(result))
        return failure();
      bruteForced = *result;
    }
    FailureOr<lns::Widened> widened =
        lns::widenPath(unit, layouts, pricing, budget, widen,
                       /*first=*/std::nullopt, pathPrune, pathTables);
    if (failed(widened))
      return failure();
    const lns::Solution *solution = &widened->solution;

    {
      InFlightDiagnostic remark = kernel.emitRemark();
      if (solution->placed)
        printPlan(remark, unit, solution->plan, *solution->placed,
                  *solution->price,
                  {solution->peakReplication, solution->peakBytes});
      else
        remark << "flat plan: none legal over the alphabet";
      remark << "\n  solve: states " << solution->states << " cost "
             << formatLatency(solution->cost);
      if (solution->price)
        remark << " re-price " << formatLatency(solution->price->total);
      remark << " changes " << solution->changesPriced;
      if (solution->changesPruned)
        remark << " pruned " << *solution->changesPruned;
      if (widen != 0)
        remark << "\n  widen: rounds " << widened->rounds << " layouts "
               << widened->layouts << " cost "
               << formatLatency(widened->firstCost) << " -> "
               << formatLatency(solution->cost);
      if (bruteForced)
        remark << "\n  brute force: plans " << bruteForced->plans << " minimum "
               << formatLatency(bruteForced->minimum);
      // Widening rounds are where one solve reads earlier tables' runs.
      if (widen != 0)
        printRunColumns(remark, *pricing.runColumns);
    }
    if (bruteForced && !lns::pricesAgree(solution->cost, bruteForced->minimum))
      return unit.op->emitError()
             << "the solve's cost " << formatLatency(solution->cost)
             << " is not the minimum over every flat plan, "
             << formatLatency(bruteForced->minimum);
    return success();
  }

  // Solves `unit`, the `index`th in module order, at the mesh's own links and
  // `settings` - 1 seeded draws, once from shared tables and `forms` and once
  // afresh per setting, and prints both; fails when they disagree.
  LogicalResult
  printSettings(DistributedKernelOp kernel, const FlatPlanUnit &unit,
                size_t index,
                const std::optional<SmallVector<Layout>> &alphabet,
                const CostSetup &setup, lns::PathPricing &ownPricing,
                const std::shared_ptr<lns::RelayoutForms> &forms) {
    FailureOr<std::pair<SmallVector<Layout>, lns::PathBudget>> inputs =
        solveInputs(unit, alphabet);
    if (failed(inputs))
      return failure();
    auto &[layouts, budget] = *inputs;

    MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
    SmallVector<MeshCostParams> linkSettings;
    SmallVector<std::string> keys;
    for (size_t draw = 0; draw < settings; ++draw) {
      MeshCostParams params =
          draw == 0 ? machine
                    : lns::drawLinks(machine,
                                     "flat plan unit " + std::to_string(index) +
                                         "\ndraw " + std::to_string(draw));
      std::string key = meshParamsKey(params);
      if (llvm::is_contained(keys, key))
        continue;
      keys.push_back(std::move(key));
      linkSettings.push_back(std::move(params));
    }

    using Clock = std::chrono::steady_clock;
    [[maybe_unused]] auto secondsSince = [](Clock::time_point start) {
      return std::chrono::duration<double>(Clock::now() - start).count();
    };
    size_t formsBefore = forms->built();
    size_t patternsBefore = forms->patterns();
    TermPricer &termPricer = *ownPricing.termPricer;
    size_t termsBefore = termPricer.ownPrices();
    size_t termChecksBefore = termPricer.checks();
    SmallVector<std::unique_ptr<lns::PathPricing>> shared;
    for (const MeshCostParams &params : linkSettings)
      shared.push_back(std::make_unique<lns::PathPricing>(
          setup, params, ownPricing.termPricer, forms, ownPricing.runColumns,
          pathRelayoutKey, pathTermKey));
    auto start = Clock::now();
    FailureOr<lns::PathTables> tables = lns::PathTables::build(
        unit, layouts, budget, *shared.front(), pathTables);
    if (failed(tables))
      return failure();
    LLVM_DEBUG(llvm::dbgs() << "print-flat-plans: unit " << index
                            << " tables over " << tables->alphabet.size()
                            << " layouts in " << secondsSince(start) << " s\n");
    std::vector<lns::Solution> sharedSolutions;
    for (auto [setting, pricing] : llvm::enumerate(shared)) {
      start = Clock::now();
      FailureOr<lns::Solution> solution =
          lns::solvePath(unit, *tables, *pricing, pathPrune);
      if (failed(solution))
        return failure();
      LLVM_DEBUG(llvm::dbgs() << "print-flat-plans: unit " << index
                              << " shared solve at setting " << setting
                              << " in " << secondsSince(start) << " s, "
                              << forms->built() << " forms\n");
      sharedSolutions.push_back(std::move(*solution));
    }

    size_t priced = 0, checked = 0;
    for (const std::unique_ptr<lns::PathPricing> &pricing : shared) {
      priced += pricing->priced();
      checked += pricing->checked();
    }
    InFlightDiagnostic remark = kernel.emitRemark();
    size_t built = forms->built() - formsBefore;
    size_t patterns = forms->patterns() - patternsBefore;
    // A price reuses a form unless its own key's form was built for it: a
    // pattern's, or under `off` a full key's. `check` builds further full-key
    // forms for its comparisons only.
    size_t builtForPrices =
        pathRelayoutKey == RelayoutKey::Off ? built : patterns;
    assert(builtForPrices <= priced && "every form built was priced");
    remark << "settings " << linkSettings.size() << " forms " << built
           << " prices " << priced << " reused " << priced - builtForPrices
           << " patterns " << patterns;
    if (pathRelayoutKey == RelayoutKey::Check)
      remark << " checked " << checked;
    // Terms the shared solves priced at their own assignment. Under `term-key`
    // `on` and `check`, an assignment whose canonical key was priced earlier
    // is not counted. `terms-checked` counts the comparisons `check` made.
    remark << " terms " << termPricer.ownPrices() - termsBefore;
    if (pathTermKey == TermKey::Check)
      remark << " terms-checked " << termPricer.checks() - termChecksBefore;
    auto formatSolved = [](const lns::Solution &solution) {
      return (solution.plan.runs.empty() ? std::string("none")
                                         : lns::formatPlan(solution.plan)) +
             " cost " + formatLatency(solution.cost);
    };
    for (auto [setting, params, sharedSolution] :
         llvm::enumerate(linkSettings, sharedSolutions)) {
      lns::PathPricing fresh(setup, params, ownPricing.termPricer,
                             /*forms=*/nullptr, /*runColumns=*/nullptr,
                             pathRelayoutKey, pathTermKey);
      start = Clock::now();
      FailureOr<lns::Solution> freshSolution =
          lns::solvePath(unit, layouts, fresh, budget, pathPrune, pathTables);
      if (failed(freshSolution))
        return failure();
      LLVM_DEBUG(llvm::dbgs() << "print-flat-plans: unit " << index
                              << " fresh solve at setting " << setting << " in "
                              << secondsSince(start) << " s\n");
      remark << "\n  setting " << setting << " shared "
             << formatSolved(sharedSolution) << " fresh "
             << formatSolved(*freshSolution);
      if (lns::formatPlan(sharedSolution.plan) !=
              lns::formatPlan(freshSolution->plan) ||
          !lns::pricesAgree(sharedSolution.cost, freshSolution->cost)) {
        remark.report();
        return unit.op->emitError()
               << "at link setting " << setting
               << ", the solve from shared tables and forms gives "
               << formatSolved(sharedSolution) << " but a fresh solve gives "
               << formatSolved(*freshSolution);
      }
    }
    return success();
  }

  // The `prune`, `relayout-key`, `tables` and `term-key` options, parsed.
  PathPrune pathPrune = PathPrune::On;
  RelayoutKey pathRelayoutKey = RelayoutKey::On;
  TableReuse pathTables = TableReuse::On;
  TermKey pathTermKey = TermKey::On;
};

} // namespace

} // namespace mlir::enzyme::distributed
