#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <cmath>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTFLATPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

// The unsigned integers of `text` separated by `separator`; none for an empty
// `text`.
FailureOr<SmallVector<size_t>> parseNumbers(StringRef text, char separator) {
  SmallVector<size_t> numbers;
  if (text.empty())
    return numbers;
  SmallVector<StringRef> pieces;
  text.split(pieces, separator);
  for (StringRef piece : pieces) {
    size_t number;
    if (piece.trim().getAsInteger(10, number))
      return failure();
    numbers.push_back(number);
  }
  return numbers;
}

// The layout of `text`, its entries separated by `,`: an unsigned integer for
// a held position, `-` for a replicated mask digit. None for an empty `text`.
FailureOr<Layout> parseLayout(StringRef text) {
  Layout layout;
  if (text.empty())
    return layout;
  SmallVector<StringRef> pieces;
  text.split(pieces, ',');
  for (StringRef piece : pieces) {
    piece = piece.trim();
    if (piece == "-") {
      layout.push_back(std::nullopt);
      continue;
    }
    size_t position;
    if (piece.getAsInteger(10, position))
      return failure();
    layout.push_back(position);
  }
  return layout;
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

struct PrintFlatPlansPass
    : public impl::PrintFlatPlansPassBase<PrintFlatPlansPass> {
  using PrintFlatPlansPassBase::PrintFlatPlansPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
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
      FailureOr<FlatPlan> parsed = parsePlan();
      if (failed(parsed)) {
        moduleOp.emitError() << "malformed plan '" << plan
                             << "': expected runs `<point>:<layout>` separated "
                                "by `;`, a point's counts joined by `.` and a "
                                "layout's entries by `,`, each a position or "
                                "`-`";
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
    lns::PathPricing pricing(*setup);

    bool ok = true;
    for (DistributedKernelOp unit : units) {
      FailureOr<FlatPlanUnit> flatUnit = readUnit(unit);
      if (failed(flatUnit)) {
        ok = false;
        continue;
      }
      ok &= succeeded(
          parsedPlan
              ? printGivenPlan(unit, *flatUnit, *parsedPlan, pricing.query)
              : printSolution(unit, *flatUnit, alphabet, pricing));
    }
    if (!ok)
      signalPassFailure();
  }

  FailureOr<FlatPlan> parsePlan() const {
    FlatPlan parsed;
    SmallVector<StringRef> runs;
    StringRef(plan).split(runs, ';');
    for (StringRef run : runs) {
      auto [pointText, layoutText] = run.split(':');
      if (!run.contains(':') || layoutText.contains(':'))
        return failure();
      FailureOr<SmallVector<size_t>> point = parseNumbers(pointText, '.');
      FailureOr<Layout> layout = parseLayout(layoutText);
      if (failed(point) || point->empty() || failed(layout))
        return failure();
      parsed.runs.push_back({std::move(*point), std::move(*layout)});
    }
    return parsed;
  }

  // The layouts of `layouts`, separated by `;`, each as parseLayout reads it.
  // Errors at `moduleOp` for an empty alphabet, a malformed one or a layout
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
      FailureOr<Layout> layout = parseLayout(piece);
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

  // Solves `unit` over `alphabet` within the options' budget, widened for
  // `widen` rounds, and prints the solution, with the brute-force check under
  // `brute-force`. An unset `alphabet` is every injective layout, or with
  // `replicated` every layout.
  LogicalResult
  printSolution(DistributedKernelOp kernel, const FlatPlanUnit &unit,
                const std::optional<SmallVector<Layout>> &alphabet,
                lns::PathPricing &pricing) {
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
        lns::widenPath(unit, layouts, pricing, budget, widen);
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
      if (widen != 0)
        remark << "\n  widen: rounds " << widened->rounds << " layouts "
               << widened->layouts << " cost "
               << formatLatency(widened->firstCost) << " -> "
               << formatLatency(solution->cost);
      if (bruteForced)
        remark << "\n  brute force: plans " << bruteForced->plans << " minimum "
               << formatLatency(bruteForced->minimum);
    }
    if (bruteForced && !lns::pricesAgree(solution->cost, bruteForced->minimum))
      return unit.op->emitError()
             << "the solve's cost " << formatLatency(solution->cost)
             << " is not the minimum over every flat plan, "
             << formatLatency(bruteForced->minimum);
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
