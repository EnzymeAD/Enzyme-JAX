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

// Appends `plan`'s lines to `remark`, from `flat plan: runs` to its
// derivation.
void printPlan(InFlightDiagnostic &remark, const FlatPlanUnit &unit,
               const FlatPlan &plan, const PlacedFlatPlan &placed,
               const lns::FlatPlanPrice &price) {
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
}

struct PrintFlatPlansPass
    : public impl::PrintFlatPlansPassBase<PrintFlatPlansPass> {
  using PrintFlatPlansPassBase::PrintFlatPlansPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    std::optional<FlatPlan> parsedPlan;
    std::optional<SmallVector<Layout>> alphabet;
    if (!plan.empty()) {
      if (layouts.hasValue() || bruteForce) {
        moduleOp.emitError() << "`layouts` and `brute-force` are for solving, "
                                "so they don't go with `plan`";
        return signalPassFailure();
      }
      FailureOr<FlatPlan> parsed = parsePlan();
      if (failed(parsed)) {
        moduleOp.emitError() << "malformed plan '" << plan
                             << "': expected runs `<point>:<layout>` separated "
                                "by `;`, a point's counts joined by `.` and a "
                                "layout's positions by `,`";
        return signalPassFailure();
      }
      parsedPlan = std::move(*parsed);
    } else if (layouts.hasValue()) {
      FailureOr<SmallVector<Layout>> parsed = parseAlphabet(moduleOp);
      if (failed(parsed))
        return signalPassFailure();
      alphabet = std::move(*parsed);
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
      FailureOr<SmallVector<size_t>> positions = parseNumbers(layoutText, ',');
      if (failed(point) || point->empty() || failed(positions))
        return failure();
      FlatPlan::Run &parsedRun = parsed.runs.emplace_back();
      parsedRun.end = std::move(*point);
      for (size_t position : *positions)
        parsedRun.layout.push_back(position);
    }
    return parsed;
  }

  // The layouts of `layouts`, separated by `;`, each its positions joined by
  // `,`. Errors at `moduleOp` for an empty alphabet, a malformed one or a
  // layout repeating a position; each layout's length and range are checked
  // against each unit.
  FailureOr<SmallVector<Layout>> parseAlphabet(ModuleOp moduleOp) const {
    SmallVector<Layout> parsedAlphabet;
    if (layouts.empty())
      return moduleOp.emitError()
             << "`layouts` is empty: give at least one layout";
    SmallVector<StringRef> pieces;
    StringRef(layouts).split(pieces, ';');
    for (StringRef piece : pieces) {
      FailureOr<SmallVector<size_t>> positions = parseNumbers(piece, ',');
      if (failed(positions))
        return moduleOp.emitError()
               << "malformed layouts '" << layouts
               << "': expected layouts separated by `;`, each its positions "
                  "joined by `,`";
      Layout &layout = parsedAlphabet.emplace_back();
      for (size_t position : *positions) {
        if (llvm::is_contained(layout, position))
          return moduleOp.emitError()
                 << "layout '" << piece << "' of `layouts` holds position "
                 << position << " twice";
        layout.push_back(position);
      }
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
    printPlan(remark, unit, parsed, *placed, *price);
    return success();
  }

  // Solves `unit` over `alphabet` (every injective layout when unset) and
  // prints the solution, with the brute-force check under `brute-force`.
  LogicalResult
  printSolution(DistributedKernelOp kernel, const FlatPlanUnit &unit,
                const std::optional<SmallVector<Layout>> &alphabet,
                lns::PathPricing &pricing) {
    SmallVector<Layout> layouts;
    if (alphabet) {
      for (const Layout &layout : *alphabet)
        if (layout.size() != unit.maskDigits.size() ||
            llvm::any_of(layout, [&](std::optional<Position> position) {
              return *position >= unit.getNumPositions();
            }))
          return unit.op->emitError()
                 << "layout " << formatLayout(layout)
                 << " of `layouts` doesn't fit the unit: it has "
                 << unit.maskDigits.size() << " mask digits and "
                 << unit.getNumPositions() << " positions";
      layouts = *alphabet;
    } else {
      FailureOr<SmallVector<Layout>> every = lns::everyInjectiveLayout(unit);
      if (failed(every))
        return failure();
      layouts = std::move(*every);
    }

    // The brute force goes first so that an alphabet over its cap fails
    // without paying for a solve.
    std::optional<lns::BruteForce> bruteForced;
    if (bruteForce) {
      FailureOr<lns::BruteForce> result =
          lns::bruteForcePaths(unit, layouts, pricing);
      if (failed(result))
        return failure();
      bruteForced = *result;
    }
    FailureOr<lns::Solution> solution = lns::solvePath(unit, layouts, pricing);
    if (failed(solution))
      return failure();

    {
      InFlightDiagnostic remark = kernel.emitRemark();
      if (solution->placed)
        printPlan(remark, unit, solution->plan, *solution->placed,
                  *solution->price);
      else
        remark << "flat plan: none legal over the alphabet";
      remark << "\n  solve: states " << solution->states << " cost "
             << formatLatency(solution->cost);
      if (solution->price)
        remark << " re-price " << formatLatency(solution->price->total);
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
