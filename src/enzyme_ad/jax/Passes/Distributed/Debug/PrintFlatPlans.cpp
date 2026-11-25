#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTFLATPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  return llvm::formatv("{0:f3}", latency).str();
}

// `[4 5]`, `-` for a mask digit holding no position.
std::string formatLayout(const Layout &layout) {
  return "[" +
         llvm::join(llvm::map_range(layout,
                                    [](std::optional<Position> position) {
                                      return position
                                                 ? std::to_string(*position)
                                                 : std::string("-");
                                    }),
                    " ") +
         "]";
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

struct PrintFlatPlansPass
    : public impl::PrintFlatPlansPassBase<PrintFlatPlansPass> {
  using PrintFlatPlansPassBase::PrintFlatPlansPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (plan.empty()) {
      moduleOp.emitError() << "distributed-print-flat-plans needs a plan";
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
    KernelCostQuery query(*setup);

    bool ok = true;
    for (DistributedKernelOp unit : units)
      ok &= succeeded(printPlan(unit, *parsed, query));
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

  LogicalResult printPlan(DistributedKernelOp kernel, const FlatPlan &parsed,
                          KernelCostQuery &query) {
    FailureOr<KernelReading> reading = meshFromKernel(kernel);
    if (failed(reading))
      return failure();
    Operation *op = &kernel.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
    if (failed(contract))
      return failure();
    FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, *contract);
    if (failed(unit))
      return failure();
    FailureOr<PlacedFlatPlan> placed = materializeFlatPlan(*unit, parsed);
    if (failed(placed))
      return failure();
    FailureOr<lns::FlatPlanPrice> price = lns::priceFlatPlan(query, *placed);
    if (failed(price))
      return failure();

    InFlightDiagnostic remark = kernel.emitRemark();
    remark << "flat plan: runs " << parsed.runs.size() << " cost "
           << formatLatency(price->total);
    remark << "\n  mask digits ["
           << llvm::join(llvm::map_range(unit->maskDigits,
                                         [](size_t digit) {
                                           return std::to_string(digit);
                                         }),
                         " ")
           << "] in " << formatLayout(unit->lin) << " out "
           << formatLayout(unit->lout);
    remark << "\n  enter " << formatLayout(unit->lin) << " -> "
           << formatLayout(parsed.runs.front().layout) << " cost "
           << formatLatency(price->enter);
    for (auto [index, run] : llvm::enumerate(parsed.runs)) {
      remark << "\n  run " << index << " to " << formatPoint(run.end) << " at "
             << formatLayout(run.layout) << " cost "
             << formatLatency(price->runs[index]);
      if (index + 1 < parsed.runs.size())
        remark << "\n  change " << formatLayout(run.layout) << " -> "
               << formatLayout(parsed.runs[index + 1].layout) << " cost "
               << formatLatency(price->changes[index]);
    }
    remark << "\n  leave " << formatLayout(parsed.runs.back().layout) << " -> "
           << formatLayout(unit->lout) << " cost "
           << formatLatency(price->leave);
    remark << "\n  derivation " << placed->materialized.derivationText;
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
