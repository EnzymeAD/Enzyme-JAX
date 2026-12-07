#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkPricing.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsAssignment.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsChunks.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsWalk.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SectionSchedule.h"

#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <variant>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTPLANDIGITSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

template <typename Range>
std::string formatList(Range &&values, StringRef separator = " ") {
  return llvm::join(
      llvm::map_range(values, [](auto value) { return std::to_string(value); }),
      separator);
}

struct PrintPlanDigitsPass
    : public impl::PrintPlanDigitsPassBase<PrintPlanDigitsPass> {
  using PrintPlanDigitsPassBase::PrintPlanDigitsPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (vectorWidth == 0) {
      moduleOp.emitError() << "vector-width must be positive";
      return signalPassFailure();
    }
    if (!std::isfinite(eventMemoryFactor) || eventMemoryFactor < 0) {
      moduleOp.emitError()
          << "event-memory-factor must be finite and non-negative, got "
          << general(eventMemoryFactor);
      return signalPassFailure();
    }
    std::optional<UnitPlans> source = parseUnitPlans(unitPlans);
    if (!source) {
      moduleOp.emitError() << "unknown unit-plans '" << unitPlans
                           << "' (known: fixed, sparse)";
      return signalPassFailure();
    }
    if (!lns::parseGainLinks(gainLinks)) {
      moduleOp.emitError() << "unknown gain-links '" << gainLinks
                           << "' (known: median, hinted, optimistic, random)";
      return signalPassFailure();
    }
    if (!chunkPrices.empty() && !events) {
      moduleOp.emitError() << "chunk-prices needs events";
      return signalPassFailure();
    }
    if (chunkOverlap != "emit" && chunkOverlap != "backend") {
      moduleOp.emitError() << "unknown chunk-overlap '" << chunkOverlap
                           << "' (known: emit, backend)";
      return signalPassFailure();
    }
    if (!lns::parseSplitJoinCharge(chunkSplitJoin)) {
      moduleOp.emitError() << "unknown chunk-split-join '" << chunkSplitJoin
                           << "' (known: free, pass)";
      return signalPassFailure();
    }
    // Reads only the function bodies, so it does not need the digit program.
    if (schedule && failed(printSchedule()))
      return signalPassFailure();
    FailureOr<lns::DigitProgram> program = lns::DigitProgram::build(moduleOp);
    if (failed(program))
      return signalPassFailure();
    printProgram(*program);
    if (machine)
      printMachine(*program);
    if (order && failed(printOrder()))
      return signalPassFailure();

    if (!hungarian.empty() && failed(printHungarian()))
      return signalPassFailure();

    if (leaf && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "leaf needs a plan and a binding";
      return signalPassFailure();
    }
    if (events && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "events needs a plan and a binding";
      return signalPassFailure();
    }
    if (rollout && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "rollout needs a plan and a binding";
      return signalPassFailure();
    }
    if (chunks && !rollout) {
      moduleOp.emitError() << "chunks needs rollout";
      return signalPassFailure();
    }
    if (scheduleRollout && !rollout) {
      moduleOp.emitError() << "schedule-rollout needs rollout";
      return signalPassFailure();
    }
    if (scheduleWrite && !scheduleRollout) {
      moduleOp.emitError() << "schedule-write needs schedule-rollout";
      return signalPassFailure();
    }
    // Runs are planned on list order and written as their items stand.
    if (scheduleWrite && chunksWrite) {
      moduleOp.emitError() << "schedule-write and chunks-write can't be "
                              "combined";
      return signalPassFailure();
    }
    if (chunksJudge && !chunks) {
      moduleOp.emitError() << "chunks-judge needs chunks";
      return signalPassFailure();
    }
    if (chunksWrite && !chunks) {
      moduleOp.emitError() << "chunks-write needs chunks";
      return signalPassFailure();
    }
    if (heuristics && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "heuristics needs a plan and a binding";
      return signalPassFailure();
    }
    if (fixes && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "fixes needs a plan and a binding";
      return signalPassFailure();
    }
    if (gains && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "gains needs a plan and a binding";
      return signalPassFailure();
    }
    if (!repair.empty() && repair != "greedy" && repair != "regret" &&
        repair != "pressure") {
      moduleOp.emitError() << "unknown repair '" << repair
                           << "' (known: greedy, regret, pressure)";
      return signalPassFailure();
    }
    if (!repair.empty() && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "repair needs a plan and a binding";
      return signalPassFailure();
    }
    if (partKeys && (plan.empty() || binding.empty())) {
      moduleOp.emitError() << "part-keys needs a plan and a binding";
      return signalPassFailure();
    }
    if (moves && plan.empty()) {
      moduleOp.emitError() << "moves needs a plan";
      return signalPassFailure();
    }
    if (memory && plan.empty()) {
      moduleOp.emitError() << "memory needs a plan";
      return signalPassFailure();
    }
    if (memoryCheck && !memory) {
      moduleOp.emitError() << "memory-check needs memory";
      return signalPassFailure();
    }
    if (relieve && !memory) {
      moduleOp.emitError() << "relieve needs memory";
      return signalPassFailure();
    }
    if (!(memoryMargin >= 0 && memoryMargin < 1)) {
      moduleOp.emitError() << "memory-margin must be in [0, 1), got "
                           << general(memoryMargin);
      return signalPassFailure();
    }
    if (plan.empty() && !binding.empty()) {
      moduleOp.emitError() << "binding needs a plan";
      return signalPassFailure();
    }
    if (unboundEvents && (plan.empty() || !binding.empty())) {
      moduleOp.emitError() << "unbound-events needs a plan and no binding";
      return signalPassFailure();
    }
    if (assignment && (plan.empty() || !binding.empty())) {
      moduleOp.emitError() << "assignment needs a plan and no binding";
      return signalPassFailure();
    }
    if (plan.empty()) {
      if (walk && failed(printWalk(*program, lns::Plan{}, std::nullopt)))
        return signalPassFailure();
      return;
    }
    FailureOr<lns::Plan> parsedPlan = parsePlan(*program);
    if (failed(parsedPlan))
      return signalPassFailure();
    std::optional<lns::Binding> parsedBinding;
    if (!binding.empty()) {
      FailureOr<lns::Binding> found = parseBinding(*program, *parsedPlan);
      if (failed(found))
        return signalPassFailure();
      parsedBinding = std::move(*found);
    }
    printPlan(*program, *parsedPlan, parsedBinding);
    if (moves) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "moves needs a legal plan";
        return signalPassFailure();
      }
      printMoves(*program, *parsedPlan);
    }
    if (partKeys) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "part-keys needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printPartKeys(*program, *parsedPlan, *parsedBinding)))
        return signalPassFailure();
    }
    if (walk) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "walk needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printWalk(*program, *parsedPlan, parsedBinding)))
        return signalPassFailure();
    }
    if (unboundEvents) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "unbound-events needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printUnboundEvents(*program, *parsedPlan)))
        return signalPassFailure();
    }
    if (assignment) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "assignment needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printAssignment(*program, *parsedPlan)))
        return signalPassFailure();
    }
    if (fixes) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "fixes needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printFixes(*program, *parsedPlan, *parsedBinding)))
        return signalPassFailure();
    }
    if (memory) {
      if (lns::legality(*program, *parsedPlan)) {
        moduleOp.emitError() << "memory needs a legal plan";
        return signalPassFailure();
      }
      if (failed(printMemory(*program, *parsedPlan, parsedBinding)))
        return signalPassFailure();
    }
    bool estimates = gains || !repair.empty();
    if (!leaf && !events && !rollout && !heuristics && !estimates)
      return;
    if (lns::legality(*program, *parsedPlan)) {
      moduleOp.emitError() << (leaf         ? "leaf"
                               : events     ? "events"
                               : rollout    ? "rollout"
                               : heuristics ? "heuristics"
                               : gains      ? "gains"
                                            : "repair")
                           << " needs a legal plan";
      return signalPassFailure();
    }
    FailureOr<PricedLeaf> priced =
        priceLeaf(*program, *parsedPlan, *parsedBinding);
    if (failed(priced))
      return signalPassFailure();
    if (leaf && failed(printLeaf(*priced)))
      return signalPassFailure();
    if (!events && !rollout && !heuristics && !estimates)
      return;
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return signalPassFailure();
    lns::Machine built = lns::Machine::build(*findUniquePhysicalMesh(moduleOp),
                                             *program, machineOptions());
    lns::EventList list = lns::boundEvents(*order, priced->parts, built);
    if (events) {
      lns::PartCarries carries(priced->parts, *program,
                               lns::ChunkRunOptions().maxChunks);
      lns::assignCarries(list, *order, priced->parts, carries);
      printEvents(built, list, priced->parts);
      if (!chunkPrices.empty() &&
          failed(printChunkPrices(list, *order, *priced, *program)))
        return signalPassFailure();
    }
    if (!rollout && !heuristics && !estimates)
      return;
    FailureOr<lns::CostRecord> record =
        lns::rollout(list, built, [&] { return moduleOp.emitError(); });
    if (failed(record))
      return signalPassFailure();
    // The record's overflow, as the plan search sets it.
    if (rollout && built.capacity && !record->infeasible) {
      FailureOr<lns::MemoryAccount> account = lns::MemoryAccount::build(
          moduleOp, *order, *program, lns::stepAxes(*order, *program));
      if (failed(account))
        return signalPassFailure();
      record->overflow =
          lns::memoryOverflow(account->held(*parsedPlan), *built.capacity);
    }
    if (rollout)
      printRollout(*program, *order, *parsedPlan, *parsedBinding, built, list,
                   *record, priced->parts);
    std::vector<BodyOrder> bodyWrites;
    if (scheduleRollout &&
        failed(printSchedule(*program, *order, *parsedPlan, built, list,
                             *record, bodyWrites)))
      return signalPassFailure();
    std::vector<ChunkWrite> writes;
    if (chunks &&
        failed(printChunks(*program, *order, *parsedPlan, built, list, *record,
                           *priced, /*carriesAssigned=*/events, writes)))
      return signalPassFailure();
    // The decisions and runs are written once every report has read the
    // program as given, and only when every report succeeded.
    auto writeChunks = [&] {
      for (const BodyOrder &body : bodyWrites)
        if (failed(applyBodyOrder(body, /*tag=*/true)))
          return signalPassFailure();
      if (!chunksWrite)
        return;
      OpPassManager applyPm(ModuleOp::getOperationName());
      applyPm.addPass(createApplyDecisionsInPlacePass(
          priced->decisions, priced->factors, std::move(writes),
          lns::ChunkRunOptions().maxChunks));
      if (failed(runPipeline(applyPm, moduleOp)))
        signalPassFailure();
    };
    if (heuristics &&
        failed(printHeuristics(*program, *order, *parsedPlan, *parsedBinding,
                               built, list, *record)))
      return signalPassFailure();
    if (!estimates)
      return writeChunks();
    FailureOr<std::unique_ptr<EstimateSetup>> setup = buildEstimateSetup(
        *program, *order, *parsedPlan, *parsedBinding, built, list, *record);
    if (failed(setup))
      return signalPassFailure();
    if (gains && failed(printGains(**setup, *parsedPlan, *parsedBinding,
                                   record->infeasible.has_value())))
      return signalPassFailure();
    if (repair == "pressure") {
      if (failed(printPressureRepair(**setup, *program, *order, built,
                                     *parsedPlan)))
        return signalPassFailure();
    } else if (!repair.empty() && failed(printRepair(**setup)))
      return signalPassFailure();
    writeChunks();
  }

  // A bound plan written as the factors of each logical axis and priced as a
  // search leaf.
  struct PricedLeaf {
    // Alive for as long as the decisions that read them.
    std::shared_ptr<lns::LeafFactors> factors;
    AxisDecisions decisions;
    std::unique_ptr<KernelCostQuery> query;
    LeafParts parts;
    // The link parameters `parts`' edges were priced at
    // (PreparedProgram::meshParams); set once they are.
    std::optional<MeshCostParams> edgeParams;
  };

  // The plan source every print prices units from (unit-plans).
  UnitPlans unitPlanSource() const { return *parseUnitPlans(unitPlans); }

  // The query at the mesh's own links that prices units from `units`:
  // - UnitPlans::Fixed, by their fixed plans;
  // - UnitPlans::Sparse, by first answers in solve mode, each price checked
  //   afresh from its plan text (check-unit-prices).
  // A non-empty `dumpTo` writes each kernel module it lowers there.
  static std::unique_ptr<KernelCostQuery>
  buildQuery(const PreparedProgram &prepared, UnitPlans units,
             StringRef dumpTo = "") {
    if (units == UnitPlans::Sparse)
      return std::make_unique<KernelCostQuery>(prepared.setup, dumpTo,
                                               UnitPlans::Sparse,
                                               /*checkUnitPrices=*/true);
    return std::make_unique<KernelCostQuery>(prepared.setup, dumpTo);
  }

  // With `atMedianLink`, edges and units' relayout terms are priced with every
  // physical axis at the median link, as an unbound list's parts are.
  FailureOr<PricedLeaf> priceLeaf(const lns::DigitProgram &program,
                                  const lns::Plan &given,
                                  llvm::ArrayRef<unsigned> givenBinding,
                                  bool atMedianLink = false) {
    ModuleOp moduleOp = getOperation();
    PricedLeaf priced;
    priced.factors = std::make_shared<lns::LeafFactors>(moduleOp, program);
    priced.decisions =
        lns::leafBindingsOf(program, given, givenBinding, *priced.factors);
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    if (atMedianLink) {
      *prepared = lns::preparedAtMedianLink(std::move(*prepared));
      priced.query = std::make_unique<KernelCostQuery>(
          prepared->setup, prepared->meshParams, dumpKernelModulesTo,
          unitPlanSource());
    } else {
      priced.query =
          buildQuery(*prepared, unitPlanSource(), dumpKernelModulesTo);
    }
    LeafBindings view = lns::leafBindingsView(priced.decisions);
    FailureOr<LeafParts> parts =
        leafParts(*prepared, *priced.query, leafResolver(view));
    if (failed(parts))
      return failure();
    // A failed price check is a fault of the pricing, not a unit the plan
    // can't hold, so it fails the pass rather than reading as infeasible.
    if (const std::optional<std::string> &failure =
            priced.query->checkFailure())
      return moduleOp.emitError()
             << "a unit's price check failed: " << *failure;
    priced.parts = std::move(*parts);
    priced.edgeParams = prepared->meshParams;
    return std::move(priced);
  }

  // Remarks the bound plan's factors and cost, then checks its parts against
  // those read from a clone with the plan applied and its units manifested, as
  // distributed-search-strategies' check-parts does for a search leaf.
  LogicalResult printLeaf(const PricedLeaf &priced) {
    ModuleOp moduleOp = getOperation();
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "leaf";
    for (auto [index, entry] : llvm::enumerate(priced.decisions)) {
      remark << "\n  logical axis " << index << ": ["
             << llvm::join(llvm::map_range(entry.second,
                                           [&](Value factor) {
                                             return formatFactor(
                                                 *priced.factors, factor);
                                           }),
                           ", ")
             << "]";
    }
    LeafCost cost = sumLeafCost(priced.parts);
    if (cost.unpriceable.empty())
      remark << "\n  cost: kernels " << scientific(cost.kernels)
             << " collectives " << scientific(cost.collectives);
    else
      remark << "\n  unpriceable: " << cost.unpriceable;
    remark.report();

    // The units are manifested from the plan source they were priced from.
    OwningOpRef<ModuleOp> bound = cloneAndBindDecisions(
        moduleOp, priced.decisions, priced.factors,
        /*disableVerifier=*/false, UnitLoweringOptions{unitPlans},
        /*manifestUnits=*/true);
    if (!bound)
      return moduleOp.emitError()
             << "applying the plan to a clone or manifesting its units failed";
    FailureOr<PreparedProgram> boundProgram = PreparedProgram::build(*bound);
    if (failed(boundProgram))
      return failure();
    FailureOr<LeafParts> boundParts =
        leafParts(*boundProgram, *priced.query, readSlotFactors);
    if (failed(boundParts))
      return failure();
    SmallVector<std::string> mismatches =
        describePartsMismatch(priced.parts, *boundParts);
    if (!mismatches.empty())
      return moduleOp.emitError() << "leaf parts differ from the applied IR: "
                                  << llvm::join(mismatches, "; ");
    moduleOp.emitRemark() << "leaf parts match the applied IR";
    return success();
  }

  // Whether `time`, of `list`'s events, agrees with the sum of parts `parts`
  // once the shared collectives' events (EventList::sharedSeconds), which the
  // parts count and the events don't, are added back: they differ by at most
  // half a nanosecond per communication event, since each step's
  // isolatedDuration rounds its transfer time to a nanosecond where
  // aloneSeconds does not, plus 1e-9 of the larger for summation. Kernel
  // latencies are not rounded.
  static bool agreeWithParts(const lns::EventList &list, double time,
                             double parts) {
    double commEvents =
        list.sharedEvents +
        llvm::count_if(list.events, [](const lns::Event &event) {
          return std::holds_alternative<lns::CommEvent>(event.body);
        });
    time += list.sharedSeconds;
    double tolerance =
        0.5 * commEvents + 1e-9 * std::max(std::abs(time), std::abs(parts));
    return std::abs(time - parts) <= tolerance;
  }

  // Remarks the events the bound plan forces, then checks that their times
  // alone add up to the leaf's sum of parts.
  void printEvents(const lns::Machine &built, const lns::EventList &list,
                   const LeafParts &pricedParts) {
    ModuleOp moduleOp = getOperation();
    if (list.infeasible) {
      moduleOp.emitRemark() << "events infeasible: " << *list.infeasible;
      return;
    }

    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "events";
    double alone = 0;
    for (auto [index, event] : llvm::enumerate(list.events)) {
      alone += lns::aloneSeconds(built, event);
      remark << "\n  event " << index << ": " << formatEvent(event)
             << " carries [" << formatCarries(event.carries) << "]";
    }
    double parts = sumLeafCost(pricedParts).total();
    remark << "\n  events alone " << formatDouble("%.6g", alone) << " ns, ";
    if (list.sharedEvents)
      remark << list.sharedEvents << " shared events "
             << formatDouble("%.6g", list.sharedSeconds) << " ns, ";
    remark << "sum of parts " << formatDouble("%.6g", parts) << " ns";
    remark.report();

    if (agreeWithParts(list, alone, parts))
      moduleOp.emitRemark() << "events match the sum of parts";
    else
      moduleOp.emitWarning()
          << "events alone take " << formatDouble("%.17g", alone)
          << " ns but the parts sum to " << formatDouble("%.17g", parts)
          << " ns";
  }

  // An event's carried digits (lns::describeCarriedDigit).
  static std::string formatCarries(ArrayRef<lns::CarriedDigit> carries) {
    return llvm::join(llvm::map_range(carries, lns::describeCarriedDigit), " ");
  }

  // A digit's name as `carries` prints it, consumed from the front of
  // `text`, or none when it doesn't start with one.
  static std::optional<lns::DigitName> parseDigitName(StringRef &text) {
    lns::DigitName name{{lns::ChunkClass::Kind::LogicalAxis, 0}, 1};
    if (text.consume_front("s")) {
      if (text.consumeInteger(10, name.cls.step))
        return std::nullopt;
      if (text.consume_front(".d")) {
        name.cls.kind = lns::ChunkClass::Kind::UnitTensor;
        if (text.consumeInteger(10, name.cls.index))
          return std::nullopt;
        return name;
      }
      name.cls.kind = lns::ChunkClass::Kind::UnitBoundary;
      if (!text.consume_front(".b") ||
          text.consumeInteger(10, name.cls.index) || !text.consume_front(".") ||
          text.consumeInteger(10, name.cls.dimension) ||
          !text.consume_front("@") || text.consumeInteger(10, name.stride))
        return std::nullopt;
      return name;
    }
    if (text.consumeInteger(10, name.cls.index) || !text.consume_front("@") ||
        text.consumeInteger(10, name.stride))
      return std::nullopt;
    return name;
  }

  // `text`, a digit as `carries` prints it, or none when it isn't one.
  static std::optional<lns::CarriedDigit> parseCarriedDigit(StringRef text) {
    std::optional<lns::DigitName> read = parseDigitName(text);
    if (!read)
      return std::nullopt;
    std::optional<lns::DigitName> written = read;
    if (text.consume_front(">") && !(written = parseDigitName(text)))
      return std::nullopt;
    uint64_t extent;
    if (!text.consume_front("x") || text.consumeInteger(10, extent) ||
        !text.empty())
      return std::nullopt;
    return lns::CarriedDigit{*read, *written, extent};
  }

  // The (event, digit) pairs `chunk-prices` asks for among `list`'s events:
  // every carried digit of every event for `all`. Fails, with an error, on a
  // malformed entry or an event index out of range.
  FailureOr<SmallVector<std::pair<unsigned, lns::CarriedDigit>>>
  parseChunkRequests(const lns::EventList &list) {
    ModuleOp moduleOp = getOperation();
    SmallVector<std::pair<unsigned, lns::CarriedDigit>> requests;
    if (chunkPrices == "all") {
      for (auto [index, event] : llvm::enumerate(list.events))
        for (const lns::CarriedDigit &digit : event.carries)
          requests.push_back({(unsigned)index, digit});
      return requests;
    }
    SmallVector<StringRef> entries;
    StringRef(chunkPrices).split(entries, ',');
    for (StringRef entry : entries) {
      auto [eventText, digitText] = entry.split(':');
      unsigned event;
      std::optional<lns::CarriedDigit> digit =
          parseCarriedDigit(digitText.trim());
      if (eventText.trim().getAsInteger(10, event) || !digit)
        return moduleOp.emitError()
               << "chunk-prices entry '" << entry
               << "' is not `<event>:<digit>` with the digit as `carries` "
                  "prints it";
      if (event >= list.events.size())
        return moduleOp.emitError() << "chunk-prices names event " << event
                                    << " of " << list.events.size();
      requests.push_back({event, *digit});
    }
    return requests;
  }

  // Remarks one chunk's price at the largest count each requested digit
  // allows, then the chords chunk runs are planned at, and the chunk-price
  // study's counters. Fails, with an error, where perChunk does.
  LogicalResult printChunkPrices(const lns::EventList &list,
                                 const lns::ProgramOrder &order,
                                 PricedLeaf &priced,
                                 const lns::DigitProgram &program) {
    // printEvents reported why the plan has no events, so there is nothing to
    // ask about.
    if (list.infeasible)
      return success();
    FailureOr<SmallVector<std::pair<unsigned, lns::CarriedDigit>>> requests =
        parseChunkRequests(list);
    if (failed(requests))
      return failure();
    unsigned maxChunks = lns::ChunkRunOptions().maxChunks;
    bool backendStreams = chunkOverlap == "backend";
    LeafBindings view = lns::leafBindingsView(priced.decisions);
    lns::ChunkPricer pricer(*priced.query, order, priced.parts, program,
                            leafResolver(view), *priced.edgeParams, maxChunks);
    lns::ChunkCounters counters;
    // This pass is itself a debug log, so it keeps the study as a logged
    // search does.
    lns::ChunkStudy study;
    // One cache for both remarks, so each unit is laid out once.
    lns::ChunkPriceCache cache(counters, &study);
    auto partKey = [&](unsigned event) {
      return lns::PartKey{list.events[event].step};
    };
    // Built in full before the remark is emitted, so a failing perChunk's
    // error isn't reported inside it.
    std::string lines;
    llvm::raw_string_ostream os(lines);
    for (auto [index, digit] : *requests) {
      const lns::Event &event = list.events[index];
      if (!llvm::is_contained(event.carries, digit))
        return lns::emitNotCarried(order.steps[event.step].op, digit,
                                   event.carries);
      SmallVector<unsigned> counts = lns::allowedChunkCounts(digit, maxChunks);
      os << "\n  event " << index << " " << lns::describeCarriedDigit(digit)
         << ": ";
      bool isKernel = std::holds_alternative<lns::KernelEvent>(event.body);
      if (counts.empty()) {
        os << (isKernel ? "kernel" : "collective") << " no count";
        continue;
      }
      unsigned largest = counts.back();
      if (isKernel && backendStreams) {
        os << "kernel K " << largest << " not queried";
        continue;
      }
      const UnitLayout *layout = nullptr;
      if (pricer.readsUnitLayout(event))
        layout = &cache.layout(partKey(index),
                               [&] { return pricer.layOutUnit(event); });
      FailureOr<lns::ChunkPrice> price =
          pricer.perChunk(event, digit, largest, layout);
      if (failed(price))
        return failure();
      if (const auto *kernel = std::get_if<lns::KernelChunkPrice>(&*price)) {
        os << "kernel K " << kernel->count;
        if (kernel->refusedAtCount)
          os << " refused at K: " << kernel->queried.rejection;
        else if (!kernel->queried.latency)
          os << " query rejected: " << kernel->queried.rejection;
        else
          os << " query " << formatDouble("%.6g", *kernel->queried.latency);
        continue;
      }
      const auto &collective = std::get<lns::CollectiveChunkPrice>(*price);
      auto [wholeLatency, wholeSteps] =
          wholeCollective(priced.parts, order.steps[event.step].op, event.term);
      os << "collective K " << largest << " chunk "
         << formatDouble("%.6g", collective.latency) << " ns ["
         << formatSteps(*collective.steps) << "] whole "
         << formatDouble("%.6g", wholeLatency) << " ns ["
         << formatSteps(*wholeSteps) << "]";
    }
    getOperation().emitRemark() << "chunk prices" << lines;
    return printChunkChords(list, *requests, pricer, cache, partKey);
  }

  // Remarks the chord each requested kernel event's chunks are planned at
  // (lns::PricedChunkPrices): c1, c_K at the largest count K the digit allows
  // under the default max-chunks, the chord's width, and c(k) at each count
  // allowed. Under `chunk-overlap=backend` c_K is the whole's share. Then the
  // study's counters over the chords' queries, through `cache`, whose part
  // keys are `partKey`'s.
  LogicalResult
  printChunkChords(const lns::EventList &list,
                   ArrayRef<std::pair<unsigned, lns::CarriedDigit>> requests,
                   lns::ChunkPricer &pricer, lns::ChunkPriceCache &cache,
                   function_ref<lns::PartKey(unsigned)> partKey) {
    lns::ChunkCounters &counters = cache.getCounters();
    lns::ChunkStudy *study = cache.getStudy();
    lns::SingleRungLine queried(
        list, cache, [&]() -> lns::ChunkPricer * { return &pricer; },
        [&](unsigned event) { return partKey(event); });
    lns::WholeShareLine share(list);
    lns::ChunkLine &line = chunkOverlap == "backend"
                               ? static_cast<lns::ChunkLine &>(share)
                               : queried;
    lns::PricedChunkPrices prices(list, line, /*outputBytes=*/{});
    unsigned maxChunks = lns::ChunkRunOptions().maxChunks;
    std::string lines;
    llvm::raw_string_ostream os(lines);
    for (auto [index, digit] : requests) {
      if (!std::holds_alternative<lns::KernelEvent>(list.events[index].body))
        continue;
      SmallVector<unsigned> counts = lns::allowedChunkCounts(digit, maxChunks);
      if (counts.empty())
        continue;
      unsigned largest = counts.back();
      double whole = prices.whole(index);
      os << "\n  event " << index << " " << lns::describeCarriedDigit(digit)
         << ": c1 " << formatDouble("%.6g", whole) << " K " << largest;
      std::optional<double> atLargest =
          prices.largestChunk(index, digit, largest);
      if (!atLargest) {
        os << " unpriced";
        continue;
      }
      os << " cK " << formatDouble("%.6g", *atLargest) << " w ";
      if (whole > 0)
        os << formatDouble("%.6g", lns::chordWidth(whole, *atLargest, largest));
      else
        os << "none";
      for (unsigned k : counts)
        os << " c(" << k << ") "
           << formatDouble("%.6g",
                           lns::chordPrice(whole, *atLargest, largest, k));
    }
    if (queried.queryFailedWithError())
      return failure();
    getOperation().emitRemark() << "chunk chords" << lines;
    std::string counts;
    llvm::raw_string_ostream countsStream(counts);
    for (auto [legal, pairs] : study->legalCounts)
      countsStream << " " << legal << ":" << pairs;
    getOperation().emitRemark()
        << "chunk study pairs " << study->pairs << " legal counts ["
        << StringRef(counts).ltrim() << "] cached " << study->cachedModules
        << " widths " << study->widths.size() << " negative "
        << study->negativeWidths << " refused at K " << study->refusedAtCount
        << " layouts " << counters.unitLayouts;
    return success();
  }

  // The price and plan steps of the collective of `op`: an edge's part, or
  // the relayout term `term` of the unit kernel `op`.
  static std::pair<double, std::shared_ptr<const std::vector<PrimitiveStep>>>
  wholeCollective(const LeafParts &parts, Operation *op,
                  std::optional<unsigned> term) {
    if (term) {
      const KernelPart &part =
          *llvm::find_if(parts.kernels, [&](const KernelPart &kernel) {
            return kernel.kernel == op;
          });
      const CostCache::UnitEntry::Term &entry = part.cost.unit->terms[*term];
      return {entry.latency, entry.steps};
    }
    const CollectivePart &part = *llvm::find_if(
        parts.collectives, [&](const CollectivePart &collective) {
          return collective.collective == op;
        });
    return {(double)*part.cost, part.steps};
  }

  // A collective's plan steps, each `<kind> in <bytes> out <bytes> <ns> ns`.
  static std::string formatSteps(ArrayRef<PrimitiveStep> steps) {
    return llvm::join(
        llvm::map_range(steps,
                        [](const PrimitiveStep &step) {
                          return std::string(toString(step.kind)) + " in " +
                                 std::to_string(step.payloadIn) + " out " +
                                 std::to_string(step.payloadOut) + " " +
                                 std::to_string(step.isolatedDuration()) +
                                 " ns";
                        }),
        "; ");
  }

  // An `events` line after its `event <i>: ` prefix.
  static std::string formatEvent(const lns::Event &event) {
    std::string text;
    llvm::raw_string_ostream os(text);
    std::string term = event.term ? " term " + std::to_string(*event.term) : "";
    if (event.piece)
      term += " piece " + std::to_string(*event.piece);
    if (const auto *kernel = std::get_if<lns::KernelEvent>(&event.body)) {
      os << "kernel step " << event.step << term << " seconds "
         << formatDouble("%.6g", kernel->seconds) << " bytes "
         << general(kernel->touchedBytes) << " inputs ["
         << formatList(kernel->inputs) << "]";
      return text;
    }
    const auto &comm = std::get<lns::CommEvent>(event.body);
    SmallVector<std::string> volumes;
    for (auto [axis, volume] : llvm::enumerate(comm.volume))
      if (volume != 0)
        volumes.push_back(std::to_string(axis) + ":" + general(volume));
    os << toString(comm.kind) << " step " << event.step << term << " chain "
       << comm.chainIndex << " latency " << comm.latency << " ns volume ["
       << llvm::join(volumes, " ") << "] digits ["
       << formatList(comm.meshDigits) << "] after "
       << (comm.supplier ? std::to_string(*comm.supplier) : "input");
    return text;
  }

  // Remarks `given`'s unbound events: its parts read under its first-fit
  // binding at the median link, and each communication event's shares.
  LogicalResult printUnboundEvents(const lns::DigitProgram &program,
                                   const lns::Plan &given) {
    ModuleOp moduleOp = getOperation();
    lns::Binding firstFit = lns::firstFitBinding(program, given);
    FailureOr<PricedLeaf> priced =
        priceLeaf(program, given, firstFit, /*atMedianLink=*/true);
    if (failed(priced))
      return failure();
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return failure();
    lns::Machine built = lns::Machine::build(*findUniquePhysicalMesh(moduleOp),
                                             program, machineOptions());
    lns::UnboundEvents unbound =
        lns::unboundEvents(*order, priced->parts, built, given, firstFit);
    if (unbound.events.infeasible) {
      moduleOp.emitRemark()
          << "unbound events infeasible: " << *unbound.events.infeasible;
      return success();
    }

    lns::Link median = built.medianLink();
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "unbound events binding [" << formatList(unbound.binding)
           << "] median link: bandwidth " << general(median.bandwidth)
           << " B/ns round latency "
           << general(std::llround(median.roundLatency)) << " ns";
    for (auto [index, event] : llvm::enumerate(unbound.events.events)) {
      remark << "\n  event " << index << ": " << formatEvent(event);
      if (!std::holds_alternative<lns::CommEvent>(event.body))
        continue;
      remark << "\n    shares [";
      llvm::interleave(
          unbound.shares[index], remark,
          [&](const lns::GroupShare &share) {
            remark << share.group << ": " << general(share.rounds) << " rounds "
                   << general(share.bytes) << " B";
          },
          " ");
      remark << "]";
    }
    return success();
  }

  // Remarks the column lns::hungarian gives each row of the `hungarian`
  // option's matrix and the total cost, after checking the matrix is one the
  // solver takes.
  LogicalResult printHungarian() {
    ModuleOp moduleOp = getOperation();
    SmallVector<StringRef> rowTexts;
    StringRef(hungarian).split(rowTexts, ';');
    if (llvm::all_of(rowTexts,
                     [](StringRef text) { return text.trim().empty(); }))
      return moduleOp.emitError() << "hungarian's matrix is empty";
    SmallVector<double> cost;
    size_t columns = 0;
    for (auto [row, rowText] : llvm::enumerate(rowTexts)) {
      SmallVector<StringRef> entries;
      rowText.split(entries, ',');
      if (row == 0)
        columns = entries.size();
      else if (entries.size() != columns)
        return moduleOp.emitError()
               << "hungarian's row " << row << " has " << entries.size()
               << " entries, row 0 has " << columns;
      for (StringRef entry : entries) {
        double value;
        if (entry.trim().getAsDouble(value) || !std::isfinite(value))
          return moduleOp.emitError() << "hungarian's entry '" << entry.trim()
                                      << "' is not a finite number";
        cost.push_back(value);
      }
    }
    size_t rows = rowTexts.size();
    if (rows > columns)
      return moduleOp.emitError()
             << "hungarian's matrix has " << rows << " rows, more than its "
             << columns << " columns";

    SmallVector<unsigned> assigned = lns::hungarian(cost, rows, columns);
    double total = 0;
    for (auto [row, column] : llvm::enumerate(assigned))
      total += cost[row * columns + column];
    moduleOp.emitRemark() << "hungarian [" << formatList(assigned) << "] total "
                          << general(total);
    return success();
  }

  // Remarks the key of each kernel's core in the plan search's part cache at
  // `given` bound by `bound`.
  LogicalResult printPartKeys(const lns::DigitProgram &program,
                              const lns::Plan &given,
                              const lns::Binding &bound) {
    ModuleOp moduleOp = getOperation();
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return failure();
    lns::OpAxes axes = lns::OpAxes::build(*prepared, *order, program);
    KernelCostQuery query(prepared->setup);
    lns::PartCache cache(*prepared, query, program, axes,
                         lns::PartCacheMode::On);
    lns::Placement placement = lns::placementOf(program, given, bound);
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "part keys";
    for (size_t index : llvm::seq(prepared->kernels.size()))
      remark << "\n  kernel " << index << ": "
             << (axes.kernelKeys[index] == lns::OpAxes::KeyKind::Ordinary
                     ? "ordinary"
                     : "positional")
             << " axes [" << formatList(axes.kernels[index]) << "] key ["
             << formatList(cache.kernelCoreKey(index, placement)) << "]";
    return success();
  }

  // Remarks `given`'s assignment (lns::assign, never skipping alike links):
  // its parts read at the median link through a part cache in off mode, and,
  // when solved, each group's charges on its prime's mesh digits.
  LogicalResult printAssignment(const lns::DigitProgram &program,
                                const lns::Plan &given) {
    ModuleOp moduleOp = getOperation();
    lns::LeafFactors factors(moduleOp, program);
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    PreparedProgram median = lns::preparedAtMedianLink(std::move(*prepared));
    KernelCostQuery query(median.setup, median.meshParams, "",
                          unitPlanSource());
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return failure();
    lns::Machine built = lns::Machine::build(*findUniquePhysicalMesh(moduleOp),
                                             program, machineOptions());
    lns::OpAxes axes = lns::OpAxes::build(median, *order, program);
    lns::PartCache cache(median, query, program, axes, lns::PartCacheMode::Off);
    FailureOr<lns::Assignment> result =
        lns::assign(program, factors, *order, built, cache, given,
                    /*skipAlikeLinks=*/false);
    assert(succeeded(result) && "an off-mode part cache has no check failure");

    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "assignment ";
    switch (result->kind) {
    case lns::Assignment::Kind::Solved:
      remark << "solved";
      break;
    case lns::Assignment::Kind::Skipped:
      remark << "skipped";
      break;
    case lns::Assignment::Kind::Fallback:
      remark << "fallback: " << *result->fallbackReason;
      break;
    }
    remark << ", links "
           << (lns::linksDiffer(program, built, given) ? "differ" : "alike")
           << ", first-fit [" << formatList(result->firstFit) << "] binding ["
           << formatList(result->binding) << "]";
    for (auto [index, charges] : llvm::enumerate(result->charges)) {
      const lns::Group &group = given.groups[index];
      remark << "\n  group " << index << " " << group.prime << ":{"
             << formatList(group.axes, ",") << "}: [";
      bool first = true;
      for (auto [meshDigit, charge] : llvm::enumerate(charges)) {
        if (!std::isfinite(charge))
          continue;
        remark << (first ? "" : " ") << meshDigit << ": " << general(charge);
        first = false;
      }
      remark << "]";
    }
    return success();
  }

  // Remarks the time of the bound plan's rollout beside its sum of parts and
  // its critical-path model, when each kernel event ran and how its delay
  // splits by communication event and by owning digit, each exposed event with
  // its owners, and the rollout's critical path. Times print as whole
  // nanoseconds: a step's sub-nanosecond transfer time is below what the cost
  // model claims.
  void printRollout(const lns::DigitProgram &program,
                    const lns::ProgramOrder &order, const lns::Plan &given,
                    llvm::ArrayRef<unsigned> givenBinding,
                    const lns::Machine &built, const lns::EventList &list,
                    const lns::CostRecord &record,
                    const LeafParts &pricedParts) {
    ModuleOp moduleOp = getOperation();
    if (record.infeasible) {
      moduleOp.emitRemark() << "rollout infeasible: " << *record.infeasible;
      return;
    }
    auto nanoseconds = [](double value) { return std::llround(value); };
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "rollout time " << nanoseconds(record.time)
           << " ns, sum of parts "
           << nanoseconds(sumLeafCost(pricedParts).total()) << " ns";
    if (built.capacity)
      remark << ", overflow " << record.overflow;
    lns::ModelRecord model = lns::criticalPathModel(list, built);
    remark << "\n  model time " << nanoseconds(model.time) << " ns critical ["
           << formatList(model.critical) << "]";
    std::vector<llvm::SmallVector<lns::Owner>> owners = lns::eventOwners(
        list, order, lns::stepAxes(order, program), given, givenBinding, built);
    std::vector<lns::DelaysByOwner> delays = lns::delaysByOwner(record, owners);
    for (auto [op, byOwner] : llvm::zip_equal(record.ops, delays)) {
      const lns::Event &event = list.events[op.event];
      remark << "\n  op " << op.event << ": step " << event.step;
      if (event.term)
        remark << " term " << *event.term;
      if (event.piece)
        remark << " piece " << *event.piece;
      remark << " start " << nanoseconds(op.start) << " finish "
             << nanoseconds(op.finish) << " delay " << nanoseconds(op.delay)
             << " slices [";
      llvm::interleave(
          op.slices, remark,
          [&](const lns::Slice &slice) {
            remark << slice.activity << ": " << nanoseconds(slice.seconds);
          },
          " ");
      remark << "]";
      if (byOwner.empty())
        continue;
      remark << " delays [";
      llvm::interleave(
          byOwner, remark,
          [&](const auto &entry) {
            remark << entry.first.axis << "@" << entry.first.group << ":"
                   << nanoseconds(entry.second);
          },
          " ");
      remark << "]";
    }
    for (const lns::EventRecord &event : record.events) {
      if (nanoseconds(event.exposed) == 0)
        continue;
      remark << "\n  event " << event.event << ": start "
             << nanoseconds(event.start) << " finish "
             << nanoseconds(event.finish) << " exposed "
             << nanoseconds(event.exposed) << " owners [";
      llvm::interleave(
          owners[event.event], remark,
          [&](const lns::Owner &owner) {
            remark << owner.axis << "@" << owner.group << ":"
                   << formatDouble("%.2f", owner.fraction);
          },
          " ");
      remark << "]";
    }
    remark << "\n  rollout critical [" << formatList(record.criticalPath)
           << "]";
    remark.report();

    // Whether anything overlapped, as a property a test can check without
    // pinning a time: the events taken one after another give the sum of
    // parts.
    double parts = sumLeafCost(pricedParts).total();
    StringRef relation = agreeWithParts(list, record.time, parts) ? "matches"
                         : record.time < parts                    ? "is below"
                                                                  : "is above";
    moduleOp.emitRemark() << "rollout " << relation << " the sum of parts";
  }

  // Remarks the greedy schedule (lns::schedule) of `list`, the bound plan
  // `given`'s events, against `record`, their rollout in list order. Fails
  // where the memory account can't be built or a rollout fails.
  LogicalResult printSchedule(const lns::DigitProgram &program,
                              const lns::ProgramOrder &order,
                              const lns::Plan &given, const lns::Machine &built,
                              const lns::EventList &list,
                              const lns::CostRecord &record,
                              std::vector<BodyOrder> &bodyWrites) {
    ModuleOp moduleOp = getOperation();
    // printRollout reported why the plan doesn't run.
    if (record.infeasible)
      return success();
    lns::ScheduleGrouping grouping = lns::scheduleGrouping(order, list);
    FailureOr<lns::MemoryAccount> account = lns::MemoryAccount::build(
        moduleOp, order, program, lns::stepAxes(order, program));
    if (failed(account))
      return failure();
    lns::EventMemory memory = lns::eventMemory(*account, given, list);
    lns::ScheduleOptions options;
    options.window = scheduleWindow;
    options.fillThreshold = scheduleFillThreshold;
    options.feedbackPasses = scheduleFeedbackPasses;
    options.segments = grouping.segments;
    options.steps = grouping.steps;
    // As in the search, the memory budget binds only under a capacity.
    // heldPeak counts no bytes every point holds, so neither does the budget:
    // the account's least point stands in for those bytes, at least main's
    // arguments, so the budget errs low. Like heldPeak, it holds no kernel
    // buffers.
    SmallVector<double> pointHeld = account->held(given, /*withBuffers=*/false);
    if (built.capacity && !pointHeld.empty()) {
      options.tileBytes = memory.outputBytes;
      options.capacity =
          double(*built.capacity) - *llvm::min_element(pointHeld);
    }

    // The least CPU of a few runs, in microseconds: one run of the small
    // programs is too short to time alone.
    constexpr unsigned kTimingRuns = 5;
    auto leastMicroseconds = [&](auto &&work) {
      double least = std::numeric_limits<double>::infinity();
      for (unsigned run = 0; run < kTimingRuns; ++run) {
        auto begin = std::chrono::steady_clock::now();
        work();
        std::chrono::duration<double, std::micro> spent =
            std::chrono::steady_clock::now() - begin;
        least = std::min(least, spent.count());
      }
      return least;
    };
    lns::Schedule scheduled;
    double scheduleCpu = leastMicroseconds(
        [&] { scheduled = lns::schedule(list, built, options); });
    double rolloutCpu = leastMicroseconds([&] {
      (void)lns::rollout(list, built, [&] { return moduleOp.emitError(); });
    });
    lns::ScheduledList scheduledList = lns::scheduledList(list, scheduled);
    FailureOr<lns::CostRecord> timed = lns::rollout(
        scheduledList.events, built, [&] { return moduleOp.emitError(); });
    if (failed(timed))
      return failure();

    SmallVector<double> scheduledBytes;
    for (unsigned original : scheduledList.original)
      scheduledBytes.push_back(memory.outputBytes[original]);

    auto nanoseconds = [](double value) { return std::llround(value); };
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark
        << "schedule rollout " << nanoseconds(record.time) << " ns -> "
        << nanoseconds(timed->time) << " ns ("
        << llvm::formatv("{0:F2}", (timed->time / record.time - 1) * 100).str()
        << "%), model " << nanoseconds(lns::criticalPathModel(list, built).time)
        << " ns -> "
        << nanoseconds(lns::criticalPathModel(scheduledList.events, built).time)
        << " ns";
    SmallVector<std::string> passes;
    for (const lns::SchedulePass &pass : scheduled.passes) {
      double bitten = 0;
      for (auto [head, bite] : pass.bites)
        bitten += bite;
      passes.push_back(std::to_string(nanoseconds(pass.modelTime)) + " held " +
                       std::to_string(pass.holds.size()) + " biting " +
                       std::to_string(pass.bites.size()) + " bites " +
                       std::to_string(nanoseconds(bitten)));
    }
    remark << "\n  passes [" << llvm::join(passes, ", ") << "] chosen "
           << scheduled.chosen;
    lns::OrderMoves moves = lns::orderMoves(list, scheduled.order);
    remark << "\n  moved " << moves.moved << " of " << scheduled.order.size()
           << ", largest move " << moves.largestMove << ", pairs broken "
           << moves.pairsBroken << " of " << moves.pairs;
    remark << "\n  holds [";
    llvm::interleave(
        scheduled.holds, remark,
        [&](const lns::ScheduleHold &hold) {
          remark << hold.head << " after ";
          if (hold.issueAfter)
            remark << *hold.issueAfter;
          else
            remark << "supplier";
          remark << ": " << nanoseconds(hold.held);
        },
        " ");
    remark << "]";
    remark << "\n  held bytes peak list "
           << nanoseconds(lns::heldPeak(list, memory.outputBytes))
           << " scheduled "
           << nanoseconds(lns::heldPeak(scheduledList.events, scheduledBytes))
           << " account "
           << nanoseconds(pointHeld.empty() ? 0
                                            : *llvm::max_element(pointHeld));
    if (scheduleWrite)
      bodyWrites = lns::bodyOrders(order, list, scheduled);
    remark << "\n  cpu schedule " << llvm::formatv("{0:F1}", scheduleCpu).str()
           << " us rollout " << llvm::formatv("{0:F1}", rolloutCpu).str()
           << " us";
    return success();
  }

  // Remarks the chunk runs the plan search estimates the rollout `record` of
  // `list`, the bound plan `given`'s events, with (lns::estimateRollout), at
  // the search's default chunk options. Under chunks-write, sets `writes` to
  // the runs to write (lns::chunkWrites). Fails where a chunk query fails
  // with an error, or where the memory account can't be built.
  LogicalResult printChunks(const lns::DigitProgram &program,
                            const lns::ProgramOrder &order,
                            const lns::Plan &given, const lns::Machine &built,
                            lns::EventList &list, const lns::CostRecord &record,
                            PricedLeaf &priced, bool carriesAssigned,
                            std::vector<ChunkWrite> &writes) {
    ModuleOp moduleOp = getOperation();
    // printRollout reported why the plan doesn't run.
    if (record.infeasible)
      return success();
    if (built.overlap == lns::Overlap::None) {
      moduleOp.emitRemark() << "chunks: overlap none";
      return success();
    }
    lns::ChunkSearchOptions options;
    options.mode = lns::ChunkMode::Search;
    options.runs.splitJoin = *lns::parseSplitJoinCharge(chunkSplitJoin);
    if (!carriesAssigned) {
      lns::PartCarries carries(priced.parts, program, options.runs.maxChunks);
      lns::assignCarries(list, order, priced.parts, carries);
    }
    FailureOr<lns::MemoryAccount> account = lns::MemoryAccount::build(
        moduleOp, order, program, lns::stepAxes(order, program));
    if (failed(account))
      return failure();
    lns::EventMemory memory = lns::eventMemory(*account, given, list);

    LeafBindings view = lns::leafBindingsView(priced.decisions);
    lns::ChunkPricer pricer(*priced.query, order, priced.parts, program,
                            leafResolver(view), *priced.edgeParams,
                            options.runs.maxChunks);
    lns::ChunkCounters counters;
    lns::ChunkPriceCache cache(counters);
    lns::SingleRungLine queried(
        list, cache, [&]() -> lns::ChunkPricer * { return &pricer; },
        [&](unsigned event) { return lns::PartKey{list.events[event].step}; });
    lns::WholeShareLine share(list);
    lns::ChunkLine &line = built.overlap == lns::Overlap::Backend
                               ? static_cast<lns::ChunkLine &>(share)
                               : queried;
    lns::ChunkedRollout estimated =
        lns::estimateRollout(list, order, record, built, line, &memory, options,
                             options.screenCoverage(), &counters);
    if (queried.queryFailedWithError())
      return failure();
    std::optional<lns::JudgedRuns> judged;
    if (chunksJudge) {
      FailureOr<lns::JudgedRuns> result = lns::judgeRollout(
          list, order, record, estimated.record.runs, built, line, &memory,
          options, [&] { return moduleOp.emitError(); }, &counters);
      if (failed(result) || queried.queryFailedWithError())
        return failure();
      judged = std::move(*result);
    }

    auto eventName = [](unsigned event) { return std::to_string(event); };
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "chunks";
    for (auto [index, event] : llvm::enumerate(list.events))
      if (!event.carries.empty())
        remark << "\n  event " << index << ": carries ["
               << formatCarries(event.carries) << "]";
    for (auto [index, stall] : llvm::enumerate(estimated.stalls)) {
      remark << "\n  stall " << stall.op << " on " << stall.input << ": E "
             << formatDouble("%.6g", stall.seconds) << " dependencies "
             << formatDouble("%.6g", stall.waitOnDependencies);
      if (stall.holder)
        remark << " " << lns::describeWaitOnResources(stall, eventName);
      remark << " recoverable " << formatDouble("%.6g", stall.recoverable);
      if (stall.coStall)
        remark << " co-stall " << *stall.coStall;
      remark << " " << lns::describeOutcome(estimated.screen.outcomes[index]);
    }
    for (const lns::StallPlan &served : estimated.plan.stalls) {
      for (const lns::RunCandidate &candidate : served.candidates)
        remark << "\n  candidate at " << served.stall.op << ": "
               << lns::describeCandidate(candidate, eventName,
                                         lns::describeCarriedDigit);
      remark << "\n  at " << served.stall.op << ": ";
      switch (served.outcome) {
      case lns::StallPlan::Outcome::NoRun:
        remark << "no run";
        break;
      case lns::StallPlan::Outcome::Kept:
        remark << "run " << *served.run << " kept";
        break;
      case lns::StallPlan::Outcome::Merged:
        remark << "merged into run " << *served.run;
        break;
      }
    }
    for (unsigned index = 0; index < estimated.plan.runs.size(); ++index) {
      const lns::ChunkRun &run = estimated.plan.runs[index];
      remark << "\n  run " << index << " "
             << lns::describeCarriedDigit(run.digit) << ": [";
      llvm::interleave(
          run.items, remark,
          [&](const lns::ChunkRun::Item &item) {
            remark << item.event << ":" << run.count(item);
            if (!(item.digit == run.digit))
              remark << "(" << lns::describeCarriedDigit(item.digit) << ")";
          },
          " ");
      remark << "] "
             << (estimated.kept[index]      ? "kept"
                 : estimated.dropped[index] ? "dropped"
                                            : "not kept");
    }
    remark << "\n  T_sim " << formatDouble("%.6g", record.time) << " T_est "
           << formatDouble("%.6g", estimated.record.time);
    if (chunksWrite && built.overlap == lns::Overlap::Emit)
      writes = lns::chunkWrites(
          list, judged ? judged->runs : estimated.record.runs, order, program,
          priced.parts, options.runs.maxChunks);
    if (!judged)
      return success();
    // The runs judged are those the estimate kept, numbered as kept.
    remark << "\n  judged " << formatDouble("%.6g", judged->time) << " rounds "
           << judged->rounds.size() << " pruned [";
    SmallVector<unsigned> pruned;
    for (auto [index, isPruned] : llvm::enumerate(judged->pruned))
      if (isPruned)
        pruned.push_back(index);
    llvm::interleave(pruned, remark, " ");
    remark << "]";
    return success();
  }

  // Remarks the credit, blame and net score of each sharded digit of the
  // bound plan (lns::creditAndBlame), with the unsharded seconds read from the
  // nothing-sharded plan's events, and each kernel step's seconds. Values
  // print to six significant digits.
  LogicalResult printHeuristics(const lns::DigitProgram &program,
                                const lns::ProgramOrder &order,
                                const lns::Plan &given,
                                llvm::ArrayRef<unsigned> givenBinding,
                                const lns::Machine &built,
                                const lns::EventList &list,
                                const lns::CostRecord &record) {
    ModuleOp moduleOp = getOperation();
    if (record.infeasible) {
      moduleOp.emitRemark() << "heuristics infeasible: " << *record.infeasible;
      return success();
    }
    FailureOr<std::vector<double>> baseline =
        unshardedSeconds(program, order, built);
    if (failed(baseline))
      return failure();
    const std::vector<double> &unsharded = *baseline;
    lns::Heuristics result =
        lns::creditAndBlame(order, lns::stepAxes(order, program), built, given,
                            givenBinding, list, record, unsharded);
    lns::DigitScores net = lns::netScores(result);
    auto value = [](double seconds) { return formatDouble("%.6g", seconds); };
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "heuristics";
    for (const auto &[digit, credit] : result.credit)
      remark << "\n  digit " << digit.axis << "@" << digit.group << ": credit "
             << value(credit) << " blame " << value(result.blame.at(digit))
             << " net " << value(net.at(digit));
    for (const lns::StepCredit &step :
         lns::kernelStepCredits(order, list, record, unsharded)) {
      remark << "\n  step " << step.step << ": ";
      if (unsharded.empty())
        remark << "no baseline";
      else
        remark << "unsharded " << value(step.unsharded);
      remark << " sharded " << value(step.sharded) << " critical "
             << (step.critical ? 1 : 0);
    }
    return success();
  }

  // kernelSecondsByStep of the nothing-sharded plan, priced as `heuristics`
  // prices it; empty when that plan is infeasible.
  FailureOr<std::vector<double>>
  unshardedSeconds(const lns::DigitProgram &program,
                   const lns::ProgramOrder &order, const lns::Machine &built) {
    FailureOr<PricedLeaf> nothingSharded = priceLeaf(program, lns::Plan{}, {});
    if (failed(nothingSharded))
      return failure();
    lns::EventList list = lns::boundEvents(order, nothingSharded->parts, built);
    if (list.infeasible)
      return std::vector<double>{};
    return lns::kernelSecondsByStep(order, list);
  }

  // What `gains` and `repair` read: the draft of the bound plan less
  // `remove`, the parent's critical steps and net scores, and a median part
  // cache of their own, as `assignment` builds one, estimating under `links`.
  // Its members refer to one another, so it stays where it is built.
  struct EstimateSetup {
    EstimateSetup(ModuleOp moduleOp, const lns::DigitProgram &program,
                  const lns::ProgramOrder &order, const lns::Machine &built,
                  PreparedProgram prepared, lns::Draft draft, UnitPlans units,
                  lns::GainLinks links)
        : draft(std::move(draft)),
          median(lns::preparedAtMedianLink(std::move(prepared))),
          query(median.setup, median.meshParams, "", units),
          axes(lns::OpAxes::build(median, order, program)),
          cache(median, query, program, axes, lns::PartCacheMode::On),
          factors(moduleOp, program),
          sources{program, order, built, axes, median, cache, factors} {
      sources.links = links;
      if (links == lns::GainLinks::Random)
        sources.linkDraws = &linkDraws;
    }

    lns::Draft draft;
    // An infeasible parent has neither: every step counts as critical.
    llvm::SmallVector<bool> criticalSteps;
    lns::DigitScores net;
    PreparedProgram median;
    KernelCostQuery query;
    lns::OpAxes axes;
    lns::PartCache cache;
    lns::LeafFactors factors;
    // GainLinks::Random's draws, from a fixed seed so that a print repeats.
    std::mt19937 linkDraws;
    lns::EstimateSources sources;
  };

  FailureOr<std::unique_ptr<EstimateSetup>>
  buildEstimateSetup(const lns::DigitProgram &program,
                     const lns::ProgramOrder &order, const lns::Plan &given,
                     llvm::ArrayRef<unsigned> givenBinding,
                     const lns::Machine &built, const lns::EventList &list,
                     const lns::CostRecord &record) {
    ModuleOp moduleOp = getOperation();
    FailureOr<SmallVector<lns::ShardedDigit>> removed =
        parseRemove(program, given);
    if (failed(removed))
      return failure();
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    auto setup = std::make_unique<EstimateSetup>(
        moduleOp, program, order, built, std::move(*prepared),
        lns::takeOut(given, givenBinding, *removed), unitPlanSource(),
        *lns::parseGainLinks(gainLinks));
    if (!record.infeasible) {
      FailureOr<std::vector<double>> unsharded =
          unshardedSeconds(program, order, built);
      if (failed(unsharded))
        return failure();
      lns::Heuristics scores =
          lns::creditAndBlame(order, lns::stepAxes(order, program), built,
                              given, givenBinding, list, record, *unsharded);
      setup->criticalSteps = scores.criticalSteps;
      setup->net = lns::netScores(scores);
    }
    return setup;
  }

  // The error of an estimate that failed on a check difference of the median
  // part cache.
  InFlightDiagnostic emitEstimateFailure(llvm::StringRef option,
                                         const EstimateSetup &setup) {
    const std::optional<std::string> &failure = setup.cache.checkFailure();
    return getOperation().emitError()
           << option << ": " << failure.value_or("estimate failed");
  }

  // Remarks what the plan search's repairs estimate for the setup's draft
  // (lns::GainEstimator): each addable digit's gain in each legal group
  // beside the critical-path model's difference, its regret, and, for a
  // feasible parent, each blocked digit's opportunity cost. The model reads
  // an EventReader at the mesh's own links.
  LogicalResult printGains(EstimateSetup &setup, const lns::Plan &given,
                           llvm::ArrayRef<unsigned> givenBinding,
                           bool infeasibleParent) {
    ModuleOp moduleOp = getOperation();
    const lns::DigitProgram &program = setup.sources.program;
    FailureOr<std::unique_ptr<EventReader>> reader = buildEventReader(program);
    if (failed(reader))
      return failure();
    auto modelOf = [&](const lns::Plan &plan) {
      lns::EventList events =
          (*reader)->read(plan, lns::firstFitBinding(program, plan));
      return lns::criticalPathModel(events, (*reader)->machine).time;
    };
    auto value = [](double seconds) { return formatDouble("%.6g", seconds); };
    auto formatGroup = [](unsigned group, const lns::Plan &plan) {
      return group == plan.groups.size() ? std::string("new")
                                         : std::to_string(group);
    };
    auto failEstimate = [&]() { return emitEstimateFailure("gains", setup); };

    const lns::Draft &draft = setup.draft;
    lns::GainEstimator estimator(setup.sources, draft, setup.criticalSteps);
    double draftModel = modelOf(draft.plan);
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "gains draft " << lns::formatGroups(draft.plan.groups)
           << " hints ["
           << llvm::join(llvm::map_range(draft.hints,
                                         [](std::optional<unsigned> hint) {
                                           return hint ? std::to_string(*hint)
                                                       : std::string("-");
                                         }),
                         " ")
           << "] model "
           << (std::isfinite(draftModel) ? value(draftModel) : "infeasible");
    for (const auto &[digit, groups] : lns::addable(program, draft.plan)) {
      std::string name =
          std::to_string(digit.axis) + ":" + std::to_string(digit.prime);
      for (unsigned group : groups) {
        FailureOr<lns::GainTerms> terms = estimator.terms(digit, group);
        if (failed(terms)) {
          remark.abandon();
          return failEstimate();
        }
        remark << "\n  " << name << " into " << formatGroup(group, draft.plan)
               << ": gain ";
        if (terms->priceable)
          remark << value(terms->gain()) << " saved " << value(terms->saved)
                 << " added " << value(terms->added);
        else
          remark << "unpriceable";
        double afterModel =
            modelOf(lns::add(program, draft.plan, digit, group));
        remark << " model "
               << (std::isfinite(draftModel) && std::isfinite(afterModel)
                       ? value(draftModel - afterModel)
                       : "infeasible");
      }
      FailureOr<lns::Regret> regret = lns::regret(estimator, digit, groups);
      if (failed(regret)) {
        remark.abandon();
        return failEstimate();
      }
      remark << "\n  " << name << " regret " << value(regret->gap) << " best "
             << value(regret->best) << " into "
             << formatGroup(regret->group, draft.plan);
    }
    if (infeasibleParent)
      return success();
    for (const lns::Digit &digit : lns::opportunityDigits(program, given)) {
      FailureOr<lns::Opportunity> opportunity =
          lns::opportunityCost(setup.sources, given, givenBinding,
                               setup.criticalSteps, setup.net, digit);
      if (failed(opportunity)) {
        remark.abandon();
        return failEstimate();
      }
      remark << "\n  opportunity " << digit.axis << ":" << digit.prime
             << ": value " << value(opportunity->value) << " clear "
             << opportunity->group << " blockers ["
             << llvm::join(llvm::map_range(
                               opportunity->blockers,
                               [](lns::ShardedDigit blocker) {
                                 return std::to_string(blocker.axis) + "@" +
                                        std::to_string(blocker.group);
                               }),
                           " ")
             << "]";
    }
    return success();
  }

  // Remarks the `repair` kind's run on the setup's draft, step by step, with
  // skip-best off, so that it draws no random number.
  LogicalResult printRepair(EstimateSetup &setup) {
    lns::RepairTrace trace;
    std::mt19937 unused;
    FailureOr<lns::Plan> repaired =
        repair == "greedy"
            ? lns::greedyRepair(setup.sources, setup.draft, setup.criticalSteps,
                                /*skipBest=*/0, unused, &trace)
            : lns::regretRepair(setup.sources, setup.draft, setup.criticalSteps,
                                &trace);
    if (failed(repaired))
      return emitEstimateFailure("repair", setup);
    auto value = [](double seconds) { return formatDouble("%.6g", seconds); };
    InFlightDiagnostic remark = getOperation().emitRemark();
    remark << "repair " << repair << " draft "
           << lns::formatGroups(setup.draft.plan.groups);
    for (const lns::RepairTrace::Step &step : trace.steps) {
      remark << "\n  add " << step.digit.axis << ":" << step.digit.prime
             << " into "
             << (step.newGroup ? std::string("new")
                               : std::to_string(step.group))
             << ": ";
      if (repair == "regret")
        remark << "gap " << value(step.gap) << " ";
      remark << "gain " << value(step.gain);
    }
    remark << "\n  stop: ";
    if (trace.stopBest)
      remark << "best " << value(*trace.stopBest);
    else
      remark << "nothing addable";
    remark << "\n  plan " << lns::formatGroups(repaired->groups);
    return success();
  }

  // `remove`'s digits, `<axis>@<group>` separated by commas, each a sharded
  // digit of `given` named once.
  FailureOr<SmallVector<lns::ShardedDigit>>
  parseRemove(const lns::DigitProgram &program, const lns::Plan &given) {
    SmallVector<lns::ShardedDigit> digits;
    if (StringRef(remove).trim().empty())
      return digits;
    SmallVector<StringRef> entries;
    StringRef(remove).split(entries, ',');
    for (StringRef entry : entries) {
      auto [axisText, groupText] = entry.split('@');
      unsigned axis, group;
      if (!entry.contains('@') || axisText.trim().getAsInteger(10, axis) ||
          groupText.trim().getAsInteger(10, group))
        return getOperation().emitError()
               << "can't parse remove's digit '" << entry
               << "' (expected <axis>@<group>)";
      if (group >= given.groups.size() ||
          !llvm::is_contained(given.groups[group].axes, axis))
        return getOperation().emitError()
               << "remove's digit " << axis << "@" << group
               << " is not sharded in the plan";
      if (llvm::any_of(digits, [&](lns::ShardedDigit digit) {
            return digit.axis == axis && digit.group == group;
          }))
        return getOperation().emitError()
               << "remove names " << axis << "@" << group << " twice";
      digits.push_back({axis, group});
    }
    return digits;
  }

  // Reads the events of bound plans with one query shared by every read, for
  // the prints that price many bindings. Parts are read as `rollout` reads
  // them, except that a part that can't be read makes the binding infeasible.
  struct EventReader {
    EventReader(ModuleOp moduleOp, const lns::DigitProgram &program,
                PreparedProgram preparedProgram, lns::ProgramOrder order,
                lns::Machine machine, UnitPlans units)
        : moduleOp(moduleOp), program(program), factors(moduleOp, program),
          prepared(std::move(preparedProgram)),
          query(buildQuery(prepared, units)), order(std::move(order)),
          machine(std::move(machine)) {}

    lns::EventList read(const lns::Plan &given,
                        llvm::ArrayRef<unsigned> bound) {
      AxisDecisions decisions =
          lns::leafBindingsOf(program, given, bound, factors);
      LeafBindings view = lns::leafBindingsView(decisions);
      ErrorCollector errors(moduleOp.getContext(),
                            "the plan's parts can't be read");
      FailureOr<LeafParts> parts =
          leafParts(prepared, *query, leafResolver(view));
      if (failed(parts)) {
        lns::EventList infeasible;
        infeasible.infeasible = errors.str();
        return infeasible;
      }
      return lns::boundEvents(order, *parts, machine);
    }

    ModuleOp moduleOp;
    const lns::DigitProgram &program;
    lns::LeafFactors factors;
    // `query` is built from `prepared`'s setup, so it is declared after it.
    PreparedProgram prepared;
    std::unique_ptr<KernelCostQuery> query;
    lns::ProgramOrder order;
    lns::Machine machine;
  };

  FailureOr<std::unique_ptr<EventReader>>
  buildEventReader(const lns::DigitProgram &program) {
    ModuleOp moduleOp = getOperation();
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return failure();
    lns::Machine built = lns::Machine::build(*findUniquePhysicalMesh(moduleOp),
                                             program, machineOptions());
    return std::make_unique<EventReader>(
        moduleOp, program, std::move(*prepared), std::move(*order),
        std::move(built), unitPlanSource());
  }

  // Remarks the ranked Kempe exchanges of the bound plan (lns::rankFixes),
  // each changed plan's parts read by an EventReader.
  LogicalResult printFixes(const lns::DigitProgram &program,
                           const lns::Plan &given,
                           llvm::ArrayRef<unsigned> givenBinding) {
    FailureOr<std::unique_ptr<EventReader>> reader = buildEventReader(program);
    if (failed(reader))
      return failure();
    FailureOr<lns::FixRanking> ranking = lns::rankFixes(
        program, (*reader)->machine, given, givenBinding,
        [&](const lns::Plan &plan,
            llvm::ArrayRef<unsigned> bound) -> FailureOr<lns::EventList> {
          return (*reader)->read(plan, bound);
        });
    if (failed(ranking))
      return failure();
    auto value = [](double seconds) { return formatDouble("%.6g", seconds); };
    InFlightDiagnostic remark = getOperation().emitRemark();
    remark << "fixes model " << value(ranking->modelTime);
    for (const lns::RankedFix &fix : ranking->fixes)
      remark << "\n  " << value(fix.score) << " chain " << fix.move.chainSize()
             << ": " << lns::formatGroups(fix.move.plan.groups) << " binding ["
             << formatList(fix.binding) << "]";
    return success();
  }

  // Walks `given` from `start`, or from its first-fit binding, each binding
  // read by an EventReader.
  LogicalResult printWalk(const lns::DigitProgram &program,
                          const lns::Plan &given,
                          const std::optional<lns::Binding> &start) {
    ModuleOp moduleOp = getOperation();
    FailureOr<std::unique_ptr<EventReader>> reader = buildEventReader(program);
    if (failed(reader))
      return failure();
    const lns::Machine &built = (*reader)->machine;

    auto price =
        [&](llvm::ArrayRef<unsigned> bound) -> FailureOr<lns::EventList> {
      return (*reader)->read(given, bound);
    };
    auto rollOut =
        [&](llvm::ArrayRef<unsigned>,
            const lns::EventList &list) -> FailureOr<lns::CostRecord> {
      return lns::rollout(list, built, [&] { return moduleOp.emitError(); });
    };

    lns::Binding first = start ? lns::canonicalBinding(program, given, *start)
                               : lns::firstFitBinding(program, given);
    FailureOr<lns::EventList> firstEvents = price(first);
    if (failed(firstEvents))
      return failure();
    FailureOr<lns::CostRecord> firstRecord = rollOut(first, *firstEvents);
    if (failed(firstRecord))
      return failure();
    FailureOr<lns::WalkResult> walked =
        lns::mcpWalk(program, built, given, first, *firstEvents, *firstRecord,
                     walkMoves, lns::WalkHooks{price, rollOut});
    if (failed(walked))
      return failure();

    auto nanoseconds = [](double value) {
      return std::isfinite(value) ? std::to_string(std::llround(value))
                                  : std::string("inf");
    };
    auto formatBinding = [](llvm::ArrayRef<unsigned> bound) {
      return "[" + formatList(bound, ",") + "]";
    };
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "walk start " << formatBinding(first) << " rollout "
           << nanoseconds(firstRecord->time) << " ns model "
           << nanoseconds(lns::criticalPathModel(*firstEvents, built).time)
           << " ns";
    for (auto [descent, path] : llvm::enumerate(walked->paths)) {
      for (const lns::PathPoint &point : path)
        remark << "\n  path " << descent << ": " << formatBinding(point.binding)
               << " model " << nanoseconds(point.modelTime) << " ns";
      for (const lns::WalkTrial &trial : walked->trials)
        if (trial.descent == descent)
          remark << "\n  trial " << formatBinding(trial.binding) << " rollout "
                 << nanoseconds(trial.record.time) << " ns "
                 << (trial.kept ? "kept" : "lost");
    }
    remark << "\nwalk end " << formatBinding(walked->binding) << " rollout "
           << nanoseconds(walked->record.time) << " ns, "
           << walked->trials.size() << " trials, " << walked->ratings
           << " ratings";
    return success();
  }

  static std::string formatDouble(const char *format, double value) {
    std::string text;
    llvm::raw_string_ostream(text) << llvm::format(format, value);
    return text;
  }
  static std::string scientific(double value) {
    return formatDouble("%.6e", value);
  }
  static std::string general(double value) { return formatDouble("%g", value); }

  // `<extent>@<mesh digit>` or `<extent> local`.
  static std::string formatFactor(const lns::LeafFactors &factors,
                                  Value factor) {
    std::string extent = std::to_string(
        axis::getFactorExtent(cast<TypedValue<axis::AxisFactorType>>(factor)));
    if (std::optional<unsigned> meshDigit = factors.meshDigitOf(factor))
      return extent + "@" + std::to_string(*meshDigit);
    return extent + " local";
  }

  void printProgram(const lns::DigitProgram &program) {
    for (auto [index, axis] : llvm::enumerate(program.axes))
      axis.value.getDefiningOp()->emitRemark()
          << "logical axis " << index << ": primes [" << formatList(axis.primes)
          << "] conflicts [" << formatList(program.conflicts[index]) << "]";

    // DigitProgram::build found the unique mesh, so this lookup succeeds.
    PhysicalMeshOp physicalMesh = *findUniquePhysicalMesh(getOperation());
    InFlightDiagnostic remark = physicalMesh.emitRemark();
    remark << "mesh digits";
    for (auto [index, digit] : llvm::enumerate(program.meshDigits))
      remark << "\n  mesh digit " << index << ": physical axis "
             << digit.physicalAxis << " stride " << digit.stride << " prime "
             << digit.prime << " swap class " << digit.swapClass
             << " term mesh index " << digit.termMeshIndex;
  }

  lns::MachineOptions machineOptions() {
    lns::MachineOptions options{eventMemoryFactor, vectorWidth};
    if (memoryCapacity > 0)
      options.capacity = memoryCapacity;
    return options;
  }

  // Remarks what one device holds at each point of the legal `given`, with its
  // overflow and violation under a capacity, and under memory-check compares
  // the account with the plan's parts at `givenBinding` (first-fit without
  // one).
  LogicalResult printMemory(const lns::DigitProgram &program,
                            const lns::Plan &given,
                            std::optional<lns::Binding> givenBinding) {
    ModuleOp moduleOp = getOperation();
    FailureOr<lns::ProgramOrder> order = lns::ProgramOrder::build(moduleOp);
    if (failed(order))
      return failure();
    FailureOr<lns::MemoryAccount> account = lns::MemoryAccount::build(
        moduleOp, *order, program, lns::stepAxes(*order, program));
    if (failed(account))
      return failure();
    lns::Machine built = lns::Machine::build(*findUniquePhysicalMesh(moduleOp),
                                             program, machineOptions());
    llvm::SmallVector<double> held = account->held(given);
    llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>> ranges =
        account->heldCopies(given);
    auto bytes = [](double value) {
      return std::to_string(std::llround(value));
    };

    llvm::DenseMap<unsigned, const lns::MemoryAccount::KernelBuffers *>
        buffersAt;
    for (const lns::MemoryAccount::KernelBuffers &kernel :
         account->getKernelBuffers())
      buffersAt[kernel.point] = &kernel;

    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "memory: capacity "
           << (built.capacity ? std::to_string(*built.capacity) : "none");
    for (auto [point, step] : llvm::enumerate(account->getPointSteps())) {
      remark << "\n  point " << point << " ";
      if (order->steps[step].kind == lns::ProgramOrder::Step::Kind::End)
        remark << "end";
      else
        remark << "step " << step;
      remark << ": held " << bytes(held[point]);
      if (const lns::MemoryAccount::KernelBuffers *kernel =
              buffersAt.lookup(point))
        remark << " buffers " << bytes(account->buffersHeld(given, *kernel));
      remark << " copies [";
      llvm::SmallVector<std::string> copies;
      for (auto [copy, range] : llvm::zip_equal(account->getCopies(), ranges))
        if (range && range->first <= point && point <= range->second)
          copies.push_back(std::to_string(copy.step) + ":" +
                           bytes(account->tile(given, copy.bytes, copy.axes)));
      remark << llvm::join(copies, " ") << "]";
    }
    if (built.capacity)
      remark << "\n  overflow " << lns::memoryOverflow(held, *built.capacity)
             << " violation " << lns::memoryViolation(held, *built.capacity);
    remark.report();

    if (relieve) {
      if (!built.capacity)
        return moduleOp.emitError() << "relieve needs a capacity";
      if (failed(printRelief(program, *order, built, *account, given)))
        return failure();
    }
    if (!memoryCheck)
      return success();
    lns::Binding bound =
        givenBinding ? *givenBinding : lns::firstFitBinding(program, given);
    FailureOr<PricedLeaf> priced = priceLeaf(program, given, bound);
    if (failed(priced))
      return failure();
    llvm::SmallVector<std::string> mismatches =
        lns::describeMemoryMismatch(*account, *order, given, priced->parts);
    if (!mismatches.empty())
      return moduleOp.emitError() << "memory differs from the parts: "
                                  << llvm::join(mismatches, "; ");
    moduleOp.emitRemark() << "memory matches the parts";
    return success();
  }

  // Remarks each step of lns::relieve on the legal `given` toward
  // (1 - memory-margin) of `built`'s capacity. Tied steps are broken by gains
  // from an estimate setup over the draft with every step counted, built on
  // the first tie.
  LogicalResult printRelief(const lns::DigitProgram &program,
                            const lns::ProgramOrder &order,
                            const lns::Machine &built,
                            const lns::MemoryAccount &account,
                            const lns::Plan &given) {
    ModuleOp moduleOp = getOperation();
    uint64_t target = lns::reliefTarget(*built.capacity, memoryMargin);
    std::unique_ptr<EstimateSetup> setup;
    auto tiedGains = [&](const lns::Draft &draft,
                         ArrayRef<lns::MemoryPlacement> tied)
        -> FailureOr<SmallVector<double>> {
      if (!setup) {
        FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
        if (failed(prepared))
          return failure();
        setup = std::make_unique<EstimateSetup>(
            moduleOp, program, order, built, std::move(*prepared), draft,
            unitPlanSource(), *lns::parseGainLinks(gainLinks));
      }
      FailureOr<SmallVector<double>> gains =
          lns::placementGains(setup->sources, draft, tied);
      if (failed(gains))
        emitEstimateFailure("relieve", *setup);
      return gains;
    };
    FailureOr<lns::Relief> relief =
        lns::relieve(account, program, lns::Draft{given, 0}, target, tiedGains,
                     /*barred=*/{});
    if (failed(relief))
      return failure();
    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "relief of " << lns::formatGroups(given.groups) << " to "
           << target;
    printPlacements(remark, relief->steps, given.groups.size());
    remark << "\n  " << (relief->fits ? "fits " : "unfit ")
           << lns::formatGroups(relief->draft.plan.groups);
    return success();
  }

  // Appends one `place` line per relief step to `remark`. `groups` is the
  // group count of the plan relief started from; each step's group is numbered
  // in the plan before that step, whose groups only grow.
  static void printPlacements(InFlightDiagnostic &remark,
                              ArrayRef<lns::Relief::Step> steps,
                              unsigned groups) {
    for (const lns::Relief::Step &step : steps) {
      const lns::MemoryPlacement &placement = step.placement;
      remark << "\n  place ";
      llvm::interleave(
          placement.axes, remark,
          [&](unsigned axis) { remark << axis << ":" << placement.prime; },
          ",");
      remark << " in "
             << (placement.group == groups ? std::string("new")
                                           : std::to_string(placement.group));
      if (!placement.evicted.empty()) {
        remark << " evicting [";
        llvm::interleave(placement.evicted, remark, " ");
        remark << "]";
      }
      remark << " relief " << step.relief;
      if (placement.group == groups)
        ++groups;
    }
  }

  // Remarks the plan search's pressure repair (SearchCore::pressureRepair) of
  // the setup's draft, with skip-best off.
  //
  // The aim is the target when `given` overflows the capacity and the capacity
  // otherwise, as the search aims from a parent in either state. The remark
  // gives the axes `remove` took, which the first relief may not seat; then
  // the first relief's steps, the greedy fill's adds, the second relief's
  // steps if the aim is still unmet, and whether the result meets the aim.
  LogicalResult printPressureRepair(EstimateSetup &setup,
                                    const lns::DigitProgram &program,
                                    const lns::ProgramOrder &order,
                                    const lns::Machine &built,
                                    const lns::Plan &given) {
    ModuleOp moduleOp = getOperation();
    if (!built.capacity)
      return moduleOp.emitError() << "repair=pressure needs a capacity";
    FailureOr<lns::MemoryAccount> account = lns::MemoryAccount::build(
        moduleOp, order, program, lns::stepAxes(order, program));
    if (failed(account))
      return failure();
    uint64_t aim =
        lns::memoryOverflow(account->held(given), *built.capacity) > 0
            ? lns::reliefTarget(*built.capacity, memoryMargin)
            : *built.capacity;
    auto tiedGains = [&](const lns::Draft &draft,
                         ArrayRef<lns::MemoryPlacement> tied)
        -> FailureOr<SmallVector<double>> {
      FailureOr<SmallVector<double>> gains =
          lns::placementGains(setup.sources, draft, tied);
      if (failed(gains))
        emitEstimateFailure("repair", setup);
      return gains;
    };
    lns::RepairTrace trace;
    std::mt19937 unused;
    FailureOr<lns::PressureRepair> repaired = lns::pressureRepair(
        *account, program, setup.draft, aim, tiedGains,
        [&](const lns::Draft &relieved) -> FailureOr<lns::Plan> {
          FailureOr<lns::Plan> filled =
              lns::greedyRepair(setup.sources, relieved, setup.criticalSteps,
                                /*skipBest=*/0, unused, &trace);
          if (failed(filled))
            emitEstimateFailure("repair", setup);
          return filled;
        });
    if (failed(repaired))
      return failure();

    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "repair pressure draft "
           << lns::formatGroups(setup.draft.plan.groups) << " aim " << aim
           << " barred [";
    llvm::interleave(setup.draft.takenAxes, remark, " ");
    remark << "]";
    printPlacements(remark, repaired->barred.steps,
                    setup.draft.plan.groups.size());
    for (const lns::RepairTrace::Step &step : trace.steps)
      remark << "\n  add " << step.digit.axis << ":" << step.digit.prime
             << " into "
             << (step.newGroup ? std::string("new")
                               : std::to_string(step.group))
             << ": gain " << formatDouble("%.6g", step.gain);
    if (repaired->again)
      printPlacements(remark, repaired->again->steps,
                      repaired->filled.groups.size());
    const lns::Plan &result = repaired->result();
    remark << "\n  "
           << (lns::memoryViolation(account->held(result), aim) == 0 ? "fits "
                                                                     : "unfit ")
           << lns::formatGroups(result.groups);
    return success();
  }

  void printMachine(const lns::DigitProgram &program) {
    PhysicalMeshOp physicalMesh = *findUniquePhysicalMesh(getOperation());
    lns::Machine built =
        lns::Machine::build(physicalMesh, program, machineOptions());
    MeshCostParams params = meshCostParamsFromPhysicalMesh(physicalMesh);
    InFlightDiagnostic remark = physicalMesh.emitRemark();
    remark << "machine";
    for (auto [axis, link] : llvm::enumerate(built.axisLink)) {
      remark << "\n  link " << axis << ": bandwidth "
             << general(built.channels[link].capacity) << " B/ns round latency "
             << built.roundLatency[axis] << " ns in flight "
             << (built.inFlight[axis] ? std::to_string(*built.inFlight[axis])
                                      : "unbounded");
      // Only a non-switch link names its topology, so a switch mesh's lines
      // read as they do on a mesh that declares no topologies.
      if (params.topology[axis] != AxisTopology::Switch)
        remark << " topology " << toString(params.topology[axis]);
    }
    remark << "\n  memory: bandwidth "
           << general(built.channels[built.memory].capacity)
           << " B/ns event factor " << general(built.eventMemoryFactor);
    remark << "\n  device: flops " << general(built.flops)
           << " per ns launch latency " << built.launchLatency
           << " ns vector width " << built.vectorWidth << " capacity "
           << (built.capacity ? std::to_string(*built.capacity) : "none");
    for (auto [meshDigit, level] : llvm::enumerate(built.digitLevel)) {
      remark << "\n  mesh digit " << meshDigit << ": link "
             << built.digitLink(meshDigit) << " level " << level << " shared ["
             << formatList(built.digitShared[meshDigit]) << "]";
      // On a switch axis the lone-step link is the port, which the link line
      // gives.
      if (!built.isSwitch(level)) {
        lns::Link lone = built.link(meshDigit);
        remark << " lone step: bandwidth " << general(lone.bandwidth)
               << " B/ns round latency " << general(lone.roundLatency) << " ns";
      }
    }
    if (built.digitLevel.empty())
      return;
    lns::Link median = built.medianLink();
    remark << "\n  median link: bandwidth " << general(median.bandwidth)
           << " B/ns round latency " << general(median.roundLatency) << " ns";
  }

  LogicalResult printOrder() {
    ModuleOp moduleOp = getOperation();
    FailureOr<PreparedProgram> prepared = PreparedProgram::build(moduleOp);
    if (failed(prepared))
      return failure();
    FailureOr<lns::ProgramOrder> built = lns::ProgramOrder::build(moduleOp);
    if (failed(built))
      return failure();
    DenseMap<Operation *, size_t> indexOf;
    for (auto [index, kernel] : llvm::enumerate(prepared->kernels))
      indexOf[kernel.op] = index;
    for (auto [index, edge] : llvm::enumerate(prepared->edges))
      indexOf[edge.op] = index;

    InFlightDiagnostic remark = moduleOp.emitRemark();
    remark << "order";
    for (auto [index, step] : llvm::enumerate(built->steps)) {
      remark << "\n  step " << index << ": ";
      switch (step.kind) {
      case lns::ProgramOrder::Step::Kind::Kernel:
        remark << "kernel " << indexOf.at(step.op);
        break;
      case lns::ProgramOrder::Step::Kind::Edge:
        remark << "edge " << indexOf.at(step.op);
        break;
      case lns::ProgramOrder::Step::Kind::End:
        remark << "end";
        break;
      }
      remark << " call " << step.call << " inputs ["
             << llvm::join(llvm::map_range(step.inputs,
                                           [](const lns::Producer &producer) {
                                             if (producer.isProgramInput())
                                               return std::string("input");
                                             std::string text =
                                                 std::to_string(*producer.step);
                                             if (producer.result != 0)
                                               text +=
                                                   "#" + std::to_string(
                                                             producer.result);
                                             return text;
                                           }),
                           " ")
             << "]";
    }
    return success();
  }

  LogicalResult printSchedule() {
    for (auto function : getOperation().getOps<DistributedFunctionOp>()) {
      // A function without a body has no sections to order.
      if (function.getBody().empty())
        continue;
      FailureOr<SectionGraph> graph =
          SectionGraph::build(function.getBody().front());
      if (failed(graph))
        return failure();
      SmallVector<unsigned> given =
          llvm::to_vector(llvm::seq<unsigned>(graph->sections.size()));
      ScheduleMeasure measured = measure(*graph, given);

      InFlightDiagnostic remark = function.emitRemark();
      remark << "schedule @" << function.getSymName() << ": peak held "
             << llvm::formatv("{0:F0}", measured.peakBytes).str() << " B";
      for (auto [index, section] : llvm::enumerate(graph->sections)) {
        remark << "\n  section " << index << ": ";
        if (auto call = dyn_cast<DistributedCallOp>(section))
          remark << "call @" << call.getCallee();
        else if (section->hasAttr(kDerivationUnitAttrName))
          remark << "unit";
        else
          remark << "kernel";
      }
      for (const CandidateEdge &edge : measured.candidateEdges) {
        remark << "\n  edge "
               << (edge.producer ? std::to_string(*edge.producer) : "input")
               << " -> " << edge.reader << ": head start " << edge.headStart;
        if (edge.tight)
          remark << " tight";
      }
    }
    return success();
  }

  void printPlan(const lns::DigitProgram &program, const lns::Plan &given,
                 const std::optional<lns::Binding> &givenBinding) {
    InFlightDiagnostic remark = getOperation().emitRemark();
    remark << "plan " << lns::formatGroups(given.groups);
    std::optional<std::string> reason = lns::legality(program, given);
    if (reason) {
      remark << ": illegal: " << *reason;
      return;
    }
    remark << ": legal\n  id " << lns::formatGroups(lns::planId(given).groups);
    if (givenBinding)
      remark << "\n  canonical binding ["
             << formatList(lns::canonicalBinding(program, given, *givenBinding))
             << "]";
  }

  // The single-digit edits of `given`, groups indexed as given, and its
  // first-fit binding, one mesh digit per group of the plan's id. Listing the
  // binding in id order shows that it is a function of the id: two group
  // orders of one plan print the same line.
  void printMoves(const lns::DigitProgram &program, const lns::Plan &given) {
    auto formatGroup = [&](unsigned group) {
      return group == given.groups.size() ? std::string("new")
                                          : std::to_string(group);
    };
    auto formatId = [](const lns::Plan &edited) {
      return lns::formatGroups(lns::planId(edited).groups);
    };
    auto formatSharded = [](lns::ShardedDigit digit) {
      return std::to_string(digit.axis) + "@" + std::to_string(digit.group);
    };

    InFlightDiagnostic remark = getOperation().emitRemark();
    remark << "moves";
    SmallVector<lns::ShardedDigit> sharded = lns::shardedDigits(given);
    remark << "\n  sharded ["
           << llvm::join(llvm::map_range(sharded, formatSharded), " ") << "]";
    auto addableDigits = lns::addable(program, given);
    for (const auto &[digit, groups] : addableDigits)
      remark << "\n  addable axis " << digit.axis << " prime " << digit.prime
             << ": groups ["
             << llvm::join(llvm::map_range(groups, formatGroup), " ") << "]";
    for (const auto &[digit, groups] : addableDigits)
      for (unsigned group : groups)
        remark << "\n  add axis " << digit.axis << " prime " << digit.prime
               << " at " << formatGroup(group) << ": "
               << formatId(lns::add(program, given, digit, group));
    for (lns::ShardedDigit digit : sharded)
      remark << "\n  drop " << formatSharded(digit) << ": "
             << formatId(lns::drop(given, digit));
    lns::Binding firstFit = lns::firstFitBinding(program, given);
    SmallVector<unsigned> idOrder =
        llvm::to_vector(llvm::seq<unsigned>(0, given.groups.size()));
    llvm::stable_sort(idOrder, [&](unsigned lhs, unsigned rhs) {
      return given.groups[lhs] < given.groups[rhs];
    });
    remark << "\n  first-fit binding ["
           << formatList(llvm::map_range(
                  idOrder, [&](unsigned group) { return firstFit[group]; }))
           << "]";
  }

  FailureOr<unsigned> parseIndex(StringRef text, StringRef what, size_t limit) {
    unsigned value;
    if (text.trim().getAsInteger(10, value))
      return getOperation().emitError()
             << "can't parse " << what << " '" << text << "'";
    if (value >= limit)
      return getOperation().emitError()
             << what << " " << value << " is out of range (" << limit << ")";
    return value;
  }

  // `plan` is `;`-separated groups, each `[<prime>:]<axis>,...`.
  FailureOr<lns::Plan> parsePlan(const lns::DigitProgram &program) {
    lns::Plan parsed;
    if (plan == "none")
      return parsed;
    SmallVector<StringRef> entries;
    StringRef(plan).split(entries, ';');
    for (StringRef entry : entries) {
      uint64_t prime = 2;
      StringRef axesText = entry;
      if (entry.contains(':')) {
        StringRef primeText;
        std::tie(primeText, axesText) = entry.split(':');
        if (primeText.trim().getAsInteger(10, prime))
          return getOperation().emitError()
                 << "can't parse prime '" << primeText << "'";
        if (getPrimeFactors(prime).size() != 1)
          return getOperation().emitError()
                 << "group prime " << prime << " is not prime";
      }
      SmallVector<unsigned> axes;
      if (!axesText.trim().empty()) {
        SmallVector<StringRef> axisTexts;
        axesText.split(axisTexts, ',');
        for (StringRef axisText : axisTexts) {
          FailureOr<unsigned> axis =
              parseIndex(axisText, "logical axis", program.axes.size());
          if (failed(axis))
            return failure();
          if (llvm::is_contained(axes, *axis))
            return getOperation().emitError()
                   << "logical axis " << *axis << " is repeated in group "
                   << parsed.groups.size();
          axes.push_back(*axis);
        }
      }
      parsed.groups.emplace_back(prime, axes);
    }
    return parsed;
  }

  FailureOr<lns::Binding> parseBinding(const lns::DigitProgram &program,
                                       const lns::Plan &parsedPlan) {
    SmallVector<StringRef> entries;
    if (binding != "none")
      StringRef(binding).split(entries, ',');
    if (entries.size() != parsedPlan.groups.size())
      return getOperation().emitError()
             << "binding has " << entries.size() << " mesh digits for "
             << parsedPlan.groups.size() << " groups";
    lns::Binding parsed;
    std::set<unsigned> used;
    for (auto [group, entry] : llvm::zip_equal(parsedPlan.groups, entries)) {
      FailureOr<unsigned> meshDigit =
          parseIndex(entry, "mesh digit", program.meshDigits.size());
      if (failed(meshDigit))
        return failure();
      if (!used.insert(*meshDigit).second)
        return getOperation().emitError()
               << "mesh digit " << *meshDigit << " is bound twice";
      uint64_t prime = program.meshDigits[*meshDigit].prime;
      if (prime != group.prime)
        return getOperation().emitError()
               << "mesh digit " << *meshDigit << " has prime " << prime
               << " but group " << parsed.size() << " has prime "
               << group.prime;
      parsed.push_back(*meshDigit);
    }
    return parsed;
  }
};

} // namespace
} // namespace mlir::enzyme::distributed
