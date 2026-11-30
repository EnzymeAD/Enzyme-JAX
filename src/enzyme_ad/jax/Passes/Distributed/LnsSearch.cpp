#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsAssignment.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsWalk.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SearchLogging.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Timer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#define DEBUG_TYPE "distributed-lns-search"

namespace mlir::enzyme::distributed::lns {

namespace {

// Adds the process time from its construction to its destruction to `total`.
class CpuTimer {
public:
  explicit CpuTimer(double &total) : total(total), start(processSeconds()) {}
  ~CpuTimer() { total += processSeconds() - start; }

private:
  double &total;
  double start;
};

// Times one block of gain estimates into cpu.estimates, less what `store`, if
// any, spent meanwhile, which goes to cpu.charges; its guide-store requests
// are also noted in cpu.chargeStores.
class EstimateTimer {
public:
  EstimateTimer(Counters &counters, const ChargeStore *store)
      : counters(counters), store(store), start(processSeconds()),
        storeStart(store ? store->stats() : ChargeStats{}) {}
  ~EstimateTimer() {
    double builds = 0, stores = 0;
    if (store) {
      builds = store->stats().buildSeconds - storeStart.buildSeconds;
      stores = store->stats().storeSeconds - storeStart.storeSeconds;
    }
    counters.cpu.estimates += processSeconds() - start - builds - stores;
    counters.cpu.charges += builds + stores;
    counters.cpu.chargeStores += stores;
  }

private:
  Counters &counters;
  const ChargeStore *store;
  double start;
  ChargeStats storeStart;
};

std::string describe(const Scored &scored) {
  if (scored.screened)
    return "uid " + std::to_string(scored.uid) + " plan " +
           formatGroups(planId(scored.plan).groups) +
           " screened, overflow " + std::to_string(scored.record.overflow) +
           " B";
  std::string text = "uid " + std::to_string(scored.uid) + " plan " +
                     formatGroups(planId(scored.plan).groups) + " ";
  if (scored.record.infeasible)
    return text + "infeasible";
  text += std::to_string(scored.record.time) + " ns";
  if (scored.record.overflow > 0)
    text += " overflow " + std::to_string(scored.record.overflow) + " B";
  return text;
}

//===----------------------------------------------------------------------===//
// Logs
//===----------------------------------------------------------------------===//

llvm::json::Array groupsToJson(llvm::ArrayRef<Group> groups) {
  llvm::json::Array result;
  for (const Group &group : groups) {
    llvm::json::Array axes;
    for (unsigned axis : group.axes)
      axes.push_back(static_cast<int64_t>(axis));
    result.push_back(
        llvm::json::Object{{"prime", static_cast<int64_t>(group.prime)},
                           {"axes", std::move(axes)}});
  }
  return result;
}

// A candidate log's axis_bindings: for each logical axis in DigitProgram::axes
// order (the indices a group's `axes` use), its distributed.logging_id and its
// factors' printed types, so readers join a plan against op_axis_tags.json.
llvm::json::Array axisBindingsToJson(const AxisDecisions &decisions) {
  llvm::json::Array result;
  for (const auto &[axis, factors] : decisions) {
    auto loggingId = axis.getDefiningOp()->getAttrOfType<IntegerAttr>(
        "distributed.logging_id");
    assert(loggingId && "the logical-axes log stamps every logical axis "
                        "before the search runs");
    llvm::json::Array factorsJson;
    for (TypedValue<axis::AxisFactorType> factor : factors)
      factorsJson.push_back(mlir::debugString(factor.getType()));
    result.push_back(
        llvm::json::Object{{"logging_id", loggingId.getInt()},
                           {"physical_factors", std::move(factorsJson)}});
  }
  return result;
}

// <root>/Candidates/<uid>, the directory a plan's log is written to.
llvm::SmallString<128> candidateLogDir(llvm::StringRef root, unsigned uid) {
  llvm::SmallString<128> dir(root);
  llvm::sys::path::append(dir, "Candidates", llvm::Twine(uid));
  return dir;
}

// Writes Candidates/<uid>/info.json and parts.json for a plan evaluated for
// the first time, at its record binding. parts.json is `{"error": readError}`
// when `parts` is null (the parts could not be read).
//
// info.json's fields:
//  - `uid`, `parent_uid` and `axis_bindings`;
//  - `priced_ok`, whether the plan is feasible, and `infeasible`, why not;
//  - `summary`, only for a feasible plan, with the rollout's time beside the
//    sum of the parts;
//  - the evaluation order: `scored_sequence` (the uid) and `scored_at_ms`;
//  - `strategy`, `plan`, `plan_id` and `binding` (the record binding);
//  - `rollouts` (its start binding's and its walk's) and `start_rollout_time`
//    (the start binding's, null when infeasible);
//  - `running_best_rollout_time`, the time of the best plan met so far, this
//    one included, by searchBetter (less overflow first under a capacity), null
//    while none is feasible;
//  - under a memory account, `overflow`, null when infeasible.
LogicalResult
writeLnsCandidateLog(ModuleOp module, llvm::StringRef root,
                     const Scored &scored, const AxisDecisions &decisions,
                     const LeafParts *parts, llvm::StringRef readError,
                     const SearchProgress &progress, bool accountsMemory) {
  llvm::SmallString<128> candidateDir = candidateLogDir(root, scored.uid);
  if (auto ec = llvm::sys::fs::create_directories(candidateDir))
    return module.emitError()
           << "distributed-search-strategies: failed to create '"
           << candidateDir << "': " << ec.message();

  const Scored *runningBest =
      searchBetter(scored, progress.best) ? &scored : progress.best;
  int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - progress.start)
                          .count();
  llvm::json::Array binding;
  for (unsigned meshDigit : scored.binding)
    binding.push_back(static_cast<int64_t>(meshDigit));

  llvm::json::Object info;
  info["uid"] = static_cast<int64_t>(scored.uid);
  info["parent_uid"] =
      scored.parentUid
          ? llvm::json::Value(static_cast<int64_t>(*scored.parentUid))
          : llvm::json::Value(nullptr);
  info["strategy"] = "lns";
  info["priced_ok"] = scored.feasible();
  info["infeasible"] = scored.record.infeasible
                           ? llvm::json::Value(*scored.record.infeasible)
                           : llvm::json::Value(nullptr);
  info["plan"] = groupsToJson(scored.plan.groups);
  info["plan_id"] = formatGroups(planId(scored.plan).groups);
  info["binding"] = std::move(binding);
  info["axis_bindings"] = axisBindingsToJson(decisions);
  info["scored_sequence"] = static_cast<int64_t>(scored.uid);
  info["scored_at_ms"] = elapsedMs;
  info["rollouts"] = static_cast<int64_t>(scored.rollouts);
  info["start_rollout_time"] = jsonDoubleOrNull(scored.startTime);
  info["running_best_rollout_time"] =
      jsonDoubleOrNull(runningBest->record.time);
  if (accountsMemory)
    info["overflow"] =
        scored.feasible()
            ? llvm::json::Value(static_cast<int64_t>(scored.record.overflow))
            : llvm::json::Value(nullptr);
  if (scored.feasible())
    info["summary"] = llvm::json::Object{
        {"compute_time", scored.sumOfParts.kernels},
        {"communication_time", scored.sumOfParts.collectives},
        {"total_time", scored.sumOfParts.total()},
        {"rollout_time", scored.record.time}};

  llvm::SmallString<128> infoPath(candidateDir);
  llvm::sys::path::append(infoPath, "info.json");
  if (failed(writeJsonAtomically(module, infoPath,
                                 llvm::json::Value(std::move(info)))))
    return failure();

  llvm::SmallString<128> partsPath(candidateDir);
  llvm::sys::path::append(partsPath, "parts.json");
  return writeJsonAtomically(
      module, partsPath,
      parts ? partsToJson(*parts)
            : llvm::json::Value(llvm::json::Object{{"error", readError}}));
}

llvm::json::Object cacheLookupsToJson(const PartCache &cache) {
  return llvm::json::Object{
      {"hits", static_cast<int64_t>(cache.getHits())},
      {"misses", static_cast<int64_t>(cache.getMisses())}};
}

llvm::json::Object destroyUsesToJson(const Counters &counters) {
  llvm::json::Object uses;
  for (DestroyKind kind : kDestroyKinds) {
    auto found = counters.destroys.find(kind);
    Counters::DestroyUse use = found == counters.destroys.end()
                                   ? Counters::DestroyUse{}
                                   : found->second;
    uses[destroyName(kind)] = llvm::json::Object{
        {"used", static_cast<int64_t>(use.used)},
        {"unavailable", static_cast<int64_t>(use.unavailable)}};
  }
  return uses;
}

llvm::json::Object repairUsesToJson(const Counters &counters) {
  llvm::json::Object uses;
  for (RepairKind kind : kRepairKinds) {
    auto found = counters.repairs.find(kind);
    unsigned used = found == counters.repairs.end() ? 0 : found->second;
    uses[repairName(kind)] =
        llvm::json::Object{{"used", static_cast<int64_t>(used)}};
  }
  return uses;
}

// A sparse query's work as Main/info.json reports it: the units it answered,
// the budget doublings they took, both per read (KernelCostQuery::SparseStats),
// the keys its archive holds, and its deriver's work. `plans_priced` includes
// the one re-price with steps each answer takes.
llvm::json::Object sparseQueryStatsToJson(const SparseQueryStats &stats) {
  auto count = [](size_t value) { return static_cast<int64_t>(value); };
  const DeriverWork &work = stats.work;
  return llvm::json::Object{
      {"answers", count(stats.reads.answers)},
      {"widened", count(stats.reads.widenings)},
      {"archive_keys", count(stats.archiveKeys)},
      {"work",
       llvm::json::Object{
           {"plans_priced", count(work.plansPriced)},
           {"term_lowerings", count(work.termLowerings)},
           {"relayout_forms", count(work.relayoutForms)},
           {"relayout_sizes", count(work.relayoutSizes)},
           {"table_entries", count(work.tableEntries)},
           {"min_sum_calls", count(work.minSumCalls)},
           {"min_sum_checks", count(work.minSumChecks)},
           {"guard_trips", count(work.guardTrips)},
           {"fallbacks", count(work.fallbacks)},
           {"exact_stops", count(work.exactStops)},
           {"estimate_violations", count(work.estimateViolations)},
           {"seeds_refused", count(work.seedsRefused)},
           {"witnesses_untranslated", count(work.witnessesUntranslated)},
           {"moves_refused", count(work.movesRefused)}}}};
}

// A winner's unit as Main/info.json's `winner_units` lists it: a guide plan
// with its level, or a sparse plan with its source; none for a fixed plan.
// Its location is its body op's, since a clustered kernel takes the location
// of where it was inserted, which several units can share.
std::optional<llvm::json::Object>
winnerUnitToJson(const KernelPart &part, const CostCache::UnitEntry &unit) {
  if (!unit.flatPlan && !unit.segmentPlan)
    return std::nullopt;
  Operation &body = DistributedKernelOp(part.kernel).getBody().front().front();
  llvm::json::Object entry{{"location", mlir::debugString(body.getLoc())},
                           {"cost", *unit.latency}};
  if (unit.flatPlan) {
    entry["plan"] = formatPlan(*unit.flatPlan);
    entry["level"] = unit.level ? llvm::json::Value(int64_t(*unit.level))
                                : llvm::json::Value(nullptr);
    return entry;
  }
  entry["plan"] = *unit.segmentPlan;
  entry["source"] = "sparse";
  return entry;
}

// Writes <root>/Main/info.json once the search has ended. Under guide unit
// plans, `lns.units` holds the mask frontiers' counters and the run columns'
// (RunColumnCache::Counts): `run_keys`, and the requests for a column or one
// of its entries that priced an entry (`columns_priced`) or were answered
// from earlier prices alone (`columns_reused`), over every table and ranking
// of the setup since the context was made, earlier searches in it included.
// Under sparse unit plans it holds the main and median queries' counters
// (sparseQueryStatsToJson).
LogicalResult writeLnsMainInfo(
    ModuleOp module, llvm::StringRef root, unsigned numLogicalAxes,
    const Scored &answer, const Settings &settings, const Counters &counters,
    const PartCache &partCache, const PartCache &medianPartCache,
    const std::optional<FrontierStats> &frontierStats,
    const ChargeStore *chargeStore, const UnitChargeCache *unitChargeCache,
    const std::optional<std::pair<SparseQueryStats, SparseQueryStats>>
        &sparseStats,
    bool finished, const std::optional<llvm::json::Array> &winnerUnits,
    bool accountsMemory, std::optional<uint64_t> capacity, double cpuTotal,
    double wallSeconds) {
  auto stringOrNull = [&](llvm::StringRef name) {
    auto value = module->getAttrOfType<StringAttr>(name);
    return value ? llvm::json::Value(value.getValue())
                 : llvm::json::Value(nullptr);
  };
  llvm::json::Object info;
  info["num_logical_axes"] = static_cast<int64_t>(numLogicalAxes);
  info["input_module_name"] = stringOrNull("distributed.logging_module_name");
  info["commit_or_version"] = stringOrNull("distributed.logging_commit");
  info["best_candidate_uid"] = static_cast<int64_t>(answer.uid);
  info["num_candidates_scored"] = static_cast<int64_t>(counters.plans);
  info["num_candidates_failed"] = static_cast<int64_t>(counters.failed);
  info["lns"] = llvm::json::Object{
      {"budget", static_cast<int64_t>(settings.rollouts)},
      {"rollouts", static_cast<int64_t>(counters.rollouts)},
      {"plans", static_cast<int64_t>(counters.plans)},
      {"walk_ratings", static_cast<int64_t>(counters.walkRatings)},
      {"walk_kept", static_cast<int64_t>(counters.walkKept)},
      {"bad_trials", static_cast<int64_t>(counters.badTrials)},
      {"moves", static_cast<int64_t>(counters.moves)},
      {"met_plan_hits", static_cast<int64_t>(counters.metPlanHits)},
      {"restarts", static_cast<int64_t>(counters.restarts)},
      {"new_bests", static_cast<int64_t>(counters.newBests)},
      {"accepted", static_cast<int64_t>(counters.accepted)},
      {"infeasible", static_cast<int64_t>(counters.infeasible)},
      {"failed", static_cast<int64_t>(counters.failed)},
      {"part_cache", cacheLookupsToJson(partCache)},
      {"median_part_cache", cacheLookupsToJson(medianPartCache)},
      {"destroys", destroyUsesToJson(counters)},
      {"repairs", repairUsesToJson(counters)},
      {"estimates",
       llvm::json::Object{
           {"gains", static_cast<int64_t>(counters.estimates.gains)},
           {"unpriceable",
            static_cast<int64_t>(counters.estimates.unpriceable)}}},
      {"assignment",
       llvm::json::Object{
           {"solved", static_cast<int64_t>(counters.assignment.solved)},
           {"skipped", static_cast<int64_t>(counters.assignment.skipped)},
           {"fallbacks", static_cast<int64_t>(counters.assignment.fallbacks)},
           {"moved", static_cast<int64_t>(counters.assignment.moved)}}},
      {"wall_seconds", wallSeconds},
      {"cpu_seconds", llvm::json::Object{
                          {"moves", counters.cpu.moves},
                          {"heuristics", counters.cpu.heuristics},
                          {"fix", counters.cpu.fix},
                          {"estimates", counters.cpu.estimates},
                          {"binding", counters.cpu.binding},
                          {"parts", counters.cpu.parts},
                          {"events", counters.cpu.events},
                          {"simulation", counters.cpu.simulation},
                          {"walk", counters.cpu.walk},
                          {"logging", counters.cpu.logging},
                          {"total", cpuTotal},
                      }}};
  if (frontierStats) {
    llvm::json::Object &lns = *info.getObject("lns");
    lns["units"] = llvm::json::Object{
        {"frontiers", static_cast<int64_t>(frontierStats->frontiers)},
        {"frontier_solves", static_cast<int64_t>(frontierStats->solves)},
        {"prices", static_cast<int64_t>(frontierStats->prices)},
        {"memo_hits", static_cast<int64_t>(frontierStats->memoHits)},
        {"checks", static_cast<int64_t>(frontierStats->checks)},
        {"widened", static_cast<int64_t>(frontierStats->widened)},
        {"run_keys", static_cast<int64_t>(frontierStats->runColumns.runKeys)},
        {"columns_priced",
         static_cast<int64_t>(frontierStats->runColumns.columnsPriced)},
        {"columns_reused",
         static_cast<int64_t>(frontierStats->runColumns.columnsReused)}};
    (*lns.getObject("cpu_seconds"))["units"] = llvm::json::Object{
        {"stores", frontierStats->storeSeconds + counters.cpu.chargeStores},
        {"frontiers", frontierStats->buildSeconds}};
  }
  if (frontierStats && frontierStats->keys) {
    llvm::json::Object &lns = *info.getObject("lns");
    const DenseKeyCounts &keys = *frontierStats->keys;
    auto count = [](size_t value) { return static_cast<int64_t>(value); };
    lns["keys"] = llvm::json::Object{
        {"terms", count(keys.terms)},
        {"term_signatures", count(keys.termSignatures)},
        {"kernel_texts", count(keys.kernelTexts)},
        {"term_latencies", count(keys.termLatencies)},
        {"relayout_patterns", count(keys.relayoutPatterns)},
        {"relayout_forms", count(keys.relayoutForms)},
        {"relayout_atoms", count(keys.relayoutAtoms)},
        {"relayout_same_axis_patterns", count(keys.relayoutSameAxisPatterns)},
        {"term_conflicts", count(keys.termConflicts)},
        {"relayout_conflicts", count(keys.relayoutConflicts)},
        {"frontier_keys", count(keys.frontierKeys)},
        {"mask_keys", count(keys.maskKeys)}};
  }
  if (chargeStore) {
    llvm::json::Object &lns = *info.getObject("lns");
    const ChargeStats &stats = chargeStore->stats();
    lns["charges"] = llvm::json::Object{
        {"readings", static_cast<int64_t>(stats.readings)},
        {"witnesses", static_cast<int64_t>(stats.witnesses)},
        {"base_cases", static_cast<int64_t>(stats.baseCases)},
        {"solves", static_cast<int64_t>(stats.solves)},
        {"reads", static_cast<int64_t>(stats.reads)},
        {"unreadable", static_cast<int64_t>(stats.unreadable)},
        {"memo_hits", static_cast<int64_t>(unitChargeCache->getHits())},
        {"memo_entries", static_cast<int64_t>(unitChargeCache->getEntries())}};
    (*lns.getObject("cpu_seconds"))["charges"] = counters.cpu.charges;
  }
  if (finished) {
    llvm::json::Object &lns = *info.getObject("lns");
    llvm::json::Array repriced;
    for (const Counters::Repriced &plan : counters.finishing.repriced)
      repriced.push_back(llvm::json::Object{
          {"uid", static_cast<int64_t>(plan.uid)},
          {"search_time", jsonDoubleOrNull(plan.searchTime)},
          {"finish_time", jsonDoubleOrNull(plan.finishTime)}});
    lns["finishing"] = llvm::json::Object{
        {"plans", static_cast<int64_t>(counters.finishing.plans)},
        {"rollouts", static_cast<int64_t>(counters.finishing.rollouts)},
        {"solves", static_cast<int64_t>(counters.finishing.solves)},
        {"widened", static_cast<int64_t>(counters.finishing.widened)},
        {"skipped", static_cast<int64_t>(counters.finishing.skipped)},
        {"repriced", std::move(repriced)},
        {"search_time", jsonDoubleOrNull(answer.record.time)},
        {"finish_time", jsonDoubleOrNull(answer.finalRecord().time)}};
    (*lns.getObject("cpu_seconds"))["finishing"] = counters.cpu.finishing;
  }
  if (sparseStats) {
    llvm::json::Object &lns = *info.getObject("lns");
    llvm::json::Object units = sparseQueryStatsToJson(sparseStats->first);
    units["median"] = sparseQueryStatsToJson(sparseStats->second);
    lns["units"] = std::move(units);
    (*lns.getObject("cpu_seconds"))["units"] =
        llvm::json::Object{{"sparse", sparseStats->first.reads.seconds +
                                          sparseStats->second.reads.seconds}};
  }
  if (winnerUnits)
    (*info.getObject("lns"))["winner_units"] = llvm::json::Array(*winnerUnits);
  if (accountsMemory) {
    llvm::json::Object &lns = *info.getObject("lns");
    lns["memory"] = llvm::json::Object{
        {"capacity", capacity
                         ? llvm::json::Value(static_cast<int64_t>(*capacity))
                         : llvm::json::Value(nullptr)},
        {"checks", static_cast<int64_t>(counters.memory.checks)},
        {"overflowing_rollouts",
         static_cast<int64_t>(counters.memory.overflowingRollouts)},
        {"held_overflow", counters.memory.heldOverflow},
        {"answer_overflow",
         answer.feasible()
             ? llvm::json::Value(static_cast<int64_t>(answer.record.overflow))
             : llvm::json::Value(nullptr)},
        {"screen", settings.memoryScreen == MemoryScreen::Dominance
                       ? "dominance"
                       : "off"},
        {"screened", static_cast<int64_t>(counters.memory.screened)},
        {"screened_again", static_cast<int64_t>(counters.memory.screenedAgain)},
        {"rolled_out_after_screening",
         static_cast<int64_t>(counters.memory.rolledOutAfterScreening)}};
    (*lns.getObject("cpu_seconds"))["memory"] = counters.cpu.memory;
  }

  llvm::SmallString<128> path(root);
  llvm::sys::path::append(path, "Main", "info.json");
  return writeJsonAtomically(module, path, llvm::json::Value(std::move(info)));
}

} // namespace

std::optional<ForcedFault> parseForcedFault(llvm::StringRef text) {
  auto [checkText, phaseText] = text.split('@');
  std::optional<PricingCheck> check =
      llvm::StringSwitch<std::optional<PricingCheck>>(checkText)
          .Case("term-key", PricingCheck::TermKey)
          .Case("relayout-key", PricingCheck::RelayoutKey)
          .Case("tables", PricingCheck::Tables)
          .Case("atom-key", PricingCheck::AtomKey)
          .Case("solve-summary", PricingCheck::SolveSummary)
          .Case("frontier-summary", PricingCheck::FrontierSummary)
          .Case("sparse-reprice", PricingCheck::SparseReprice)
          .Default(std::nullopt);
  if (!check)
    return std::nullopt;
  ForcedFault fault{*check, std::nullopt};
  if (text.contains('@')) {
    fault.phase = llvm::StringSwitch<std::optional<PricingPhase>>(phaseText)
                      .Case("start", PricingPhase::Start)
                      .Case("candidate", PricingPhase::Candidate)
                      .Case("estimate", PricingPhase::Estimate)
                      .Case("finish", PricingPhase::Finish)
                      .Default(std::nullopt);
    if (!fault.phase)
      return std::nullopt;
  }
  return fault;
}

std::optional<std::string> forcedFaultError(const ForcedFault &fault,
                                            const UnitPricing &units,
                                            StartBinding start,
                                            bool movesEstimate) {
  auto anyCheck = [](const AtomKeyOptions &keys) {
    return llvm::is_contained({keys.batchLabels, keys.sameAxis, keys.linkClass,
                               keys.payloadParameter},
                              KeyReduction::Check);
  };
  bool guide = units.plans == UnitPlans::Guide;
  bool sparse = units.plans == UnitPlans::Sparse;
  // The check runs only under its unit plans and mode.
  switch (fault.check) {
  case PricingCheck::TermKey:
    if (!guide || units.termKey != TermKey::Check)
      return "needs unit-plans=guide with path-term-key=check";
    break;
  case PricingCheck::RelayoutKey:
    if (!guide || units.relayoutKey != RelayoutKey::Check)
      return "needs unit-plans=guide with path-relayout-key=check";
    break;
  case PricingCheck::Tables:
    if (!guide || units.tables != TableReuse::Check)
      return "needs unit-plans=guide with path-tables=check";
    break;
  case PricingCheck::SolveSummary:
  case PricingCheck::FrontierSummary:
    if (!guide)
      return "needs unit-plans=guide";
    break;
  case PricingCheck::AtomKey:
    if (!sparse || !anyCheck(units.atomKeys))
      return "needs unit-plans=sparse with atom-key=check";
    break;
  case PricingCheck::SparseReprice:
    if (!sparse)
      return "needs unit-plans=sparse";
    break;
  }
  if (!fault.phase)
    return std::nullopt;
  // The phase prices units only where the search's options have it do so.
  switch (*fault.phase) {
  case PricingPhase::Start:
    if (start == StartBinding::FirstFit)
      return "is confined to the start bindings' assignments, which "
             "binding-start=first-fit doesn't make";
    break;
  case PricingPhase::Candidate:
    break;
  case PricingPhase::Estimate:
    if (!movesEstimate)
      return "is confined to the gain estimates, which no destroy or repair "
             "of lns-destroys and lns-repairs makes";
    if (guide && units.estimates == UnitEstimates::None)
      return "is confined to the gain estimates, which price no unit under "
             "unit-estimates=none";
    break;
  case PricingPhase::Finish:
    if (!guide)
      return "is confined to the finishing phase, which only unit-plans=guide "
             "has";
    break;
  }
  // Under guide, the start bindings and the candidates price units from mask
  // frontiers, the estimates from the charge store's solves and the finishing
  // phase by solving them: only the first two build frontiers, and only the
  // last solves units for their price.
  bool buildsFrontiers = fault.phase == PricingPhase::Start ||
                         fault.phase == PricingPhase::Candidate;
  if (fault.check == PricingCheck::FrontierSummary && !buildsFrontiers)
    return "is met only where frontiers are built, by the start bindings and "
           "the candidates";
  if (fault.check == PricingCheck::SolveSummary &&
      fault.phase != PricingPhase::Finish)
    return "is met only in the finishing phase, the only one that solves "
           "units";
  return std::nullopt;
}

std::optional<StartBinding> parseStartBinding(llvm::StringRef text) {
  if (text == "assignment")
    return StartBinding::Assignment;
  if (text == "first-fit")
    return StartBinding::FirstFit;
  return std::nullopt;
}

std::optional<MemoryScreen> parseMemoryScreen(llvm::StringRef text) {
  if (text == "dominance")
    return MemoryScreen::Dominance;
  if (text == "off")
    return MemoryScreen::Off;
  return std::nullopt;
}

bool searchBetter(const Scored &a, const Scored *b) {
  if (!b)
    return true;
  auto tier = [](const Scored &scored) {
    return scored.feasible() ? 2 : scored.screened ? 0 : 1;
  };
  if (tier(a) != tier(*b))
    return tier(a) > tier(*b);
  return a.feasible() && better(a.record, b->record);
}

//===----------------------------------------------------------------------===//
// Evaluator
//===----------------------------------------------------------------------===//

namespace {

// The guide stores' options under UnitPlans::Guide. The frontiers and the
// charge store ask with the same options, so whichever builds a guide store
// first builds it with the search's `prune`, `relayoutKey`, `tables` and
// `termKey` (GuideStore::get keeps a store's build options).
StoreOptions searchStoreOptions(const UnitPricing &units) {
  StoreOptions options;
  options.prune = units.prune;
  options.relayoutKey = units.relayoutKey;
  options.tables = units.tables;
  options.termKey = units.termKey;
  return options;
}

// The search's one MaskFrontiers under UnitPlans::Guide, null otherwise. It
// derives each unit's key on every price: the part cache reads one unit op
// under one contract per placement of its key axes.
std::unique_ptr<MaskFrontiers> searchFrontiers(const CostSetup &setup,
                                               const UnitPricing &units) {
  if (units.plans != UnitPlans::Guide)
    return nullptr;
  FrontierOptions options = units.frontier;
  options.keepUnitKeys = false;
  return std::make_unique<MaskFrontiers>(setup, searchStoreOptions(units),
                                         options);
}

} // namespace

Evaluator::Evaluator(ModuleOp module, DigitProgram program,
                     std::shared_ptr<LeafFactors> factors,
                     PreparedProgram prepared, ProgramOrder order,
                     Machine machine, llvm::StringRef dumpKernelModulesTo,
                     bool failOnBadCandidate, PartCacheMode partCacheMode,
                     const UnitPricing &units, const PartsCheck &partsCheck)
    : module(module), program(std::move(program)), factors(std::move(factors)),
      prepared(std::move(prepared)),
      frontiers(searchFrontiers(this->prepared.setup, units)),
      query(this->prepared.setup, dumpKernelModulesTo, units.plans,
            /*checkUnitPrices=*/units.plans == UnitPlans::Sparse &&
                units.checkUnitPrices,
            GuideUnitOptions{units.budgetDoublings, units.finishLevel,
                             frontiers.get()},
            SparseUnitOptions{units.budgetDoublings}),
      medianPrepared(preparedAtMedianLink(this->prepared)),
      medianQuery(medianPrepared.setup, medianPrepared.meshParams,
                  dumpKernelModulesTo, units.plans,
                  GuideUnitOptions{units.budgetDoublings, units.finishLevel,
                                   frontiers.get()},
                  SparseUnitOptions{units.budgetDoublings}),
      order(std::move(order)),
      axesOfSteps(stepAxes(this->order, this->program)),
      machine(std::move(machine)),
      opAxes(OpAxes::build(this->prepared, this->order, this->program)),
      partCache(this->prepared, query, this->program, opAxes, partCacheMode),
      medianPartCache(medianPrepared, medianQuery, this->program, opAxes,
                      partCacheMode),
      unitPlans(units.plans), failOnBadCandidate(failOnBadCandidate),
      partsCheck(partsCheck), forcedFault(units.forcedFault) {
  partCache.shareLinkFreeParts(medianPartCache);
  if (units.plans == UnitPlans::Guide || units.plans == UnitPlans::Sparse) {
    faultSource = getTermPricer(this->prepared.setup,
                                /*dumpKernelModulesTo=*/"");
    faultsBefore = faultSource->pricingFaults().size();
    // The median query differs only in its links, so its pricing's faults
    // land in the same list.
    assert(getTermPricer(medianPrepared.setup, /*dumpKernelModulesTo=*/"") ==
               faultSource &&
           "both queries price through the setup's one TermPricer");
  }
  assert((!forcedFault || faultSource) &&
         "a fault is forced only where pricing has checks");
  setPhase(std::nullopt);
  programHasUnits = llvm::any_of(
      this->prepared.kernels, [](const PreparedProgram::Kernel &kernel) {
        return kernel.op->hasAttr(kDerivationUnitAttrName);
      });
  if (units.plans == UnitPlans::Sparse) {
    DeriverOptions options;
    options.keys = units.atomKeys;
    deriver = std::make_unique<SparseDeriver>(query, options);
    archive = std::make_unique<SparseArchive>(*deriver);
    query.setSparseArchive(*archive);
    medianDeriver = std::make_unique<SparseDeriver>(medianQuery, options);
    medianArchive = std::make_unique<SparseArchive>(*medianDeriver);
    medianQuery.setSparseArchive(*medianArchive);
  }
  if (units.plans == UnitPlans::Guide) {
    // Solve mode, at the mesh's own links, as the lowering prices the plan.
    finishQuery = std::make_unique<KernelCostQuery>(
        this->prepared.setup, dumpKernelModulesTo, UnitPlans::Guide,
        /*checkUnitPrices=*/units.frontier.check,
        GuideUnitOptions{units.budgetDoublings, units.finishLevel, nullptr,
                         units.prune, units.relayoutKey, units.tables,
                         units.termKey});
    finishPartCache = std::make_unique<PartCache>(
        this->prepared, *finishQuery, this->program, opAxes, partCacheMode);
    finishPartCache->reuseLinkFreePartsOf(partCache);
    if (units.estimates == UnitEstimates::Charges) {
      chargeStore = std::make_unique<ChargeStore>(
          this->prepared.setup, this->machine, searchStoreOptions(units),
          units.budgetDoublings);
      unitChargeCache = std::make_unique<UnitChargeCache>(
          medianPrepared, this->program, opAxes, partCacheMode);
    }
  }
  if (auto root = module->getAttrOfType<StringAttr>("distributed.logging_root"))
    loggingRoot = root.getValue().str();
}

Evaluator::~Evaluator() {
  if (forcedFault)
    faultSource->setForcedFault(std::nullopt);
}

void Evaluator::setPhase(std::optional<PricingPhase> phase) {
  this->phase = phase;
  if (!forcedFault)
    return;
  bool forced = !forcedFault->phase || forcedFault->phase == phase;
  faultSource->setForcedFault(forced ? std::optional(forcedFault->check)
                                     : std::nullopt);
}

Evaluator::PhaseScope::PhaseScope(Evaluator &evaluator, PricingPhase phase)
    : evaluator(evaluator), enclosing(evaluator.phase) {
  evaluator.setPhase(phase);
}

Evaluator::PhaseScope::~PhaseScope() { evaluator.setPhase(enclosing); }

LogicalResult Evaluator::checkUnitPricing(llvm::StringRef noticedAfter) {
  auto emitFault = [&]() {
    return mlir::emitError(module.getLoc())
           << "distributed-search-strategies: the pricing is at fault "
              "(noticed after "
           << noticedAfter << "): ";
  };
  if (faultSource && faultSource->pricingFaults().size() > faultsBefore)
    return emitFault() << faultSource->pricingFaults()[faultsBefore];
  if (const std::optional<std::string> &failure = query.checkFailure())
    return emitFault() << "a unit priced for the search: " << *failure;
  if (frontiers && frontiers->checkFailure())
    return emitFault() << "frontier-check: " << *frontiers->checkFailure();
  if (finishQuery && finishQuery->checkFailure())
    return emitFault() << "frontier-check: a unit solved for the finishing "
                          "phase: "
                       << *finishQuery->checkFailure();
  return success();
}

FailureOr<std::unique_ptr<Evaluator>>
Evaluator::build(ModuleOp module, llvm::StringRef dumpKernelModulesTo,
                 bool failOnBadCandidate, PartCacheMode partCacheMode,
                 const UnitPricing &units, const PartsCheck &partsCheck,
                 const MemoryOptions &memory) {
  FailureOr<DigitProgram> program = DigitProgram::build(module);
  if (failed(program))
    return failure();
  // Built before the prepared program, as it adds the module's
  // GetPhysicalMeshAxes when CSE has removed it.
  auto factors = std::make_shared<LeafFactors>(module, *program);
  FailureOr<PreparedProgram> prepared = PreparedProgram::build(module);
  if (failed(prepared))
    return failure();
  FailureOr<ProgramOrder> order = ProgramOrder::build(module);
  if (failed(order))
    return failure();
  // DigitProgram::build has checked that the mesh is unique.
  MachineOptions machineOptions;
  machineOptions.capacity = memory.capacity;
  Machine machine =
      Machine::build(*findUniquePhysicalMesh(module), *program, machineOptions);
  std::unique_ptr<Evaluator> evaluator(new Evaluator(
      module, std::move(*program), std::move(factors), std::move(*prepared),
      std::move(*order), std::move(machine), dumpKernelModulesTo,
      failOnBadCandidate, partCacheMode, units, partsCheck));
  evaluator->memoryCheck = memory.check;
  if (evaluator->machine.capacity || memory.check) {
    CpuTimer timer(evaluator->memoryBuildSeconds);
    FailureOr<MemoryAccount> account = MemoryAccount::build(
        module, evaluator->order, evaluator->program, evaluator->axesOfSteps);
    if (failed(account))
      return failure();
    evaluator->memoryAccount = std::move(*account);
  }
  return evaluator;
}

FailureOr<Evaluator::Priced> Evaluator::price(PartCache &cache,
                                              const Plan &plan,
                                              llvm::ArrayRef<unsigned> binding,
                                              double &partsCpu,
                                              double &eventsCpu) {
  bool finishing = &cache == finishPartCache.get();
  PhaseScope pricing(*this, finishing ? PricingPhase::Finish
                                      : PricingPhase::Candidate);
  Priced priced;
  std::optional<std::string> refusal;
  {
    CpuTimer timer(partsCpu);
    priced.decisions = leafBindingsOf(program, plan, binding, *factors);
    LeafBindings view = leafBindingsView(priced.decisions);
    ErrorCollector errors(module.getContext(),
                          "the plan's parts can't be read");
    FailureOr<LeafPartsView> read = cache.read(plan, binding, view);
    if (failed(read)) {
      priced.readError = errors.str();
      priced.badReason = priced.readError;
    } else {
      priced.parts = std::move(*read);
    }
  }
  // Emitted outside the collector above: a pricing fault, or a cache or a
  // frontier price that disagrees with a fresh read, is a fault of the search
  // itself rather than of the plan.
  if (failed(checkUnitPricing(finishing ? "a finishing re-price"
                                        : "pricing a candidate's parts")))
    return failure();
  if (const std::optional<std::string> &mismatch = cache.checkFailure())
    return mlir::emitError(module.getLoc())
           << "distributed-search-strategies: " << *mismatch;
  // The parts tell a refused unit, which makes the plan infeasible, from a
  // part that can't be priced for another reason, which is a bad candidate
  // and takes precedence. Under the fixed plan every unit rejection is a
  // refusal; under the guide or the sparse deriver only a budget below the
  // unit's tile is (UnitEntry::refused): a plan that doesn't fit its budget
  // widens it.
  bool fixedUnits = query.getUnitPlans() == UnitPlans::Fixed;
  if (priced.parts) {
    for (const LeafPartsView::Kernel &kernel : priced.parts->kernels()) {
      const KernelPart &part = *kernel.part;
      if (part.cost.latency)
        continue;
      std::string reason = "kernel at " + debugString(part.kernel->getLoc()) +
                           " can't be priced: " + part.cost.rejection;
      if (part.cost.unit && (fixedUnits || part.cost.unit->refused)) {
        if (!refusal)
          refusal = std::move(reason);
      } else if (!priced.badReason) {
        priced.badReason = std::move(reason);
      }
    }
    for (const LeafPartsView::Edge &edge : priced.parts->edges())
      if (edge.part && !edge.part->cost && !priced.badReason)
        priced.badReason = "collective at " +
                           debugString(edge.part->collective->getLoc()) +
                           " can't be planned: " + edge.part->unplannable;
  }

  // A binding that can't run gets an empty, infeasible event list, whose
  // rollout has the infeasible form.
  if (priced.badReason) {
    priced.events.infeasible = priced.badReason;
  } else if (refusal) {
    priced.events.infeasible = std::move(refusal);
  } else {
    CpuTimer timer(eventsCpu);
    priced.events = boundEvents(order, *priced.parts, machine);
  }
  return priced;
}

FailureOr<const Scored *>
Evaluator::evaluate(const Plan &plan, std::optional<unsigned> parentUid,
                    function_ref<FailureOr<Binding>(const Plan &)> bind,
                    bool walk, Counters &counters,
                    const SearchProgress &progress,
                    std::optional<uint64_t> knownOverflow,
                    std::optional<unsigned> reservedUid) {
  assert(!legality(program, plan) && "only legal plans are evaluated");
  PlanId id = planId(plan);
  if (auto found = memo.find(id); found != memo.end()) {
    ++counters.metPlanHits;
    return &found->second;
  }

  ++counters.plans;
  Scored scored{plan, {}, {}, {}, reservedUid ? *reservedUid : reserveUid(),
                parentUid};
  {
    CpuTimer timer(counters.cpu.binding);
    FailureOr<Binding> start = bind(plan);
    if (failed(start))
      return failure();
    scored.binding = std::move(*start);
  }

  // The plan's overflow, under a capacity: the same at every binding, so
  // computed once.
  std::optional<uint64_t> overflow;
  if (machine.capacity)
    overflow = knownOverflow ? *knownOverflow : accountOverflow(plan, counters);

  // Every rollout, the start's and the walk's trials, counts toward the
  // budget.
  auto rollOut = [&](const EventList &events) -> FailureOr<CostRecord> {
    ++counters.rollouts;
    FailureOr<CostRecord> record = [&] {
      CpuTimer timer(counters.cpu.simulation);
      return rollout(events, machine,
                     [&] { return mlir::emitError(module.getLoc()); });
    }();
    if (succeeded(record) && overflow && !record->infeasible) {
      record->overflow = *overflow;
      if (*overflow > 0)
        ++counters.memory.overflowingRollouts;
    }
    return record;
  };

  FailureOr<Priced> pricedStart = price(
      partCache, plan, scored.binding, counters.cpu.parts, counters.cpu.events);
  if (failed(pricedStart))
    return failure();
  Priced &start = *pricedStart;
  // A bad candidate is rolled out as infeasible too, so that under
  // fail-on-bad-candidate its log is written before the search fails.
  FailureOr<CostRecord> startRecord = rollOut(start.events);
  if (failed(startRecord))
    return failure();
  scored.record = *startRecord;
  scored.startTime = startRecord->time;

  // The walk reads its ratings' parts with the same classification as the
  // start: a refused or, with fail-on-bad-candidate off, bad binding rates
  // infinite; a bad one under fail-on-bad-candidate fails the search. An
  // infeasible start, or a plan without groups, is not walked.
  const Priced *record = &start;
  std::optional<Priced> walked;
  if (walk && !plan.groups.empty() && !startRecord->infeasible) {
    // cpu.walk is the walk's time less its rollouts' simulation.
    double walkCpu = 0;
    double simulationBefore = counters.cpu.simulation;
    FailureOr<WalkResult> result;
    {
      CpuTimer timer(walkCpu);
      // The ratings' reads are part of walkCpu; this only absorbs price's
      // charges.
      double ratingCpu = 0;
      auto priceTrial =
          [&](llvm::ArrayRef<unsigned> binding) -> FailureOr<EventList> {
        FailureOr<Priced> priced =
            price(partCache, plan, binding, ratingCpu, ratingCpu);
        if (failed(priced))
          return failure();
        Priced &trial = *priced;
        if (!trial.badReason)
          return std::move(trial.events);
        if (failOnBadCandidate) {
          std::string bound;
          llvm::raw_string_ostream stream(bound);
          stream << "[";
          llvm::interleaveComma(binding, stream);
          stream << "]";
          mlir::emitError(module.getLoc())
              << "distributed-search-strategies: lns candidate " << scored.uid
              << " (plan " << formatGroups(plan.groups) << ") can't be priced "
              << "at walk binding " << bound << ": " << *trial.badReason
              << "; failing outright because fail-on-bad-candidate is set";
          return failure();
        }
        ++counters.badTrials;
        return std::move(trial.events);
      };
      auto rollOutTrial = [&](llvm::ArrayRef<unsigned>, const EventList &events)
          -> FailureOr<CostRecord> { return rollOut(events); };
      result = mcpWalk(program, machine, plan, scored.binding, start.events,
                       *startRecord, WalkHooks{priceTrial, rollOutTrial});
    }
    counters.cpu.walk += walkCpu - (counters.cpu.simulation - simulationBefore);
    if (failed(result))
      return failure();
    counters.walkRatings += result->ratings;
    scored.rollouts += result->trials.size();
    for (const WalkTrial &trial : result->trials)
      counters.walkKept += trial.kept;
    if (result->binding != scored.binding) {
      scored.binding = result->binding;
      scored.record = result->record;
      // The record binding's parts, read once more for the log and the sum
      // of the parts; the walk kept only its events.
      FailureOr<Priced> recordPriced =
          price(partCache, plan, scored.binding, counters.cpu.parts,
                counters.cpu.events);
      if (failed(recordPriced))
        return failure();
      walked = std::move(*recordPriced);
      record = &*walked;
    }
  }
  if (record->parts)
    scored.sumOfParts = sumLeafCost(*record->parts);

  if (memoryCheck && record->parts) {
    CpuTimer timer(counters.cpu.memory);
    ++counters.memory.checks;
    llvm::SmallVector<std::string> mismatches =
        describeMemoryMismatch(*memoryAccount, order, plan, *record->parts);
    if (!mismatches.empty()) {
      InFlightDiagnostic diagnostic = mlir::emitError(module.getLoc());
      diagnostic << "distributed-search-strategies: memory-check: lns "
                    "candidate "
                 << scored.uid << " (plan " << formatGroups(id.groups)
                 << ") at binding [";
      llvm::interleaveComma(scored.binding, diagnostic);
      diagnostic << "]: " << llvm::join(mismatches, "; ");
      return failure();
    }
  }

  // Checked before the log is written, so that a mismatched plan is logged as
  // infeasible (or, under fail-on-bad-candidate, logged before the search
  // fails).
  std::string partsMismatch;
  if (partsCheck.plans > 0 && scored.feasible()) {
    assert(record->parts && "a feasible record's parts were read");
    --partsCheck.plans;
    partsMismatch =
        checkPlanParts(scored, record->parts->materialize(), record->decisions);
    // Given the record a rollout gives an infeasible plan, so it ranks after
    // every feasible one.
    if (!partsMismatch.empty() && !failOnBadCandidate) {
      CostRecord mismatched;
      mismatched.time = std::numeric_limits<double>::infinity();
      mismatched.overflow = std::numeric_limits<uint64_t>::max();
      mismatched.infeasible = "check-parts: " + partsMismatch;
      scored.record = std::move(mismatched);
    }
  }

  if (loggingRoot) {
    CpuTimer timer(counters.cpu.logging);
    std::optional<LeafParts> parts;
    if (record->parts)
      parts = record->parts->materialize();
    if (failed(writeLnsCandidateLog(
            module, *loggingRoot, scored, record->decisions,
            parts ? &*parts : nullptr, record->readError, progress,
            memoryAccount.has_value())))
      return failure();
  }

  // Under fail-on-bad-candidate, a bad candidate's first error says why; this
  // second one fails the search and says where its parts are.
  auto failOutright = [&]() -> FailureOr<const Scored *> {
    InFlightDiagnostic diagnostic = mlir::emitError(module.getLoc());
    diagnostic << "distributed-search-strategies: failing outright because "
                  "fail-on-bad-candidate is set and lns candidate "
               << scored.uid << " failed; ";
    if (loggingRoot) {
      diagnostic << "its log is in "
                 << candidateLogDir(*loggingRoot, scored.uid);
    } else {
      diagnostic << "rerun with --set-distributed-logging=root=<dir> to get "
                    "its parts";
    }
    return failure();
  };
  // The errors are on a bare location, since an op-based error would attach
  // the whole module as a note.
  if (start.badReason) {
    if (failOnBadCandidate) {
      mlir::emitError(module.getLoc())
          << "distributed-search-strategies: lns candidate " << scored.uid
          << " (plan " << formatGroups(id.groups)
          << ") can't be priced: " << *start.badReason;
      return failOutright();
    }
    ++counters.failed;
  }
  if (!partsMismatch.empty()) {
    InFlightDiagnostic diagnostic = failOnBadCandidate
                                        ? mlir::emitError(module.getLoc())
                                        : mlir::emitWarning(module.getLoc());
    diagnostic << "distributed-search-strategies: check-parts mismatch for "
                  "lns candidate "
               << scored.uid << " (plan " << formatGroups(id.groups)
               << "): " << partsMismatch;
    if (failOnBadCandidate) {
      diagnostic.report();
      return failOutright();
    }
    ++counters.failed;
  }
  if (scored.record.infeasible) {
    ++counters.infeasible;
    if (!firstInfeasible)
      firstInfeasible = scored.record.infeasible;
  }
  return &memo.emplace(std::move(id), std::move(scored)).first->second;
}

bool Evaluator::met(const Plan &plan) const {
  return memo.count(planId(plan)) > 0;
}

uint64_t Evaluator::accountOverflow(const Plan &plan, Counters &counters) {
  CpuTimer timer(counters.cpu.memory);
  return memoryOverflow(memoryAccount->held(plan), *machine.capacity);
}

LogicalResult Evaluator::emitEstimateCheckFailure() {
  if (failed(checkUnitPricing("a gain estimate")))
    return failure();
  if (unitChargeCache && unitChargeCache->checkFailure())
    return mlir::emitError(module.getLoc()) << "distributed-search-strategies: "
                                            << *unitChargeCache->checkFailure();
  assert(medianPartCache.checkFailure() &&
         "a median read fails only on a check difference");
  return mlir::emitError(module.getLoc())
         << "distributed-search-strategies: at the median link, "
         << *medianPartCache.checkFailure();
}

FailureOr<Binding> Evaluator::startBinding(const Plan &plan, StartBinding start,
                                           Counters &counters) {
  if (start == StartBinding::FirstFit)
    return firstFitBinding(program, plan);
  FailureOr<Assignment> assignment = [&] {
    PhaseScope assigning(*this, PricingPhase::Start);
    return assign(program, *factors, order, machine, medianPartCache, plan,
                  /*skipAlikeLinks=*/true);
  }();
  // The assignment falls back to first-fit on a unit the median query
  // rejects, so a fault met there would otherwise go unseen until the next
  // price.
  if (failed(checkUnitPricing("a start binding's assignment")))
    return failure();
  if (failed(assignment))
    return emitEstimateCheckFailure();
  switch (assignment->kind) {
  case Assignment::Kind::Solved:
    ++counters.assignment.solved;
    if (assignment->binding != assignment->firstFit)
      ++counters.assignment.moved;
    break;
  case Assignment::Kind::Skipped:
    ++counters.assignment.skipped;
    break;
  case Assignment::Kind::Fallback:
    ++counters.assignment.fallbacks;
    break;
  }
  return std::move(assignment->binding);
}

FailureOr<EventList> Evaluator::events(const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding) {
  // The caller times the read; this only absorbs price's charges.
  double cpu = 0;
  FailureOr<Priced> priced = price(partCache, plan, binding, cpu, cpu);
  if (failed(priced))
    return failure();
  return std::move(priced->events);
}

std::vector<const Scored *> Evaluator::feasiblePlans() const {
  std::vector<const Scored *> plans;
  for (const auto &[id, scored] : memo)
    if (scored.feasible())
      plans.push_back(&scored);
  return plans;
}

FailureOr<const Scored *> Evaluator::finishPrice(const Scored &scored,
                                                 Counters &counters) {
  assert(finishes() && "only a guide search finishes");
  Scored &entry = memo.at(planId(scored.plan));
  // The caller times the phase; this only absorbs price's charges.
  double cpu = 0;
  FailureOr<Priced> priced =
      price(*finishPartCache, entry.plan, entry.binding, cpu, cpu);
  if (failed(priced))
    return failure();
  if (priced->badReason) {
    if (failOnBadCandidate)
      return mlir::emitError(module.getLoc())
             << "distributed-search-strategies: lns candidate " << entry.uid
             << " (plan " << formatGroups(entry.plan.groups)
             << ") can't be priced in the finishing phase: "
             << *priced->badReason
             << "; failing outright because fail-on-bad-candidate is set";
    ++counters.failed;
  }
  ++counters.rollouts;
  ++counters.finishing.rollouts;
  FailureOr<CostRecord> record = rollout(priced->events, machine, [&] {
    return mlir::emitError(module.getLoc());
  });
  if (failed(record))
    return failure();
  // Finishing re-prices units, which changes no tile, so the plan's overflow
  // stands.
  if (!record->infeasible)
    record->overflow = entry.record.overflow;
  entry.finishRecord = std::move(*record);
  return &entry;
}

FailureOr<LeafParts> Evaluator::answerParts(const Scored &scored) {
  PartCache &cache = finishes() ? *finishPartCache : partCache;
  AxisDecisions decisions =
      leafBindingsOf(program, scored.plan, scored.binding, *factors);
  FailureOr<LeafPartsView> parts = [&] {
    PhaseScope reading(*this, finishes() ? PricingPhase::Finish
                                         : PricingPhase::Candidate);
    return cache.read(scored.plan, scored.binding, leafBindingsView(decisions));
  }();
  if (failed(checkUnitPricing("reading the answer's parts")))
    return failure();
  if (failed(parts)) {
    if (cache.checkFailure())
      return mlir::emitError(module.getLoc())
             << "distributed-search-strategies: " << *cache.checkFailure();
    return failure();
  }
  return parts->materialize();
}

std::string Evaluator::checkPlanParts(const Scored &scored,
                                      const LeafParts &parts,
                                      const AxisDecisions &decisions) {
  assert(unitPlans != UnitPlans::Guide &&
         "check-parts can't read the guide's units");
  if (unitPlans == UnitPlans::Sparse)
    keepSparseAnswers(scored, parts);
  PartsCheckOutcome outcome = checkCandidateParts(
      module, decisions, factors, parts, query, partsCheck.options, scored.uid);
  // A limit of the lowering, not a difference in the pricing, so the plan
  // stays a candidate.
  if (outcome.unchecked)
    mlir::emitWarning(module.getLoc())
        << "distributed-search-strategies: check-parts can't check lns "
           "candidate "
        << scored.uid << " (plan " << formatGroups(planId(scored.plan).groups)
        << "): its units can't be manifested: " << *outcome.unchecked;
  return outcome.mismatch;
}

void Evaluator::keepSparseAnswers(const Scored &scored,
                                  const LeafParts &parts) {
  assert(archive && "only a sparse search keeps its answers");
  AxisDecisions decisions =
      leafBindingsOf(program, scored.plan, scored.binding, *factors);
  LeafBindings view = leafBindingsView(decisions);
  for (const KernelPart &part : parts.kernels) {
    if (!part.cost.unit || !part.cost.unit->segmentPlan)
      continue;
    FailureOr<KernelReading> reading =
        meshFromKernel(part.kernel, leafResolver(view), prepared.setup.mesh);
    assert(succeeded(reading) && "the answer's parts were read at its binding");
    query.keepSparseAnswer(part.kernel, *reading, *part.cost.unit);
  }
}

std::optional<std::pair<SparseQueryStats, SparseQueryStats>>
Evaluator::getSparseStats() const {
  if (!archive)
    return std::nullopt;
  auto statsOf = [](const KernelCostQuery &query, const SparseDeriver &deriver,
                    const SparseArchive &archive) {
    return SparseQueryStats{query.getSparseStats(), deriver.work(),
                            archive.size()};
  };
  return std::make_pair(statsOf(query, *deriver, *archive),
                        statsOf(medianQuery, *medianDeriver, *medianArchive));
}

AxisDecisions Evaluator::decisions(const Scored &scored) {
  return leafBindingsOf(program, scored.plan, scored.binding, *factors);
}

//===----------------------------------------------------------------------===//
// SearchCore
//===----------------------------------------------------------------------===//

SearchCore::SearchCore(const Settings &settings, Evaluator &evaluator)
    : settings(settings), evaluator(evaluator), rng(settings.seed),
      neighborhoods(
          kernelNeighborhoods(evaluator.getOrder(), evaluator.getStepAxes())) {
  assert(!settings.destroys.empty() && !settings.repairs.empty() &&
         "the option check refuses empty operator lists");
}

unsigned SearchCore::uniform(unsigned low, unsigned high) {
  return lns::uniform(rng, low, high);
}

FailureOr<const Scored *>
SearchCore::evaluate(const Plan &plan, std::optional<unsigned> parentUid,
                     std::optional<uint64_t> knownOverflow,
                     std::optional<unsigned> reservedUid) {
  return evaluator.evaluate(
      plan, parentUid, [&](const Plan &toBind) { return bind(toBind); },
      settings.walk, counters, SearchProgress{startTime, best}, knownOverflow,
      reservedUid);
}

FailureOr<Binding> SearchCore::bind(const Plan &plan) {
  return evaluator.startBinding(plan, settings.start, counters);
}

FailureOr<const Scored *>
SearchCore::evaluateScreened(std::map<PlanId, Scored>::iterator found) {
  ++counters.memory.rolledOutAfterScreening;
  Scored standIn = std::move(found->second);
  screenedPlans.erase(found);
  return evaluate(standIn.plan, standIn.parentUid, standIn.record.overflow,
                  standIn.uid);
}

FailureOr<const Scored *> SearchCore::evaluateEntry(const Plan &plan) {
  if (auto found = screenedPlans.find(planId(plan));
      found != screenedPlans.end())
    return evaluateScreened(found);
  return evaluate(plan, std::nullopt);
}

std::optional<uint64_t> SearchCore::overflowBar(const Scored &parent) const {
  // An infeasible parent loses to every feasible child, so none is screened.
  if (!evaluator.getMachine().capacity ||
      settings.memoryScreen != MemoryScreen::Dominance || !parent.feasible())
    return std::nullopt;
  return parent.record.overflow;
}

FailureOr<const Scored *> SearchCore::screen(const Plan &child,
                                             const Scored &parent) {
  std::optional<uint64_t> bar = overflowBar(parent);
  if (auto found = screenedPlans.find(planId(child));
      found != screenedPlans.end()) {
    if (bar && found->second.record.overflow > *bar) {
      ++counters.memory.screenedAgain;
      return &found->second;
    }
    return evaluateScreened(found);
  }
  if (!bar || evaluator.met(child))
    return evaluate(child, parent.uid);
  uint64_t overflow = evaluator.accountOverflow(child, counters);
  if (overflow <= *bar)
    return evaluate(child, parent.uid, overflow);
  ++counters.memory.screened;
  PlanId id = planId(child);
  Scored standIn{child, {}, {}, {}, evaluator.reserveUid(), parent.uid};
  standIn.screened = true;
  standIn.record.time = std::numeric_limits<double>::infinity();
  standIn.record.overflow = overflow;
  standIn.rollouts = 0;
  return &screenedPlans.emplace(std::move(id), std::move(standIn))
              .first->second;
}

Plan SearchCore::startPlan() { return Plan{}; }

Plan SearchCore::restartPlan() {
  unsigned digits = 0;
  for (const LogicalAxis &axis : evaluator.getProgram().axes)
    digits += axis.primes.size();
  return randomRepair(evaluator.getProgram(), Plan{}, digits, rng);
}

FailureOr<Draft> SearchCore::drawDestroy(const Scored &current) {
  // A single kind left is taken without a random draw, so a search with one
  // destroy enabled spends its random numbers only on the size and the destroy.
  llvm::SmallVector<DestroyKind> choices = settings.destroys;
  DestroyKind kind;
  while (true) {
    assert(!choices.empty() && "some enabled destroy is always available");
    unsigned index = choices.size() == 1 ? 0 : uniform(0, choices.size() - 1);
    kind = choices[index];
    FailureOr<bool> usable = available(kind, current);
    if (failed(usable))
      return failure();
    if (*usable)
      break;
    ++counters.destroys[kind].unavailable;
    choices.erase(choices.begin() + index);
  }
  ++counters.destroys[kind].used;

  unsigned sharded = shardedDigits(current.plan).size();
  unsigned largest = std::max(
      1u, unsigned(std::floor(settings.destroyFraction * double(sharded))));
  unsigned size = uniform(1, largest);
  return destroy(kind, current, size);
}

FailureOr<bool> SearchCore::available(DestroyKind kind, const Scored &current) {
  if (destroyAlwaysAvailable(kind))
    return true;
  if (kind == DestroyKind::Opportunity)
    return !opportunityDigits(evaluator.getProgram(), current.plan).empty();
  assert(kind == DestroyKind::Fix && "opportunity and fix are conditional");
  // An infeasible plan has no model time to gain on.
  if (!current.feasible())
    return false;
  FailureOr<const FixRanking *> ranking = fixesOf(current);
  if (failed(ranking))
    return failure();
  return !(*ranking)->fixes.empty();
}

FailureOr<Draft> SearchCore::destroy(DestroyKind kind, const Scored &current,
                                     unsigned size) {
  auto netOf = [&]() -> FailureOr<DigitScores> {
    FailureOr<const Heuristics *> scores = heuristicsOf(current);
    if (failed(scores))
      return failure();
    return netScores(**scores);
  };
  switch (kind) {
  case DestroyKind::Random:
    return randomDestroy(current.plan, current.binding, size, rng);
  case DestroyKind::Blamed: {
    if (!current.feasible())
      return randomDestroy(current.plan, current.binding, size, rng);
    FailureOr<DigitScores> net = netOf();
    if (failed(net))
      return failure();
    return blamedDestroy(current.plan, current.binding, *net, size,
                         settings.biasedPickPower, rng);
  }
  case DestroyKind::Opportunity:
    if (!current.feasible())
      return randomDestroy(current.plan, current.binding, size, rng);
    return opportunityDestroy(current);
  case DestroyKind::ColorGroup:
    return colorGroupDestroy(current.plan, current.binding, rng);
  case DestroyKind::OperatorNeighborhood:
    return operatorNeighborhoodDestroy(current.plan, current.binding,
                                       neighborhoods, rng);
  case DestroyKind::Fix: {
    // `available` ranked current's exchanges, so this reads the cache.
    FailureOr<const FixRanking *> ranking = fixesOf(current);
    if (failed(ranking))
      return failure();
    const std::vector<RankedFix> &fixes = (*ranking)->fixes;
    assert(!fixes.empty() && "fix is drawn only when an exchange scores");
    const KempeMove &move =
        fixes[biasedPick(rng, fixes.size(), settings.biasedPickPower)].move;
    unsigned extra = size > move.chainSize() ? size - move.chainSize() : 0;
    if (extra == 0)
      return fixDestroy(current.plan, current.binding, move, 0, nullptr);
    FailureOr<DigitScores> net = netOf();
    if (failed(net))
      return failure();
    return fixDestroy(current.plan, current.binding, move, extra, &*net);
  }
  }
  llvm_unreachable("unknown destroy kind");
}

FailureOr<Draft> SearchCore::opportunityDestroy(const Scored &current) {
  FailureOr<const Heuristics *> scores = heuristicsOf(current);
  if (failed(scores))
    return failure();
  DigitScores net = netScores(**scores);
  std::vector<std::pair<Digit, Opportunity>> ranked;
  {
    EstimateTimer timer(counters, evaluator.getChargeStore());
    Evaluator::PhaseScope estimating(evaluator, PricingPhase::Estimate);
    EstimateSources sources = estimateSources();
    for (const Digit &digit :
         opportunityDigits(evaluator.getProgram(), current.plan)) {
      FailureOr<Opportunity> opportunity =
          opportunityCost(sources, current.plan, current.binding,
                          (*scores)->criticalSteps, net, digit);
      if (failed(opportunity))
        return evaluator.emitEstimateCheckFailure();
      ranked.emplace_back(digit, std::move(*opportunity));
    }
  }
  // A unit read that meets a fault leaves its estimate empty rather than
  // failing it.
  if (failed(evaluator.checkUnitPricing("a gain estimate")))
    return failure();
  assert(!ranked.empty() && "opportunity is drawn only when available");
  llvm::stable_sort(ranked, [](const auto &a, const auto &b) {
    return std::make_tuple(-a.second.value, a.first.axis, a.first.prime) <
           std::make_tuple(-b.second.value, b.first.axis, b.first.prime);
  });
  auto &[digit, chosen] =
      ranked[biasedPick(rng, ranked.size(), settings.biasedPickPower)];
  Draft draft = std::move(chosen.draft);
  // The cleared group, or, when the blockers emptied it, a new group.
  draft.wanted.push_back(
      {digit, chosen.target, chosen.target == draft.plan.groups.size()});
  return draft;
}

FailureOr<const FixRanking *> SearchCore::fixesOf(const Scored &scored) {
  assert(scored.feasible() && "only a feasible plan has a model time");
  PlanId key = planId(scored.plan);
  if (auto found = fixMemo.find(key); found != fixMemo.end())
    return &found->second;
  CpuTimer timer(counters.cpu.fix);
  FailureOr<FixRanking> ranking = rankFixes(
      evaluator.getProgram(), evaluator.getMachine(), scored.plan,
      scored.binding, [&](const Plan &plan, llvm::ArrayRef<unsigned> binding) {
        return evaluator.events(plan, binding);
      });
  if (failed(ranking))
    return failure();
  return &fixMemo.emplace(std::move(key), std::move(*ranking)).first->second;
}

FailureOr<const Heuristics *> SearchCore::heuristicsOf(const Scored &scored) {
  PlanId id = planId(scored.plan);
  if (auto found = heuristicsMemo.find(id); found != heuristicsMemo.end())
    return &found->second;
  CpuTimer timer(counters.cpu.heuristics);
  if (!unshardedSeconds) {
    FailureOr<EventList> events = evaluator.events(Plan{}, Binding{});
    if (failed(events))
      return failure();
    unshardedSeconds = events->infeasible
                           ? std::vector<double>{}
                           : kernelSecondsByStep(evaluator.getOrder(), *events);
  }
  FailureOr<Heuristics> computed =
      heuristics(evaluator, scored, *unshardedSeconds);
  if (failed(computed))
    return failure();
  return &heuristicsMemo.emplace(std::move(id), std::move(*computed))
              .first->second;
}

FailureOr<llvm::ArrayRef<bool>>
SearchCore::criticalStepsOf(const Scored &scored) {
  if (!scored.feasible())
    return llvm::ArrayRef<bool>{};
  FailureOr<const Heuristics *> scores = heuristicsOf(scored);
  if (failed(scores))
    return failure();
  return llvm::ArrayRef<bool>((*scores)->criticalSteps);
}

EstimateSources SearchCore::estimateSources() {
  EstimateSources sources = evaluator.estimateSources();
  sources.counts = &counters.estimates;
  return sources;
}

FailureOr<Plan> SearchCore::repair(const Draft &draft, const Scored &parent) {
  RepairKind kind =
      settings.repairs.size() == 1
          ? settings.repairs.front()
          : settings.repairs[uniform(0, settings.repairs.size() - 1)];
  ++counters.repairs[kind];
  Draft placed = placeWanted(evaluator.getProgram(), draft);
  if (kind == RepairKind::Random)
    return randomRepair(evaluator.getProgram(), placed.plan, placed.removed,
                        rng);

  // The parent's critical steps are read outside the estimates' timer, so
  // that their CPU stays under cpu.heuristics.
  FailureOr<llvm::ArrayRef<bool>> criticalSteps = criticalStepsOf(parent);
  if (failed(criticalSteps))
    return failure();
  EstimateTimer timer(counters, evaluator.getChargeStore());
  FailureOr<Plan> plan = [&] {
    Evaluator::PhaseScope estimating(evaluator, PricingPhase::Estimate);
    EstimateSources sources = estimateSources();
    return kind == RepairKind::Greedy
               ? greedyRepair(sources, placed, *criticalSteps,
                              settings.skipBest, rng)
               : regretRepair(sources, placed, *criticalSteps);
  }();
  if (failed(plan))
    return evaluator.emitEstimateCheckFailure();
  // As in opportunityDestroy: a unit read that meets a fault leaves its
  // estimate empty rather than failing it.
  if (failed(evaluator.checkUnitPricing("a gain estimate")))
    return failure();
  return plan;
}

FailureOr<const Scored *> SearchCore::finish() {
  if (!evaluator.finishes())
    return best;
  CpuTimer timer(counters.cpu.finishing);
  std::vector<const Scored *> plans = evaluator.feasiblePlans();
  auto searchOrder = [](const Scored *a, const Scored *b) {
    if (better(a->record, b->record))
      return true;
    if (better(b->record, a->record))
      return false;
    return a->uid < b->uid;
  };
  llvm::sort(plans, searchOrder);
  // A feasible final record beats an infeasible one; otherwise `better`.
  auto finishBetter = [](const Scored &a, const Scored &b) {
    const CostRecord &first = a.finalRecord();
    const CostRecord &second = b.finalRecord();
    if (bool(first.infeasible) != bool(second.infeasible))
      return !first.infeasible;
    return !first.infeasible && better(first, second);
  };
  const Scored *answer = nullptr;
  for (size_t next = 0;; ++next) {
    // A screened plan would be in `plans` had it been rolled out. It can come
    // before plans[next] only if it overflows no more, and can be reached
    // only if it overflows no more than a feasible answer; those are rolled
    // out now and merged in, so the answer is that of a search that screens
    // nothing. Merging only places plans at or after `next`, of no more
    // overflow, so none of the rest could come first.
    if (!screenedPlans.empty()) {
      uint64_t limit = next < plans.size()
                           ? plans[next]->record.overflow
                           : std::numeric_limits<uint64_t>::max();
      if (answer && !answer->finalRecord().infeasible)
        limit = std::min(limit, answer->finalRecord().overflow);
      llvm::SmallVector<PlanId> reachable;
      for (const auto &[id, standIn] : screenedPlans)
        if (standIn.record.overflow <= limit)
          reachable.push_back(id);
      for (const PlanId &id : reachable) {
        FailureOr<const Scored *> rolled =
            evaluateScreened(screenedPlans.find(id));
        if (failed(rolled))
          return failure();
        if ((*rolled)->feasible())
          plans.insert(std::upper_bound(plans.begin() + next, plans.end(),
                                        *rolled, searchOrder),
                       *rolled);
      }
    }
    if (next == plans.size())
      break;
    const Scored *scored = plans[next];
    // Until some re-price is feasible, every plan is a candidate answer. A
    // re-price keeps the plan's overflow, so once the plans overflow more
    // than the answer none can overtake it.
    if (answer && !answer->finalRecord().infeasible &&
        (counters.rollouts >= settings.rollouts ||
         scored->record.overflow > answer->finalRecord().overflow ||
         scored->record.time * (1 - settings.finishOptimism) >
             answer->finalRecord().time))
      break;
    ++counters.finishing.plans;
    const Scored *finished = scored;
    if (evaluator.hasUnits()) {
      FailureOr<const Scored *> repriced =
          evaluator.finishPrice(*scored, counters);
      if (failed(repriced))
        return failure();
      finished = *repriced;
      counters.finishing.repriced.push_back(
          {finished->uid, finished->record.time, finished->finalRecord().time});
    } else {
      ++counters.finishing.skipped;
    }
    LLVM_DEBUG(llvm::dbgs()
               << "lns finish: " << describe(*finished) << " finished at "
               << finished->finalRecord().time << " ns\n");
    if (!answer || finishBetter(*finished, *answer))
      answer = finished;
  }
  counters.finishing.solves = evaluator.finishSolves().solves;
  counters.finishing.widened = evaluator.finishSolves().widenings;
  // With no feasible plan, the best is infeasible and stands.
  return answer ? answer : best;
}

FailureOr<const Scored *> SearchCore::run() {
  startTime = std::chrono::steady_clock::now();
  FailureOr<const Scored *> start = evaluateEntry(startPlan());
  if (failed(start))
    return failure();
  current = best = *start;
  auto noteHeld = [&] {
    if (current->feasible() && current->record.overflow > 0)
      counters.memory.heldOverflow = true;
  };
  noteHeld();
  LLVM_DEBUG(llvm::dbgs() << "lns start: " << describe(*current) << "\n");

  // Moves since the last new best or restart.
  unsigned stale = 0;
  double searchRollouts = (1 - settings.finishFraction) * settings.rollouts;
  while (counters.rollouts < searchRollouts &&
         counters.moves < settings.moves) {
    ++counters.moves;
    Plan childPlan;
    {
      // cpu.moves is the move's time less its heuristics, fix ranking and
      // estimates, the charge store's work during the estimates among them.
      auto rankingCpu = [&] {
        return counters.cpu.heuristics + counters.cpu.fix +
               counters.cpu.estimates + counters.cpu.charges;
      };
      double moveCpu = 0;
      double rankingBefore = rankingCpu();
      FailureOr<Draft> draft;
      FailureOr<Plan> repaired = failure();
      {
        CpuTimer timer(moveCpu);
        draft = drawDestroy(*current);
        if (succeeded(draft))
          repaired = repair(*draft, *current);
      }
      counters.cpu.moves += moveCpu - (rankingCpu() - rankingBefore);
      if (failed(draft) || failed(repaired))
        return failure();
      childPlan = std::move(*repaired);
    }
    FailureOr<const Scored *> child = screen(childPlan, *current);
    if (failed(child))
      return failure();

    bool newBest = searchBetter(**child, best);
    if (newBest) {
      best = *child;
      ++counters.newBests;
      stale = 0;
    } else {
      ++stale;
    }
    // Accept a child that is not worse.
    bool accepted = !searchBetter(*current, *child);
    if (accepted) {
      current = *child;
      ++counters.accepted;
      noteHeld();
    }
    LLVM_DEBUG(llvm::dbgs()
               << "lns move " << counters.moves << ": child "
               << describe(**child) << (newBest ? ", new best" : "")
               << (accepted ? ", accepted" : ", rejected") << "; current uid "
               << current->uid << ", best uid " << best->uid << "\n");

    if (stale > settings.patience) {
      FailureOr<const Scored *> fresh = evaluateEntry(restartPlan());
      if (failed(fresh))
        return failure();
      // The restart plan becomes the current plan whatever its record, and is
      // kept if it is a new best, so the search never loses it.
      current = *fresh;
      noteHeld();
      if (searchBetter(*current, best))
        best = current;
      stale = 0;
      ++counters.restarts;
      LLVM_DEBUG(llvm::dbgs()
                 << "lns restart " << counters.restarts << " after move "
                 << counters.moves << ": " << describe(*current)
                 << "; best uid " << best->uid << "\n");
    }
  }
  return finish();
}

//===----------------------------------------------------------------------===//
// Entry point
//===----------------------------------------------------------------------===//

FailureOr<LnsWinner> runLnsStrategy(ModuleOp module,
                                    const LnsOptions &options) {
  double cpuStart = processSeconds();
  auto wallStart = std::chrono::steady_clock::now();
  FailureOr<std::unique_ptr<Evaluator>> evaluator = Evaluator::build(
      module, options.dumpKernelModulesTo, options.failOnBadCandidate,
      options.partCache, options.units, options.partsCheck, options.memory);
  if (failed(evaluator))
    return failure();
  SearchCore core(options.settings, **evaluator);
  FailureOr<const Scored *> answer = core.run();
  if (failed(answer))
    return failure();
  // Each pricing step checks for faults as it ends; this check catches a
  // fault from any pricing outside those steps before the answer is reported.
  if (failed((*evaluator)->checkUnitPricing("the search's last move")))
    return failure();
  Counters counters = core.getCounters();
  counters.cpu.memory += (*evaluator)->getMemoryBuildSeconds();
  bool accountsMemory = (*evaluator)->getMemoryAccount().has_value();
  std::optional<uint64_t> capacity = (*evaluator)->getMachine().capacity;
  bool feasible = !(*answer)->finalRecord().infeasible;
  // The answer's units as its final record priced them: under the guide as
  // finishing did, which its re-price left in the finishing part cache; under
  // the sparse deriver as the search did. Search mode doesn't write the unit
  // level of the cost cache, so the sparse answer's units are kept there for
  // distributed-manifest-units.
  std::optional<llvm::json::Array> winnerUnits;
  if (((*evaluator)->finishes() || options.units.plans == UnitPlans::Sparse) &&
      feasible) {
    FailureOr<LeafParts> parts = (*evaluator)->answerParts(**answer);
    if (failed(parts))
      return failure();
    if (options.units.plans == UnitPlans::Sparse)
      (*evaluator)->keepSparseAnswers(**answer, *parts);
    winnerUnits.emplace();
    for (const KernelPart &part : parts->kernels)
      if (part.cost.unit)
        if (std::optional<llvm::json::Object> unit =
                winnerUnitToJson(part, *part.cost.unit))
          winnerUnits->push_back(std::move(*unit));
  }
  if (const std::optional<std::string> &root = (*evaluator)->getLoggingRoot()) {
    std::chrono::duration<double> wall =
        std::chrono::steady_clock::now() - wallStart;
    if (failed(writeLnsMainInfo(
            module, *root, (*evaluator)->getProgram().axes.size(), **answer,
            options.settings, counters, (*evaluator)->getPartCache(),
            (*evaluator)->getMedianPartCache(),
            (*evaluator)->getFrontierStats(), (*evaluator)->getChargeStore(),
            (*evaluator)->getUnitChargeCache(), (*evaluator)->getSparseStats(),
            (*evaluator)->finishes(), winnerUnits, accountsMemory, capacity,
            processSeconds() - cpuStart, wall.count())))
      return failure();
  }
  if (!(*answer)->feasible()) {
    mlir::emitError(module.getLoc())
        << "distributed-search-strategies: no viable candidate found (every "
           "plan the search evaluated was infeasible; the first: "
        << *(*evaluator)->getFirstInfeasible() << ")";
    return failure();
  }
  if (!feasible) {
    mlir::emitError(module.getLoc())
        << "distributed-search-strategies: no viable candidate found (every "
           "plan the finishing phase re-priced was infeasible; the best: "
        << *(*answer)->finalRecord().infeasible << ")";
    return failure();
  }
  return LnsWinner{(*evaluator)->decisions(**answer),
                   (*evaluator)->getFactors(), counters, **answer, capacity};
}

} // namespace mlir::enzyme::distributed::lns
