#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsAssignment.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"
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

#if defined(__linux__)
#include <sys/resource.h>
#endif

#define DEBUG_TYPE "distributed-lns-search"

namespace mlir::enzyme::distributed::lns {

namespace {

std::string describe(const Scored &scored) {
  if (scored.screened)
    return "uid " + std::to_string(scored.uid) + " plan " +
           formatGroups(planId(scored.plan).groups) + " screened, overflow " +
           std::to_string(scored.record.overflow) + " B";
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
LogicalResult writeLnsCandidateLog(ModuleOp module, llvm::StringRef root,
                                   const Scored &scored,
                                   const AxisDecisions &decisions,
                                   const LeafParts *parts,
                                   llvm::StringRef readError,
                                   const SearchProgress &progress,
                                   bool accountsMemory, bool logsCredit) {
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
  if (logsCredit && scored.feasible()) {
    info["credited_time"] = scored.record.creditedTime;
    info["refined"] = scored.record.refined;
  }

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
  auto lookups = [](const PartCache::Lookups &counts) {
    return llvm::json::Object{{"hits", static_cast<int64_t>(counts.hits)},
                              {"misses", static_cast<int64_t>(counts.misses)}};
  };
  return llvm::json::Object{
      {"hits", static_cast<int64_t>(cache.getHits())},
      {"misses", static_cast<int64_t>(cache.getMisses())},
      {"kernels", lookups(cache.getKernelLookups())},
      {"edges", lookups(cache.getEdgeLookups())},
      {"detail_reads", static_cast<int64_t>(cache.getDetailReads())}};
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
           {"contracts_unkeyed", count(work.contractsUnkeyed)},
           {"moves_refused", count(work.movesRefused)}}}};
}

// A winner's unit as Main/info.json's `winner_units` lists it: a sparse plan
// with its source; none for a fixed plan.
// Its location is its body op's, since a clustered kernel takes the location
// of where it was inserted, which several units can share.
std::optional<llvm::json::Object>
winnerUnitToJson(const KernelPart &part, const CostCache::UnitEntry &unit) {
  if (!unit.segmentPlan)
    return std::nullopt;
  Operation &body = DistributedKernelOp(part.kernel).getBody().front().front();
  llvm::json::Object entry{{"location", mlir::debugString(body.getLoc())},
                           {"cost", *unit.latency}};
  entry["plan"] = *unit.segmentPlan;
  entry["source"] = "sparse";
  return entry;
}

// `waits` as Main/info.json lists them: under by_kind, the stalls and the
// sum of their waits per holder kind seen, keyed by describeHolderKind's
// name in snake case; then hold_walks_capped.
llvm::json::Object resourceWaitsToJson(const ResourceWaits &waits) {
  llvm::json::Object byKind;
  for (auto [kind, bucket] : waits.byKind) {
    std::string key;
    for (char letter : describeHolderKind(kind))
      if (letter != ',')
        key += letter == ' ' ? '_' : letter;
    byKind[key] =
        llvm::json::Object{{"stalls", static_cast<int64_t>(bucket.stalls)},
                           {"seconds", bucket.seconds}};
  }
  return llvm::json::Object{
      {"by_kind", std::move(byKind)},
      {"hold_walks_capped", static_cast<int64_t>(waits.holdWalksCapped)}};
}

// The stalls served in the search's estimates as Main/info.json's
// `lns.chunks.units` lists them: per bucket, the stalls, the sum of their E',
// the sum of the chosen candidates' g, and the chosen chunk counts; then
// all the buckets' waits on resources. Times here and in chunkWinnerToJson
// are the rollout's nanoseconds.
llvm::json::Object servedStallsToJson(const ServedStalls &served) {
  auto bucketToJson = [](const ServedStalls::Bucket &bucket) {
    llvm::json::Object counts;
    for (auto [count, number] : bucket.counts)
      counts[std::to_string(count)] = static_cast<int64_t>(number);
    return llvm::json::Object{{"stalls", static_cast<int64_t>(bucket.stalls)},
                              {"recoverable", bucket.recoverable},
                              {"gain", bucket.gain},
                              {"counts", std::move(counts)}};
  };
  llvm::json::Object sparseEnd = bucketToJson(served.sparseEnd);
  sparseEnd["all_stalls"] = static_cast<int64_t>(served.sparseEndStalls);
  sparseEnd["all_recoverable"] = served.sparseEndRecoverable;
  return llvm::json::Object{
      {"sparse_end", std::move(sparseEnd)},
      {"inside_unit", bucketToJson(served.insideUnit)},
      {"outside", bucketToJson(served.outside)},
      {"wait_on_resources", resourceWaitsToJson(served.waitOnResources)}};
}

// The judged answer as Main/info.json's `lns.chunks.winner` lists it, to show
// how much of its plain rollout's stalls its runs claw back:
// - its simulated and judged times, and the runs written (`writtenRuns`;
//   none under overlap=backend, which writes none);
// - over its plain rollout's stalls, as findStalls reads them (only those on a
//   collective whose chain carries a digit): the E' of those whose
//   collective a run holds, the sum of their E, and the largest E;
// - the largest stall after, at the judged runs' best round (JudgedRuns::
//   largestStall), or the largest before when no round won;
// - the plain rollout's stalls' waits on resources;
// - the finalist best by simulated time, and whether it is the answer.
llvm::json::Object chunkWinnerToJson(const JudgedAnswer &judged,
                                     unsigned writtenRuns) {
  assert(judged.plainBest && "finalists are judged only when one is feasible");
  const JudgedRuns &runs = judged.finalist.judged;
  double served = 0, stalled = 0, largest = 0;
  ResourceWaits waits;
  for (const Stall &stall : judged.finalist.stalls) {
    waits.add(stall);
    stalled += stall.seconds;
    largest = std::max(largest, stall.seconds);
    if (llvm::any_of(runs.runs, [&](const ChunkRun &run) {
          return run.find(stall.input);
        }))
      served += stall.recoverable;
  }
  return llvm::json::Object{
      {"t_sim", judged.scored.record.plainTime},
      {"judged", judged.scored.record.time},
      {"runs", static_cast<int64_t>(writtenRuns)},
      {"served_stall_seconds", served},
      {"stall_seconds", stalled},
      {"largest_stall_before", largest},
      {"largest_stall_after", runs.largestStall.value_or(largest)},
      {"wait_on_resources", resourceWaitsToJson(waits)},
      {"plain_best_t_sim", judged.plainBest->record.plainTime},
      {"plain_best_won", judged.plainBest->uid == judged.scored.uid}};
}

// The plans' count, then the median, p95 and largest of `values` by nearest
// rank; null quantiles for none.
llvm::json::Object quantilesToJson(SmallVector<double> values) {
  llvm::sort(values);
  auto at = [&](double share) -> llvm::json::Value {
    if (values.empty())
      return nullptr;
    return values[size_t(std::ceil(share * values.size())) - 1];
  };
  return llvm::json::Object{{"plans", static_cast<int64_t>(values.size())},
                            {"median", at(0.5)},
                            {"p95", at(0.95)},
                            {"max", at(1)}};
}

// lns.chunks.credit (see LnsSearch.h's info log): `log`, against the
// answer's time `answerTime`, with `rankings`; the skipped plans' keys only
// under `check`.
llvm::json::Object creditLogToJson(const ChunkCounters::CreditLog &log,
                                   double answerTime, bool check,
                                   std::optional<llvm::json::Object> rankings) {
  // (T_opt - T_est) / T_est per plan estimated, by whether the reader cap
  // took part of a credit, and of the memory-share variant.
  SmallVector<double> gaps, capped, uncapped, memory;
  int64_t estimateBelow = 0;
  for (const ChunkCounters::CreditLog::Plan &plan : log.plans) {
    // T_est has no lower bound (a plan of no time estimates 0), and the
    // gap is relative to it.
    if (plan.estimate <= 0)
      continue;
    double gap = (plan.creditedTime - plan.estimate) / plan.estimate;
    gaps.push_back(gap);
    (plan.readerCapped ? capped : uncapped).push_back(gap);
    estimateBelow += plan.estimate < plan.creditedTime;
    if (plan.memoryTime)
      memory.push_back((*plan.memoryTime - plan.estimate) / plan.estimate);
  }
  llvm::json::Object gap = quantilesToJson(gaps);
  gap["estimate_below_credited"] = estimateBelow;
  llvm::json::Object credit{
      {"gap", std::move(gap)},
      {"gap_capped", quantilesToJson(capped)},
      {"gap_uncapped", quantilesToJson(uncapped)},
      {"memory_gap", quantilesToJson(memory)},
      {"rho", log.rho},
      {"memory_rho", log.memoryRho},
      {"memory_bound", log.rho >= log.memoryRho},
      {"lead_loss",
       llvm::json::Object{
           {"reader_cap",
            llvm::json::Object{
                {"readers", static_cast<int64_t>(log.readerCapReaders)},
                {"seconds", log.readerCapLoss}}},
           {"held",
            llvm::json::Object{{"chains", static_cast<int64_t>(log.heldChains)},
                               {"seconds", log.heldLoss}}}}},
      {"unlinked",
       llvm::json::Object{{"stops", static_cast<int64_t>(log.unlinkedStops)},
                          {"work", log.unlinkedWork}}},
      {"shared",
       llvm::json::Object{{"pairs", static_cast<int64_t>(log.sharedPairs)},
                          {"credit", log.sharedCredit}}},
      {"held_stall_seconds", log.heldStallSeconds},
      {"answer_time", answerTime}};
  if (check) {
    credit["skipped_better"] =
        llvm::json::Object{{"plans", static_cast<int64_t>(log.skippedBetter)},
                           {"largest_gap", log.largestSkippedGap},
                           {"summed_gap", log.summedSkippedGap}};
    credit["best_skipped_estimate"] =
        log.bestSkippedEstimate ? llvm::json::Value(*log.bestSkippedEstimate)
                                : llvm::json::Value(nullptr);
  }
  if (rankings)
    credit["rankings"] = std::move(*rankings);
  return credit;
}

// A trace entry's plan: its uid, its time (null when infeasible) and, under a
// memory account, its overflow.
llvm::json::Object standingToJson(const ConvergenceTrace::Standing &standing,
                                  bool accountsMemory) {
  llvm::json::Object object{{"uid", static_cast<int64_t>(standing.uid)},
                            {"time", standing.time
                                         ? llvm::json::Value(*standing.time)
                                         : llvm::json::Value(nullptr)}};
  if (accountsMemory)
    object["overflow"] =
        standing.time
            ? llvm::json::Value(static_cast<int64_t>(standing.overflow))
            : llvm::json::Value(nullptr);
  return object;
}

// `lns.best_trace` and `lns.episodes` (ConvergenceTrace). The last episode
// ended at the budget unless the early stop ended it.
std::pair<llvm::json::Array, llvm::json::Array>
traceToJson(const ConvergenceTrace &trace, bool accountsMemory,
            bool stoppedEarly) {
  auto optionalCount = [](std::optional<uint64_t> count) {
    return count ? llvm::json::Value(static_cast<int64_t>(*count))
                 : llvm::json::Value(nullptr);
  };
  llvm::json::Array bests;
  for (const ConvergenceTrace::BestChange &change : trace.bests) {
    llvm::json::Object entry = standingToJson(change.standing, accountsMemory);
    const ConvergenceTrace::Effort &effort = change.effort;
    entry["source"] = describeBestSource(change.source);
    entry["gain"] = change.gain ? llvm::json::Value(*change.gain)
                                : llvm::json::Value(nullptr);
    entry["significant"] = change.significant;
    entry["moves"] = static_cast<int64_t>(effort.moves);
    entry["rollouts"] = static_cast<int64_t>(effort.rollouts);
    entry["plans"] = static_cast<int64_t>(effort.plans);
    entry["restarts"] = static_cast<int64_t>(effort.restarts);
    entry["cpu_seconds"] = effort.cpuSeconds;
    entry["elapsed_seconds"] = effort.elapsedSeconds;
    entry["answers"] = optionalCount(effort.answers);
    entry["peak_resident_bytes"] = optionalCount(effort.peakResidentBytes);
    bests.push_back(std::move(entry));
  }
  llvm::json::Array episodes;
  for (const ConvergenceTrace::EpisodeBest &episode : trace.episodes) {
    llvm::json::Object entry = standingToJson(episode.standing, accountsMemory);
    entry["best_moves"] = static_cast<int64_t>(episode.bestMoves);
    entry["moves"] = static_cast<int64_t>(episode.moves);
    entry["rollouts"] = static_cast<int64_t>(episode.rollouts);
    entry["ended_by"] = episode.restarted ? "restart"
                        : stoppedEarly    ? "early-stop"
                                          : "budget";
    episodes.push_back(std::move(entry));
  }
  return {std::move(bests), std::move(episodes)};
}

// The effort counts of `effort` and its CPU and elapsed seconds.
llvm::json::Object effortToJson(const ConvergenceTrace::Effort &effort) {
  return llvm::json::Object{{"moves", static_cast<int64_t>(effort.moves)},
                            {"rollouts", static_cast<int64_t>(effort.rollouts)},
                            {"plans", static_cast<int64_t>(effort.plans)},
                            {"restarts", static_cast<int64_t>(effort.restarts)},
                            {"cpu_seconds", effort.cpuSeconds},
                            {"elapsed_seconds", effort.elapsedSeconds}};
}

// `lns.early_stop`: the rules' `mode`, `epsilon`, `restarts`, `min_stall`
// and `idle_moves` (both resolved), `factor` and `overflow_hold`, the floor
// (`min_seconds`, and `min_rollouts`, null unless it replaces the seconds)
// and its release (`floor_release`, null unless released: the effort then,
// effortToJson), and its `stop`, null unless a rule held: which `rule`
// (describeEarlyStopRule), the effort then (`moves`, `rollouts`, `restarts`,
// `cpu_seconds`, `elapsed_seconds`), the `last_rollout`'s moves and restarts,
// the uid and time of the best then (`best_uid`, `best_time`), and what the
// search found after (foundAfterStop: `bests_after`, `gain_after`).
llvm::json::Object earlyStopToJson(const ConvergenceTrace &trace,
                                   const Settings &settings) {
  const EarlyStop &rule = settings.earlyStop;
  llvm::json::Object object{
      {"mode", describeEarlyStopMode(rule.mode)},
      {"epsilon", rule.epsilon},
      {"restarts", static_cast<int64_t>(rule.restarts)},
      {"min_stall", static_cast<int64_t>(settings.earlyStopMinStall())},
      {"factor", rule.factor},
      {"idle_moves", static_cast<int64_t>(settings.earlyStopIdleMoves())},
      {"overflow_hold", rule.overflowHold},
      {"min_seconds", rule.minSeconds},
      {"min_rollouts",
       rule.minRollouts
           ? llvm::json::Value(static_cast<int64_t>(*rule.minRollouts))
           : llvm::json::Value(nullptr)},
      {"floor_release",
       trace.floorRelease ? llvm::json::Value(effortToJson(*trace.floorRelease))
                          : llvm::json::Value(nullptr)},
      {"stop", nullptr}};
  if (!trace.stop)
    return object;
  const ConvergenceTrace::Effort &effort = trace.stop->effort;
  const ConvergenceTrace::Standing &best =
      trace.bests[trace.stop->bests - 1].standing;
  FoundAfterStop after = foundAfterStop(trace);
  const ConvergenceTrace::LastRollout &lastRollout = trace.stop->lastRollout;
  object["stop"] = llvm::json::Object{
      {"rule", describeEarlyStopRule(trace.stop->rule)},
      {"moves", static_cast<int64_t>(effort.moves)},
      {"rollouts", static_cast<int64_t>(effort.rollouts)},
      {"restarts", static_cast<int64_t>(effort.restarts)},
      {"cpu_seconds", effort.cpuSeconds},
      {"elapsed_seconds", effort.elapsedSeconds},
      {"best_uid", static_cast<int64_t>(best.uid)},
      {"best_time",
       best.time ? llvm::json::Value(*best.time) : llvm::json::Value(nullptr)},
      {"bests_after", static_cast<int64_t>(after.bests)},
      {"gain_after", after.gain ? llvm::json::Value(*after.gain)
                                : llvm::json::Value(nullptr)},
      {"last_rollout",
       llvm::json::Object{
           {"moves", static_cast<int64_t>(lastRollout.moves)},
           {"restarts", static_cast<int64_t>(lastRollout.restarts)}}}};
  return object;
}

// Writes <root>/Main/info.json once the search has ended. Under sparse unit
// plans, `lns.units` holds the main and median queries' counters
// (sparseQueryStatsToJson). `chunkWinner` is the judged answer's
// (chunkWinnerToJson), when finalists were judged. `schedule` counts what the
// greedy rollout order did, and is null under the list order.
// `winnerSchedule` is the answer's schedule under schedule-winner, and
// `writesOrder` whether it is written into the IR. `refine` is the
// chunk-refine mode when plans are estimated with runs, and
// `creditRankings` the best plan by each ranking under one other than always
// (Evaluator::creditRankings). `trace` is written as `lns.best_trace` and
// `lns.episodes` (traceToJson).
LogicalResult writeLnsMainInfo(
    ModuleOp module, llvm::StringRef root, unsigned numLogicalAxes,
    const Scored &answer, const Settings &settings, const Counters &counters,
    const ConvergenceTrace &trace, const PartCache &partCache,
    const PartCache &medianPartCache,
    const std::optional<std::pair<SparseQueryStats, SparseQueryStats>>
        &sparseStats,
    const std::optional<llvm::json::Array> &winnerUnits, bool accountsMemory,
    std::optional<uint64_t> capacity, const ChunkCounters *chunks,
    std::optional<ChunkRefine> refine,
    std::optional<llvm::json::Object> creditRankings, const ChunkStudy *study,
    const ServedStalls *servedStalls,
    std::optional<llvm::json::Object> chunkWinner,
    const ScheduleCounts *schedule, const WinnerSchedule *winnerSchedule,
    bool writesOrder, double cpuTotal, double wallSeconds) {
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
  info["lns"] = llvm::json::Object{
      {"budget", static_cast<int64_t>(settings.rollouts)},
      {"rollouts", static_cast<int64_t>(counters.rollouts)},
      {"plans", static_cast<int64_t>(counters.plans)},
      {"walk_ratings", static_cast<int64_t>(counters.walkRatings)},
      {"walk_kept", static_cast<int64_t>(counters.walkKept)},
      {"moves", static_cast<int64_t>(counters.moves)},
      {"met_plan_hits", static_cast<int64_t>(counters.metPlanHits)},
      {"restarts", static_cast<int64_t>(counters.restarts)},
      {"new_bests", static_cast<int64_t>(counters.newBests)},
      {"accepted", static_cast<int64_t>(counters.accepted)},
      {"infeasible", static_cast<int64_t>(counters.infeasible)},
      {"part_cache", cacheLookupsToJson(partCache)},
      {"median_part_cache", cacheLookupsToJson(medianPartCache)},
      {"destroys", destroyUsesToJson(counters)},
      {"repairs", repairUsesToJson(counters)},
      {"estimates",
       llvm::json::Object{
           {"links", gainLinksName(settings.gainLinks)},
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
  {
    bool stoppedEarly =
        trace.stop && settings.earlyStop.mode == EarlyStopMode::On;
    auto [bests, episodes] = traceToJson(trace, accountsMemory, stoppedEarly);
    llvm::json::Object &lns = *info.getObject("lns");
    lns["best_trace"] = std::move(bests);
    lns["episodes"] = std::move(episodes);
    llvm::json::Object end = effortToJson(trace.end->effort);
    end["reason"] = describeSearchEnd(trace.end->reason);
    lns["end"] = std::move(end);
    lns["early_stop"] = earlyStopToJson(trace, settings);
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
  if (winnerSchedule)
    (*info.getObject("lns"))["winner_schedule"] = llvm::json::Object{
        {"rollout_time", winnerSchedule->rolloutTime},
        {"model_time", winnerSchedule->modelTime},
        {"moved", static_cast<int64_t>(winnerSchedule->moved)},
        {"held", static_cast<int64_t>(winnerSchedule->held)},
        {"pairs_broken", static_cast<int64_t>(winnerSchedule->pairsBroken)},
        {"written", writesOrder}};
  if (schedule) {
    llvm::json::Object &lns = *info.getObject("lns");
    lns["schedule"] = llvm::json::Object{
        {"lists", static_cast<int64_t>(schedule->lists)},
        {"passes", static_cast<int64_t>(schedule->passes)},
        {"moved", static_cast<int64_t>(schedule->moved)},
        {"held", static_cast<int64_t>(schedule->held)},
        {"pairs_broken", static_cast<int64_t>(schedule->pairsBroken)},
        {"reused", static_cast<int64_t>(schedule->reused)}};
    (*lns.getObject("cpu_seconds"))["schedule"] = schedule->cpu;
  }
  if (chunks) {
    llvm::json::Object &lns = *info.getObject("lns");
    lns["chunks"] = llvm::json::Object{
        {"queries", static_cast<int64_t>(chunks->queries)},
        {"cache_hits", static_cast<int64_t>(chunks->cacheHits)},
        {"unit_layouts", static_cast<int64_t>(chunks->unitLayouts)},
        {"insignificant_stalls",
         static_cast<int64_t>(chunks->insignificantStalls)},
        {"unwritable_runs", static_cast<int64_t>(chunks->unwritableRuns)}};
    if (!chunks->judgedGaps.empty())
      (*lns.getObject("chunks"))["check"] = llvm::json::Object{
          {"first_round", llvm::json::Array(chunks->firstRoundGaps)},
          {"judged", llvm::json::Array(chunks->judgedGaps)}};
    if (study) {
      // Keyed by count: legal chunk counts per pair, and memory passes per
      // estimate.
      auto byCount = [](const std::map<unsigned, uint64_t> &counts) {
        llvm::json::Object object;
        for (auto [count, number] : counts)
          object[std::to_string(count)] = static_cast<int64_t>(number);
        return object;
      };
      (*lns.getObject("chunks"))["prices"] = llvm::json::Object{
          {"pairs", static_cast<int64_t>(study->pairs)},
          {"legal_counts", byCount(study->legalCounts)},
          {"cached_modules", static_cast<int64_t>(study->cachedModules)},
          {"widths", llvm::json::Array(study->widths)},
          {"negative_widths", static_cast<int64_t>(study->negativeWidths)},
          {"refused_at_count", static_cast<int64_t>(study->refusedAtCount)},
          {"memory_passes", byCount(study->memoryPasses)}};
    }
    if (servedStalls)
      (*lns.getObject("chunks"))["units"] = servedStallsToJson(*servedStalls);
    if (chunkWinner)
      (*lns.getObject("chunks"))["winner"] = std::move(*chunkWinner);
    const ChunkCounters::Cpu &cpu = chunks->cpu;
    (*lns.getObject("cpu_seconds"))["chunks"] =
        llvm::json::Object{{"carries", cpu.carries}, {"stalls", cpu.stalls},
                           {"choice", cpu.choice},   {"queries", cpu.queries},
                           {"model", cpu.model},     {"judge", cpu.judge},
                           {"credit", cpu.credit},   {"logging", cpu.logging},
                           {"total", cpu.total()}};
    if (refine && *refine != ChunkRefine::Always)
      (*lns.getObject("chunks"))["refine"] = llvm::json::Object{
          {"mode", describeChunkRefine(*refine)},
          {"plans", static_cast<int64_t>(chunks->refine.plans)},
          {"triggered", static_cast<int64_t>(chunks->refine.triggered)},
          {"skipped", static_cast<int64_t>(chunks->refine.skipped)}};
    if (refine == ChunkRefine::Check)
      (*lns.getObject("cpu_seconds")->getObject("chunks"))["check"] = cpu.check;
    if (chunks->creditLog)
      (*lns.getObject("chunks"))["credit"] = creditLogToJson(
          *chunks->creditLog, answer.record.time, refine == ChunkRefine::Check,
          std::move(creditRankings));
  }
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
         static_cast<int64_t>(counters.memory.rolledOutAfterScreening)},
        {"entry", settings.memoryEntry == MemoryEntry::Fit ? "fit" : "off"},
        {"entry_plans", static_cast<int64_t>(counters.memory.entryPlans)},
        {"entry_unfit", static_cast<int64_t>(counters.memory.entryUnfit)},
        {"entry_draws", static_cast<int64_t>(counters.memory.entryDraws)},
        {"entry_kicks", static_cast<int64_t>(counters.memory.entryKicks)},
        {"entry_walked_fit",
         static_cast<int64_t>(counters.memory.entryWalkedFit)},
        {"entry_relief_steps",
         static_cast<int64_t>(counters.memory.entryRelief.steps)},
        {"entry_evictions",
         static_cast<int64_t>(counters.memory.entryRelief.evictions)},
        {"start_draws", static_cast<int64_t>(counters.memory.startDraws)},
        {"repair",
         settings.memoryRepair == MemoryRepair::Pressure ? "pressure" : "off"},
        {"pressure_repairs",
         static_cast<int64_t>(counters.memory.pressureRepairs)},
        {"pressure_relief_steps",
         static_cast<int64_t>(counters.memory.pressureRelief.steps)},
        {"pressure_evictions",
         static_cast<int64_t>(counters.memory.pressureRelief.evictions)},
        {"pressure_fit", static_cast<int64_t>(counters.memory.pressureFit)},
        {"pressure_improved",
         static_cast<int64_t>(counters.memory.pressureImproved)},
        {"pressure_parent_again",
         static_cast<int64_t>(counters.memory.pressureParentAgain)},
        {"moves_over", static_cast<int64_t>(counters.memory.movesOver)},
        {"moves_in_band", static_cast<int64_t>(counters.memory.movesInBand)},
        {"overflow_falls", static_cast<int64_t>(counters.memory.overflowFalls)},
        {"early_stop_held",
         static_cast<int64_t>(counters.memory.earlyStopHeld)},
        {"start_violation", counters.memory.startViolation
                                ? llvm::json::Value(static_cast<int64_t>(
                                      *counters.memory.startViolation))
                                : llvm::json::Value(nullptr)}};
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
          .Case("atom-key", PricingCheck::AtomKey)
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
  bool sparse = units.plans == UnitPlans::Sparse;
  // The check runs only under its unit plans and mode.
  switch (fault.check) {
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
    break;
  }
  return std::nullopt;
}

std::optional<StartBinding> parseStartBinding(llvm::StringRef text) {
  if (text == "assignment")
    return StartBinding::Assignment;
  if (text == "first-fit")
    return StartBinding::FirstFit;
  return std::nullopt;
}

std::optional<PatienceScope> parsePatienceScope(llvm::StringRef text) {
  if (text == "overall")
    return PatienceScope::Overall;
  if (text == "episode")
    return PatienceScope::Episode;
  return std::nullopt;
}

std::optional<RolloutOrder> parseRolloutOrder(llvm::StringRef text) {
  if (text == "list")
    return RolloutOrder::List;
  if (text == "greedy")
    return RolloutOrder::Greedy;
  if (text == "greedy-walk")
    return RolloutOrder::GreedyWalk;
  return std::nullopt;
}

std::optional<MemoryScreen> parseMemoryScreen(llvm::StringRef text) {
  if (text == "dominance")
    return MemoryScreen::Dominance;
  if (text == "off")
    return MemoryScreen::Off;
  return std::nullopt;
}

std::optional<MemoryEntry> parseMemoryEntry(llvm::StringRef text) {
  if (text == "fit")
    return MemoryEntry::Fit;
  if (text == "off")
    return MemoryEntry::Off;
  return std::nullopt;
}

std::optional<MemoryRepair> parseMemoryRepair(llvm::StringRef text) {
  if (text == "pressure")
    return MemoryRepair::Pressure;
  if (text == "off")
    return MemoryRepair::Off;
  return std::nullopt;
}

std::optional<EarlyStopMode> parseEarlyStopMode(llvm::StringRef text) {
  if (text == "on")
    return EarlyStopMode::On;
  if (text == "off")
    return EarlyStopMode::Off;
  if (text == "check")
    return EarlyStopMode::Check;
  return std::nullopt;
}

llvm::StringRef describeBestSource(ConvergenceTrace::Source source) {
  switch (source) {
  case ConvergenceTrace::Source::Start:
    return "start";
  case ConvergenceTrace::Source::Move:
    return "move";
  case ConvergenceTrace::Source::Restart:
    return "restart";
  case ConvergenceTrace::Source::Finish:
    return "finish";
  }
  llvm_unreachable("unknown best source");
}

// The trace's last significant best; the start plan's entry at least.
static const ConvergenceTrace::BestChange &
lastSignificant(const ConvergenceTrace &trace) {
  auto found = llvm::find_if(llvm::reverse(trace.bests),
                             [](const ConvergenceTrace::BestChange &change) {
                               return change.significant;
                             });
  assert(found != trace.bests.rend() && "the start plan is significant");
  return *found;
}

bool isSignificantBest(const ConvergenceTrace &trace,
                       const ConvergenceTrace::Standing &found,
                       ConvergenceTrace::Source source, double epsilon) {
  if (source == ConvergenceTrace::Source::Start)
    return true;
  if (source == ConvergenceTrace::Source::Finish)
    return false;
  const ConvergenceTrace::Standing &last = lastSignificant(trace).standing;
  if (!last.time || !found.time || last.overflow != found.overflow)
    return true;
  assert(*last.time > 0 && "a later best ranks lower");
  return (*last.time - *found.time) / *last.time >= epsilon;
}

bool earlyStopReached(const ConvergenceTrace &trace, unsigned rollouts,
                      unsigned restarts, const EarlyStop &rule,
                      uint64_t minStall) {
  const ConvergenceTrace::Effort &found = lastSignificant(trace).effort;
  unsigned stall = rollouts - found.rollouts;
  return stall >= minStall &&
         static_cast<double>(stall) >= rule.factor * found.rollouts &&
         restarts - found.restarts >= rule.restarts;
}

bool idleMovesReached(unsigned moves, unsigned restarts,
                      const ConvergenceTrace::LastRollout &lastRollout,
                      const EarlyStop &rule, uint64_t idleMoves) {
  return moves - lastRollout.moves >= idleMoves &&
         restarts - lastRollout.restarts >= rule.restarts;
}

FoundAfterStop foundAfterStop(const ConvergenceTrace &trace) {
  assert(trace.stop && trace.stop->bests > 0 && "the stop follows the start");
  llvm::ArrayRef<ConvergenceTrace::BestChange> searched(trace.bests);
  if (searched.back().source == ConvergenceTrace::Source::Finish)
    searched = searched.drop_back();
  FoundAfterStop after;
  after.bests = searched.size() - trace.stop->bests;
  const ConvergenceTrace::Standing &atStop =
      searched[trace.stop->bests - 1].standing;
  const ConvergenceTrace::Standing &last = searched.back().standing;
  if (atStop.time && last.time && atStop.overflow == last.overflow)
    after.gain = (*atStop.time - *last.time) / *atStop.time;
  return after;
}

llvm::StringRef describeEarlyStopMode(EarlyStopMode mode) {
  switch (mode) {
  case EarlyStopMode::On:
    return "on";
  case EarlyStopMode::Off:
    return "off";
  case EarlyStopMode::Check:
    return "check";
  }
  llvm_unreachable("unknown early-stop mode");
}

llvm::StringRef describeSearchEnd(SearchEnd end) {
  switch (end) {
  case SearchEnd::Rollouts:
    return "rollouts";
  case SearchEnd::Moves:
    return "moves";
  case SearchEnd::EarlyStop:
    return "early-stop";
  }
  llvm_unreachable("unknown search end");
}

llvm::StringRef describeEarlyStopRule(EarlyStopRule rule) {
  switch (rule) {
  case EarlyStopRule::Stall:
    return "stall";
  case EarlyStopRule::IdleMoves:
    return "idle-moves";
  }
  llvm_unreachable("unknown early-stop rule");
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

Evaluator::Evaluator(ModuleOp module, DigitProgram program,
                     std::shared_ptr<LeafFactors> factors,
                     PreparedProgram prepared, ProgramOrder order,
                     Machine machine, llvm::StringRef dumpKernelModulesTo,
                     PartCacheMode partCacheMode, const UnitPricing &units,
                     const PartsCheck &partsCheck, PartKeyFault partKeyFault)
    : module(module), program(std::move(program)), factors(std::move(factors)),
      prepared(std::move(prepared)),
      query(this->prepared.setup, dumpKernelModulesTo, units.plans,
            /*checkUnitPrices=*/units.plans == UnitPlans::Sparse &&
                units.checkUnitPrices,
            SparseUnitOptions{units.budgetDoublings}),
      medianPrepared(preparedAtMedianLink(this->prepared)),
      medianQuery(medianPrepared.setup, medianPrepared.meshParams,
                  dumpKernelModulesTo, units.plans,
                  SparseUnitOptions{units.budgetDoublings}),
      order(std::move(order)),
      axesOfSteps(stepAxes(this->order, this->program)),
      machine(std::move(machine)),
      opAxes(OpAxes::build(this->prepared, this->order, this->program)),
      partCache(this->prepared, query, this->program, opAxes, partCacheMode,
                partKeyFault),
      medianPartCache(medianPrepared, medianQuery, this->program, opAxes,
                      partCacheMode, partKeyFault),
      unitPlans(units.plans), partsCheck(partsCheck),
      forcedFault(units.forcedFault) {
  partCache.shareLinkFreeParts(medianPartCache);
  if (units.plans == UnitPlans::Sparse) {
    faultSource = getPricingFaults(this->prepared.setup);
    faultsBefore = faultSource->pricingFaults().size();
    // The median query differs only in its links, so its pricing's faults
    // land in the same list.
    assert(getPricingFaults(medianPrepared.setup) == faultSource &&
           "both queries keep their faults in the setup's one record");
  }
  assert((!forcedFault || faultSource) &&
         "a fault is forced only where pricing has checks");
  setPhase(std::nullopt);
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
  return success();
}

FailureOr<std::unique_ptr<Evaluator>>
Evaluator::build(ModuleOp module, llvm::StringRef dumpKernelModulesTo,
                 PartCacheMode partCacheMode, const UnitPricing &units,
                 const PartsCheck &partsCheck, const MemoryOptions &memory,
                 PartKeyFault partKeyFault, const ChunkSearchOptions &chunks,
                 RolloutOrder rolloutOrder) {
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
      std::move(*order), std::move(machine), dumpKernelModulesTo, partCacheMode,
      units, partsCheck, partKeyFault));
  evaluator->memoryCheck = memory.check;
  evaluator->rolloutOrder = rolloutOrder;
  // Plans are estimated with chunk runs under chunks=search, and finalists
  // judged under chunks other than off, on a mesh whose backend overlaps
  // them; the runs read the account for the bytes their splits and joins
  // hold.
  bool usesChunks = chunks.mode != ChunkMode::Off &&
                    evaluator->machine.overlap != Overlap::None;
  if (evaluator->machine.capacity || memory.check || usesChunks) {
    CpuTimer timer(evaluator->memoryBuildSeconds);
    FailureOr<MemoryAccount> account = MemoryAccount::build(
        module, evaluator->order, evaluator->program, evaluator->axesOfSteps);
    if (failed(account))
      return failure();
    evaluator->memoryAccount = std::move(*account);
  }
  evaluator->chunkOptions = chunks;
  if (usesChunks)
    evaluator->chunks = std::make_unique<SearchChunks>(
        evaluator->chunkOptions, evaluator->program, evaluator->order,
        evaluator->prepared, evaluator->query, evaluator->partCache,
        evaluator->machine, *evaluator->memoryAccount, partCacheMode,
        partKeyFault, evaluator->loggingRoot.has_value());
  return evaluator;
}

FailureOr<Evaluator::Priced> Evaluator::price(PartCache &cache,
                                              const Plan &plan,
                                              llvm::ArrayRef<unsigned> binding,
                                              double &partsCpu,
                                              double &eventsCpu) {
  PhaseScope pricing(*this, PricingPhase::Candidate);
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
  // Emitted outside the collector above: a pricing fault, or a cache that
  // disagrees with a fresh read, is a fault of the search itself rather than
  // of the plan.
  if (failed(checkUnitPricing("pricing a candidate's parts")))
    return failure();
  if (const std::optional<std::string> &mismatch = cache.checkFailure())
    return mlir::emitError(module.getLoc())
           << "distributed-search-strategies: " << *mismatch;
  // The parts tell a refused unit, which makes the plan infeasible, from a
  // part that can't be priced for another reason, which is a bad candidate
  // and takes precedence. A term kernel whose base case doesn't admit its
  // layout is refused (KernelCost::refused). Under the fixed plan every unit
  // rejection is a refusal. Under the sparse deriver only UnitEntry::refused()
  // is: a budget below the unit's tile, or a contract segment plans can't
  // express. A plan that doesn't fit its budget widens it instead.
  bool fixedUnits = query.getUnitPlans() == UnitPlans::Fixed;
  if (priced.parts) {
    for (const LeafPartsView::Kernel &kernel : priced.parts->kernels()) {
      const KernelCore &part = *kernel.core;
      if (part.cost.latency)
        continue;
      std::string reason = "kernel at " + debugString(part.kernel->getLoc()) +
                           " can't be priced: " + part.cost.rejection;
      if (part.cost.refused ||
          (part.cost.unit && (fixedUnits || part.cost.unit->refused()))) {
        if (!refusal)
          refusal = std::move(reason);
      } else if (!priced.badReason) {
        priced.badReason = std::move(reason);
      }
    }
    for (const LeafPartsView::Edge &edge : priced.parts->edges())
      if (edge.core && !edge.core->cost && !priced.badReason)
        priced.badReason = "collective at " +
                           debugString(edge.core->collective->getLoc()) +
                           " can't be planned: " + edge.core->unplannable;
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

EventList Evaluator::inRolloutOrder(const Plan &plan,
                                    llvm::ArrayRef<unsigned> binding,
                                    EventList events) {
  if (rolloutOrder == RolloutOrder::List || events.infeasible)
    return events;
  return scheduled(plan, binding, std::move(events));
}

Schedule Evaluator::scheduleOf(const Plan &plan, const EventList &events) {
  ScheduleGrouping grouping = scheduleGrouping(order, events);
  ScheduleOptions options;
  options.segments = grouping.segments;
  options.steps = grouping.steps;
  // Under a capacity, the scheduler reads the account's tiles and the
  // capacity less the bytes held at the account's least point. Both depend on
  // the plan alone, so they are read once for the bindings of one plan. The
  // scheduler's model holds no kernel buffers, so neither does that point.
  SmallVector<double> tiles;
  if (memoryAccount && machine.capacity) {
    PlanId id = planId(plan);
    if (!planTiles || !(planTiles->plan == id)) {
      SmallVector<double> pointHeld =
          memoryAccount->held(plan, /*withBuffers=*/false);
      planTiles = PlanTiles{
          id, {}, double(*machine.capacity) - *llvm::min_element(pointHeld)};
    }
    // Bindings may differ in which steps have events, so a step first met
    // here is read now.
    if (llvm::any_of(events.events, [&](const Event &event) {
          return !planTiles->byStep.count(event.step);
        })) {
      EventMemory memory = eventMemory(*memoryAccount, plan, events);
      for (auto [event, bytes] :
           llvm::zip_equal(events.events, memory.outputBytes))
        planTiles->byStep.try_emplace(event.step, bytes);
    }
    for (const Event &event : events.events)
      tiles.push_back(planTiles->byStep.lookup(event.step));
    options.tileBytes = tiles;
    options.capacity = planTiles->capacity;
  }
  return lns::schedule(events, machine, options);
}

FailureOr<WinnerSchedule> Evaluator::winnerSchedule(const Scored &scored,
                                                    bool measure,
                                                    double &simulationCpu) {
  FailureOr<EventList> listed = events(scored.plan, scored.binding);
  if (failed(listed))
    return failure();
  assert(!listed->infeasible && "only a feasible winner is ordered");
  auto found = schedules.find({planId(scored.plan), scored.binding});
  assert((found == schedules.end() ||
          found->second.events == listed->events.size()) &&
         "a kept schedule is applied to the list it was made for");
  Schedule schedule = found != schedules.end()
                          ? found->second.schedule
                          : scheduleOf(scored.plan, *listed);
  WinnerSchedule result;
  result.order = bodyOrders(order, *listed, schedule);
  if (!measure)
    return result;
  EventList ordered = scheduledList(*listed, schedule).events;
  FailureOr<CostRecord> record = [&] {
    CpuTimer timer(simulationCpu);
    return rollout(ordered, machine,
                   [&] { return mlir::emitError(module.getLoc()); });
  }();
  if (failed(record))
    return failure();
  OrderMoves moves = orderMoves(*listed, schedule.order);
  result.rolloutTime = record->time;
  result.modelTime = criticalPathModel(ordered, machine).time;
  result.moved = moves.moved;
  result.held = schedule.holds.size();
  result.pairsBroken = moves.pairsBroken;
  return result;
}

EventList Evaluator::scheduled(const Plan &plan,
                               llvm::ArrayRef<unsigned> binding,
                               EventList events, bool keep) {
  CpuTimer timer(scheduleCounts.cpu);
  // A binding is scheduled once: its record is read again after a walk, for
  // judging and for heuristics, and its schedule is the same each time.
  auto key = std::make_pair(planId(plan), Binding(binding));
  if (auto found = schedules.find(key); found != schedules.end()) {
    assert(found->second.events == events.events.size() &&
           "a kept schedule is applied to the list it was made for");
    ++scheduleCounts.reused;
    return scheduledList(events, found->second.schedule).events;
  }
  Schedule schedule = scheduleOf(plan, events);
  OrderMoves moves = orderMoves(events, schedule.order);
  ++scheduleCounts.lists;
  scheduleCounts.passes += schedule.passes.size();
  scheduleCounts.moved += moves.moved;
  scheduleCounts.held += schedule.holds.size();
  scheduleCounts.pairsBroken += moves.pairsBroken;
  EventList list = scheduledList(events, schedule).events;
  if (keep) {
    // The passes' records are only counted, so only the decisions are kept.
    schedule.passes.clear();
    schedules.emplace(std::move(key),
                      KeptSchedule{events.events.size(), std::move(schedule)});
  }
  return list;
}

FailureOr<LeafParts> Evaluator::detail(PartCache &cache, const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding,
                                       const Priced &priced) {
  assert(priced.parts && "only read parts have detail");
  FailureOr<LeafParts> parts = cache.detail(
      plan, binding, leafBindingsView(priced.decisions), *priced.parts);
  if (failed(parts))
    return mlir::emitError(module.getLoc())
           << "distributed-search-strategies: " << *cache.checkFailure();
  return parts;
}

FailureOr<const Scored *>
Evaluator::evaluate(const Plan &plan, std::optional<unsigned> parentUid,
                    function_ref<FailureOr<Binding>(const Plan &)> bind,
                    bool walk, unsigned walkMoves, Counters &counters,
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
  Scored scored{plan,     {}, {}, {}, reservedUid ? *reservedUid : reserveUid(),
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
  scored.accountOverflow = overflow;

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
  // Under greedy the walk rates bindings by their list order's model, its
  // start's included.
  std::optional<EventList> listedStart;
  if (rolloutOrder == RolloutOrder::Greedy)
    listedStart = start.events;
  {
    CpuTimer timer(counters.cpu.events);
    start.events =
        inRolloutOrder(plan, scored.binding, std::move(start.events));
  }
  // A bad candidate is rolled out as infeasible too, so that its log is
  // written before the search fails.
  FailureOr<CostRecord> startRecord = rollOut(start.events);
  if (failed(startRecord))
    return failure();
  scored.record = *startRecord;
  scored.startTime = startRecord->time;

  // The walk reads its ratings' parts with the same classification as the
  // start: a refused binding rates infinite and a bad one fails the search. An
  // infeasible start, or a plan without groups, is not walked.
  Priced *record = &start;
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
        if (!trial.badReason) {
          // Ratings read the list order unless the walk is scheduled too.
          if (rolloutOrder == RolloutOrder::GreedyWalk)
            return scheduled(plan, binding, std::move(trial.events),
                             /*keep=*/false);
          return std::move(trial.events);
        }
        InFlightDiagnostic diagnostic = mlir::emitError(module.getLoc());
        diagnostic << "distributed-search-strategies: lns candidate "
                   << scored.uid << " (plan " << formatGroups(plan.groups)
                   << ") can't be priced at walk binding [";
        llvm::interleaveComma(binding, diagnostic);
        diagnostic << "]: " << *trial.badReason;
        return failure();
      };
      auto rollOutTrial =
          [&](llvm::ArrayRef<unsigned> binding,
              const EventList &events) -> FailureOr<CostRecord> {
        if (rolloutOrder != RolloutOrder::Greedy)
          return rollOut(events);
        return rollOut(inRolloutOrder(plan, binding, EventList(events)));
      };
      result = mcpWalk(program, machine, plan, scored.binding,
                       listedStart ? *listedStart : start.events, *startRecord,
                       walkMoves, WalkHooks{priceTrial, rollOutTrial});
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
      {
        CpuTimer timer(counters.cpu.events);
        recordPriced->events = inRolloutOrder(plan, scored.binding,
                                              std::move(recordPriced->events));
      }
      walked = std::move(*recordPriced);
      record = &*walked;
    }
  }
  if (record->parts)
    scored.sumOfParts = sumLeafCost(*record->parts);

  // The record's full parts, read once for whichever needs them first: the
  // chunk estimate, memory-check, check-parts or the candidate log. A read
  // that failed has emitted why and isn't tried again.
  std::optional<LeafParts> recordParts;
  bool recordPartsFailed = false;
  auto readRecordParts = [&]() -> FailureOr<const LeafParts *> {
    if (!recordParts && !recordPartsFailed) {
      FailureOr<LeafParts> parts =
          detail(partCache, plan, scored.binding, *record);
      if (succeeded(parts))
        recordParts = std::move(*parts);
      else
        recordPartsFailed = true;
    }
    if (recordPartsFailed)
      return failure();
    return &*recordParts;
  };

  // The record binding refined, estimated with chunk runs at its stalls; the
  // walk compared bindings by their simulated times alone. Under
  // chunk-refine=credited or check it is credited first and refined only
  // when its credited time would beat the best refined plan's. That is a
  // heuristic: T_opt bounds T_est from below only where the credits are
  // optimistic (creditedRollout), so a plan skipped could have won. A failed
  // estimate fails the candidate once its log is written, unless reading its
  // parts failed, which fails it at once.
  bool estimateFailed = false;
  if (chunks && chunkOptions.mode == ChunkMode::Search && scored.feasible()) {
    auto emitEstimateError = [&] { return mlir::emitError(module.getLoc()); };
    // Under check mode every plan is estimated, but a plan credited mode
    // would skip keeps its plain record, ranking by its credited time, so
    // the search takes credited mode's path; its estimate is kept aside.
    std::optional<ChunkedRollout> estimated;
    bool credits = chunkOptions.refine != ChunkRefine::Always;
    if (credits) {
      FailureOr<SearchChunks::Credited> credited = chunks->creditThenEstimate(
          plan, scored.binding, record->decisions, *record->parts,
          record->events, scored.record, readRecordParts, emitEstimateError,
          bestRefined);
      if (failed(credited)) {
        estimateFailed = true;
      } else {
        scored.record.creditedTime = credited->creditedTime;
        if (credited->triggered)
          estimated = std::move(credited->estimated);
        else if (credited->estimated)
          scored.skippedEstimate = credited->estimated->record.time;
      }
    } else {
      FailureOr<ChunkedRollout> refined = chunks->estimate(
          plan, scored.binding, record->decisions, *record->parts,
          record->events, scored.record, readRecordParts, emitEstimateError);
      if (failed(refined))
        estimateFailed = true;
      else
        estimated = std::move(*refined);
    }
    if (estimated) {
      double creditedTime = scored.record.creditedTime;
      scored.record = std::move(estimated->record);
      scored.record.creditedTime = creditedTime;
      scored.record.refined = true;
      if (credits) {
        auto refined =
            std::make_pair(scored.record.overflow, scored.record.time);
        if (!bestRefined || refined < *bestRefined)
          bestRefined = refined;
      }
    }
  }

  // The parts memory-check, check-parts and the candidate log read. Their
  // CPU time is counted as logging.
  bool checksParts = partsCheck.plans > 0 && scored.feasible();
  if (record->parts && (memoryCheck || checksParts || loggingRoot)) {
    CpuTimer timer(counters.cpu.logging);
    if (failed(readRecordParts()))
      return failure();
  }

  if (memoryCheck && recordParts) {
    CpuTimer timer(counters.cpu.memory);
    ++counters.memory.checks;
    llvm::SmallVector<std::string> mismatches =
        describeMemoryMismatch(*memoryAccount, order, plan, *recordParts);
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

  // Checked before the log is written, so that a mismatched plan is logged
  // before the search fails.
  std::string partsMismatch;
  if (checksParts) {
    assert(recordParts && "a feasible record's parts were read");
    --partsCheck.plans;
    partsMismatch = checkPlanParts(scored, *recordParts, record->decisions);
  }

  if (loggingRoot) {
    CpuTimer timer(counters.cpu.logging);
    if (failed(writeLnsCandidateLog(
            module, *loggingRoot, scored, record->decisions,
            recordParts ? &*recordParts : nullptr, record->readError, progress,
            accountsMemory(),
            chunks && chunkOptions.mode == ChunkMode::Search &&
                chunkOptions.refine != ChunkRefine::Always)))
      return failure();
  }

  // A bad candidate's first error says why; this second one fails the search
  // and says where its parts are.
  auto failOutright = [&]() -> FailureOr<const Scored *> {
    InFlightDiagnostic diagnostic = mlir::emitError(module.getLoc());
    diagnostic << "distributed-search-strategies: lns candidate " << scored.uid
               << " failed; ";
    if (loggingRoot) {
      diagnostic << "its log is in "
                 << candidateLogDir(*loggingRoot, scored.uid);
    } else {
      diagnostic << "rerun with --set-distributed-logging=root=<dir> to get "
                    "its parts";
    }
    return failure();
  };
  if (estimateFailed)
    return failOutright();
  // The errors are on a bare location, since an op-based error would attach
  // the whole module as a note.
  if (start.badReason) {
    mlir::emitError(module.getLoc())
        << "distributed-search-strategies: lns candidate " << scored.uid
        << " (plan " << formatGroups(id.groups)
        << ") can't be priced: " << *start.badReason;
    return failOutright();
  }
  if (!partsMismatch.empty()) {
    mlir::emitError(module.getLoc())
        << "distributed-search-strategies: check-parts mismatch for lns "
           "candidate "
        << scored.uid << " (plan " << formatGroups(id.groups)
        << "): " << partsMismatch;
    return failOutright();
  }
  if (scored.record.infeasible) {
    ++counters.infeasible;
    if (!firstInfeasible)
      firstInfeasible = scored.record.infeasible;
  }
  return &memo.emplace(std::move(id), std::move(scored)).first->second;
}

Evaluator::Finalists Evaluator::finalists(unsigned count) const {
  std::vector<const Scored *> feasible;
  for (const Scored &scored : llvm::make_second_range(memo))
    if (scored.feasible())
      feasible.push_back(&scored);
  auto byRecord = [](const Scored *one, const Scored *other) {
    return std::make_tuple(one->record.overflow, one->record.rankTime(),
                           one->uid) < std::make_tuple(other->record.overflow,
                                                       other->record.rankTime(),
                                                       other->uid);
  };
  auto byPlainTime = [](const Scored *one, const Scored *other) {
    return std::tie(one->record.overflow, one->record.plainTime, one->uid) <
           std::tie(other->record.overflow, other->record.plainTime,
                    other->uid);
  };
  llvm::sort(feasible, byRecord);
  std::vector<const Scored *> chosen(
      feasible.begin(),
      feasible.begin() + std::min<size_t>(count, feasible.size()));
  // `feasible` is sorted by record, and a refined plan ranks by its refined
  // time, so the first refined one is the best.
  auto bestRefinedPlan = llvm::find_if(
      feasible, [](const Scored *scored) { return scored->record.refined; });
  if (bestRefinedPlan != feasible.end() &&
      !llvm::is_contained(chosen, *bestRefinedPlan))
    chosen.push_back(*bestRefinedPlan);
  auto plainBest = llvm::min_element(feasible, byPlainTime);
  if (plainBest == feasible.end())
    return {std::move(chosen), nullptr};
  if (!llvm::is_contained(chosen, *plainBest))
    chosen.push_back(*plainBest);
  return {std::move(chosen), *plainBest};
}

std::optional<llvm::json::Object> Evaluator::creditRankings() const {
  if (chunkOptions.mode != ChunkMode::Search ||
      chunkOptions.refine == ChunkRefine::Always)
    return std::nullopt;
  // The least (overflow, time, uid) by `timeOf`, over the feasible plans it
  // gives a time.
  auto bestBy = [&](function_ref<std::optional<double>(const Scored &)> timeOf)
      -> std::optional<llvm::json::Object> {
    std::optional<std::tuple<uint64_t, double, unsigned>> best;
    for (const Scored &scored : llvm::make_second_range(memo)) {
      std::optional<double> time =
          scored.feasible() ? timeOf(scored) : std::nullopt;
      if (!time)
        continue;
      auto key = std::make_tuple(scored.record.overflow, *time, scored.uid);
      if (!best || key < *best)
        best = key;
    }
    if (!best)
      return std::nullopt;
    return llvm::json::Object{{"uid", static_cast<int64_t>(std::get<2>(*best))},
                              {"time", std::get<1>(*best)}};
  };
  std::optional<llvm::json::Object> credited =
      bestBy([](const Scored &scored) { return scored.record.creditedTime; });
  if (!credited)
    return std::nullopt;
  llvm::json::Object rankings{{"credited", std::move(*credited)},
                              {"mixed", *bestBy([](const Scored &scored) {
                                 return scored.record.rankTime();
                               })}};
  if (chunkOptions.refine == ChunkRefine::Check)
    if (std::optional<llvm::json::Object> estimated =
            bestBy([](const Scored &scored) -> std::optional<double> {
              if (scored.record.refined)
                return scored.record.time;
              return scored.skippedEstimate;
            }))
      rankings["estimated"] = std::move(*estimated);
  return rankings;
}

FailureOr<Evaluator::JudgedFinalist>
Evaluator::judgeFinalist(const Scored &scored, Counters &counters) {
  assert(chunks && scored.feasible() && "a feasible plan is judged");
  FailureOr<Priced> priced = price(partCache, scored.plan, scored.binding,
                                   counters.cpu.parts, counters.cpu.events);
  if (failed(priced))
    return failure();
  {
    CpuTimer timer(counters.cpu.events);
    priced->events =
        inRolloutOrder(scored.plan, scored.binding, std::move(priced->events));
  }
  // The plan's simulated rollout, without the runs its estimate had.
  CostRecord plain = scored.record;
  plain.time = plain.plainTime;
  plain.runs.clear();
  assert(priced->events.events.size() ==
             plain.ops.size() + plain.events.size() &&
         "the events re-read are those the record was rolled out from");
  std::optional<LeafParts> parts;
  auto readParts = [&]() -> FailureOr<const LeafParts *> {
    if (!parts) {
      FailureOr<LeafParts> read =
          detail(partCache, scored.plan, scored.binding, *priced);
      if (failed(read))
        return failure();
      parts = std::move(*read);
    }
    return &*parts;
  };
  auto emitJudgeError = [&] {
    InFlightDiagnostic diagnostic = mlir::emitError(module.getLoc());
    diagnostic << "distributed-search-strategies: judging lns candidate "
               << scored.uid << ": ";
    return diagnostic;
  };
  FailureOr<SearchChunks::Judged> judged = chunks->judgeFinalist(
      scored.plan, scored.binding, priced->decisions, *priced->parts,
      priced->events, plain, readParts, emitJudgeError);
  if (failed(judged))
    return failure();
  LLVM_DEBUG(llvm::dbgs() << "lns finalist uid " << scored.uid << ": T_sim "
                          << plain.time << ", record " << scored.record.time
                          << ", judged " << judged->judged.time << " with "
                          << judged->judged.runs.size() << " runs\n");
  return JudgedFinalist{std::move(priced->events), std::move(judged->judged),
                        std::move(judged->proposed.stalls)};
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

FailureOr<EventList> Evaluator::recordEvents(const Plan &plan,
                                             llvm::ArrayRef<unsigned> binding) {
  FailureOr<EventList> listed = events(plan, binding);
  if (failed(listed))
    return failure();
  return inRolloutOrder(plan, binding, std::move(*listed));
}

FailureOr<LeafParts> Evaluator::answerParts(const Scored &scored) {
  AxisDecisions decisions =
      leafBindingsOf(program, scored.plan, scored.binding, *factors);
  LeafBindings view = leafBindingsView(decisions);
  FailureOr<LeafPartsView> cores = [&] {
    PhaseScope reading(*this, PricingPhase::Candidate);
    return partCache.read(scored.plan, scored.binding, view);
  }();
  if (failed(checkUnitPricing("reading the answer's parts")))
    return failure();
  if (failed(cores)) {
    if (partCache.checkFailure())
      return mlir::emitError(module.getLoc())
             << "distributed-search-strategies: " << *partCache.checkFailure();
    return failure();
  }
  FailureOr<LeafParts> parts =
      partCache.detail(scored.plan, scored.binding, view, *cores);
  if (failed(parts))
    return mlir::emitError(module.getLoc())
           << "distributed-search-strategies: " << *partCache.checkFailure();
  return parts;
}

std::string Evaluator::checkPlanParts(const Scored &scored,
                                      const LeafParts &parts,
                                      const AxisDecisions &decisions) {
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

std::optional<size_t> Evaluator::sparseAnswers() const {
  if (!archive)
    return std::nullopt;
  return archive->size() + medianArchive->size();
}

AxisDecisions Evaluator::decisions(const Scored &scored) {
  return leafBindingsOf(program, scored.plan, scored.binding, *factors);
}

//===----------------------------------------------------------------------===//
// SearchCore
//===----------------------------------------------------------------------===//

FailureOr<const Heuristics *> HeuristicsMemo::of(const Scored &scored,
                                                 Counters &counters) {
  PlanId id = planId(scored.plan);
  if (auto found = memo.find(id); found != memo.end())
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
  return &memo.emplace(std::move(id), std::move(*computed)).first->second;
}

FailureOr<llvm::ArrayRef<bool>>
HeuristicsMemo::criticalSteps(const Scored &scored, Counters &counters) {
  if (!scored.feasible())
    return llvm::ArrayRef<bool>{};
  FailureOr<const Heuristics *> scores = of(scored, counters);
  if (failed(scores))
    return failure();
  return llvm::ArrayRef<bool>((*scores)->criticalSteps);
}

namespace {

// GainLinks::Random's generator for search seed `seed`: seeded apart from the
// search's own, so that its stream doesn't repeat another seed's.
std::mt19937 linkDrawsOf(unsigned seed) {
  std::seed_seq sequence{seed, 1u};
  return std::mt19937(sequence);
}

} // namespace

SearchCore::SearchCore(const Settings &settings, Evaluator &evaluator)
    : settings(settings), evaluator(evaluator), rng(settings.seed),
      linkDraws(linkDrawsOf(settings.seed)),
      neighborhoods(
          kernelNeighborhoods(evaluator.getOrder(), evaluator.getStepAxes())),
      heuristicsMemo(evaluator) {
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
      settings.walk, settings.walkMoves, counters,
      SearchProgress{startTime, best}, knownOverflow, reservedUid);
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
  standIn.record.plainTime = std::numeric_limits<double>::infinity();
  standIn.record.creditedTime = std::numeric_limits<double>::infinity();
  standIn.record.overflow = overflow;
  standIn.accountOverflow = overflow;
  standIn.rollouts = 0;
  return &screenedPlans.emplace(std::move(id), std::move(standIn))
              .first->second;
}

bool SearchCore::entersByFit() const {
  return evaluator.getMachine().capacity &&
         settings.memoryEntry == MemoryEntry::Fit;
}

FailureOr<Plan> SearchCore::startPlan() {
  if (!entersByFit() || evaluator.accountOverflow(Plan{}, counters) == 0)
    return Plan{};
  unsigned drawsBefore = counters.memory.entryDraws;
  FailureOr<Plan> plan = entryPlan();
  counters.memory.startDraws = counters.memory.entryDraws - drawsBefore;
  return plan;
}

FailureOr<Plan> SearchCore::restartPlan() {
  if (entersByFit())
    return entryPlan();
  return randomPlan();
}

Plan SearchCore::randomPlan() {
  unsigned digits = 0;
  for (const LogicalAxis &axis : evaluator.getProgram().axes)
    digits += axis.primes.size();
  return randomRepair(evaluator.getProgram(), Plan{}, digits, rng);
}

uint64_t SearchCore::reliefTarget() const {
  return lns::reliefTarget(*evaluator.getMachine().capacity,
                           settings.memoryMargin);
}

FailureOr<llvm::SmallVector<double>>
SearchCore::tiedGains(const Draft &draft,
                      llvm::ArrayRef<MemoryPlacement> tied) {
  FailureOr<llvm::SmallVector<double>> gains = [&] {
    Evaluator::PhaseScope estimating(evaluator, PricingPhase::Estimate);
    return placementGains(estimateSources(), draft, tied);
  }();
  if (failed(gains))
    return evaluator.emitEstimateCheckFailure();
  // As in repair: a unit read that meets a fault leaves its estimate empty
  // rather than failing it.
  if (failed(evaluator.checkUnitPricing("a gain estimate")))
    return failure();
  return gains;
}

static void countRelief(const Relief &relief, Counters::ReliefCounts &counts) {
  counts.steps += relief.steps.size();
  for (const Relief::Step &step : relief.steps)
    counts.evictions += step.placement.evicted.size();
}

FailureOr<Relief> SearchCore::relieveDraft(Draft draft, uint64_t target,
                                           Counters::ReliefCounts &counts) {
  FailureOr<Relief> relief =
      relieve(*evaluator.getMemoryAccount(), evaluator.getProgram(),
              std::move(draft), target,
              [&](const Draft &plan, llvm::ArrayRef<MemoryPlacement> tied) {
                return tiedGains(plan, tied);
              },
              /*barred=*/{});
  if (succeeded(relief))
    countRelief(*relief, counts);
  return relief;
}

FailureOr<Plan> SearchCore::entryPlan() {
  assert(settings.entryDraws > 0 && "the option check refuses no draws");
  CpuTimer timer(counters.cpu.memory);
  const MemoryAccount &account = *evaluator.getMemoryAccount();
  uint64_t capacity = *evaluator.getMachine().capacity;
  unsigned draws = entryMissed ? 1 : settings.entryDraws;
  // Without kicks the kept draw is the one of least violation, as relief
  // ranks plans; with them, the walk ranks by overflow as the search does.
  bool walks = settings.entryKicks > 0;
  std::optional<std::pair<std::pair<uint64_t, uint64_t>, Plan>> least;
  for (unsigned draw = 0; draw < draws; ++draw) {
    ++counters.memory.entryDraws;
    FailureOr<Relief> relief = relieveDraft(
        Draft{randomPlan(), 0}, reliefTarget(), counters.memory.entryRelief);
    if (failed(relief))
      return failure();
    Plan &plan = relief->draft.plan;
    llvm::SmallVector<double> held = account.held(plan);
    uint64_t violation = memoryViolation(held, capacity);
    if (violation == 0) {
      ++counters.memory.entryPlans;
      entryMissed = false;
      kickHalvings = 0;
      return std::move(plan);
    }
    std::pair<uint64_t, uint64_t> rank{
        walks ? memoryOverflow(held, capacity) : 0, violation};
    if (!least || rank < least->first)
      least.emplace(rank, std::move(plan));
  }
  if (!walks) {
    ++counters.memory.entryUnfit;
    entryMissed = true;
    return std::move(least->second);
  }
  unsigned kicks = std::max(1u, settings.entryKicks >> kickHalvings);
  FailureOr<Plan> walked = walkEntry(std::move(least->second), kicks);
  if (failed(walked))
    return failure();
  if (memoryOverflow(account.held(*walked), capacity) == 0) {
    ++counters.memory.entryPlans;
    ++counters.memory.entryWalkedFit;
    entryMissed = false;
    kickHalvings = 0;
    return walked;
  }
  ++counters.memory.entryUnfit;
  entryMissed = true;
  if ((settings.entryKicks >> kickHalvings) > 1)
    ++kickHalvings;
  return walked;
}

FailureOr<Plan> SearchCore::walkEntry(Plan plan, unsigned kicks) {
  const MemoryAccount &account = *evaluator.getMemoryAccount();
  uint64_t capacity = *evaluator.getMachine().capacity;
  uint64_t overflow = memoryOverflow(account.held(plan), capacity);
  for (unsigned kick = 0; kick < kicks && overflow > 0; ++kick) {
    ++counters.memory.entryKicks;
    FailureOr<PressureRepair> repaired = lns::pressureRepair(
        account, evaluator.getProgram(), walkDestroy(plan, /*binding=*/{}),
        reliefTarget(),
        [&](const Draft &draft, llvm::ArrayRef<MemoryPlacement> tied) {
          return tiedGains(draft, tied);
        },
        [](const Draft &relieved) -> FailureOr<Plan> { return relieved.plan; });
    if (failed(repaired))
      return failure();
    countRelief(repaired->barred, counters.memory.entryRelief);
    if (repaired->again)
      countRelief(*repaired->again, counters.memory.entryRelief);
    Plan &child =
        repaired->again ? repaired->again->draft.plan : repaired->filled;
    uint64_t childOverflow = memoryOverflow(account.held(child), capacity);
    if (childOverflow <= overflow) {
      plan = std::move(child);
      overflow = childOverflow;
    }
  }
  return plan;
}

Draft SearchCore::walkDestroy(const Plan &plan,
                              llvm::ArrayRef<unsigned> binding,
                              DestroyKind *kind) {
  bool group = unitUniform(rng) < settings.entryGroupShare;
  if (kind)
    *kind = group ? DestroyKind::ColorGroup : DestroyKind::Random;
  if (group)
    return colorGroupDestroy(plan, binding, rng);
  unsigned sharded = shardedDigits(plan).size();
  unsigned largest = std::max(
      1u, unsigned(std::floor(settings.destroyFraction * double(sharded))));
  return randomDestroy(plan, binding, uniform(1, largest), rng);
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
    FailureOr<const Heuristics *> scores = heuristicsMemo.of(current, counters);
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
  FailureOr<const Heuristics *> scores = heuristicsMemo.of(current, counters);
  if (failed(scores))
    return failure();
  DigitScores net = netScores(**scores);
  std::vector<std::pair<Digit, Opportunity>> ranked;
  {
    CpuTimer timer(counters.cpu.estimates);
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

EstimateSources SearchCore::estimateSources() {
  EstimateSources sources = evaluator.estimateSources();
  sources.counts = &counters.estimates;
  sources.links = settings.gainLinks;
  if (settings.gainLinks == GainLinks::Random)
    sources.linkDraws = &linkDraws;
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
  return estimatedRepair(kind, placed, parent);
}

FailureOr<Plan> SearchCore::estimatedRepair(RepairKind kind,
                                            const Draft &placed,
                                            const Scored &parent) {
  // The parent's critical steps are read outside the estimates' timer, so
  // that their CPU stays under cpu.heuristics.
  FailureOr<llvm::ArrayRef<bool>> criticalSteps =
      heuristicsMemo.criticalSteps(parent, counters);
  if (failed(criticalSteps))
    return failure();
  CpuTimer timer(counters.cpu.estimates);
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

std::optional<uint64_t> SearchCore::pressureAim(const Scored &current) {
  std::optional<uint64_t> capacity = evaluator.getMachine().capacity;
  if (!capacity)
    return std::nullopt;
  // An infeasible plan loses to every feasible child, so its moves draw as
  // below the band. No back-off holds: one is only met from a feasible
  // current plan, which an infeasible child never replaces, and a restart
  // ends it.
  if (current.record.infeasible) {
    assert(!backedOffAt && "a back-off is only met from a feasible plan");
    return std::nullopt;
  }
  bool off = settings.memoryRepair == MemoryRepair::Off;
  uint64_t overflow = *current.accountOverflow;
  if (backedOffAt && overflow < *backedOffAt) {
    pressureShare = 1;
    backedOffAt.reset();
  }
  if (overflow > 0) {
    ++counters.memory.movesOver;
    if (off)
      return std::nullopt;
    // At the full share no random number is drawn, so the back-off changes
    // nothing until a pressure child misses.
    if (pressureShare < 1 && unitUniform(rng) >= pressureShare)
      return std::nullopt;
    return reliefTarget();
  }
  // In the band the current plan fits, so a band draw aims at the capacity:
  // `better` ranks a plan that fits by its time alone, and room under the
  // capacity would cost time.
  if (off || settings.pressureBandShare == 0)
    return std::nullopt;
  bool inBand = [&] {
    CpuTimer timer(counters.cpu.memory);
    return memoryOverflow(evaluator.getMemoryAccount()->held(current.plan),
                          reliefTarget()) > 0;
  }();
  if (!inBand)
    return std::nullopt;
  ++counters.memory.movesInBand;
  if (unitUniform(rng) >= settings.pressureBandShare)
    return std::nullopt;
  return *capacity;
}

FailureOr<Plan> SearchCore::pressureRepair(const Draft &draft,
                                           const Scored &parent, uint64_t aim) {
  ++counters.memory.pressureRepairs;
  // The fill's CPU goes to cpu.estimates and cpu.heuristics, and the rest to
  // cpu.memory.
  auto fillCpu = [&] {
    return counters.cpu.estimates + counters.cpu.heuristics;
  };
  Draft placed = placeWanted(evaluator.getProgram(), draft);
  double fillBefore = fillCpu();
  double repairCpu = 0;
  FailureOr<PressureRepair> repaired = [&] {
    CpuTimer timer(repairCpu);
    return lns::pressureRepair(
        *evaluator.getMemoryAccount(), evaluator.getProgram(),
        std::move(placed), aim,
        [&](const Draft &plan, llvm::ArrayRef<MemoryPlacement> tied) {
          return tiedGains(plan, tied);
        },
        [&](const Draft &relieved) {
          return estimatedRepair(RepairKind::Greedy, relieved, parent);
        });
  }();
  counters.cpu.memory += repairCpu - (fillCpu() - fillBefore);
  if (failed(repaired))
    return failure();
  countRelief(repaired->barred, counters.memory.pressureRelief);
  if (repaired->again)
    countRelief(*repaired->again, counters.memory.pressureRelief);
  return std::move(repaired->again ? repaired->again->draft.plan
                                   : repaired->filled);
}

FailureOr<const Scored *> SearchCore::run() {
  startTime = std::chrono::steady_clock::now();
  startCpu = processSeconds();
  FailureOr<Plan> startingPlan = startPlan();
  if (failed(startingPlan))
    return failure();
  if (std::optional<uint64_t> capacity = evaluator.getMachine().capacity) {
    CpuTimer timer(counters.cpu.memory);
    counters.memory.startViolation = memoryViolation(
        evaluator.getMemoryAccount()->held(*startingPlan), *capacity);
  }
  FailureOr<const Scored *> start = evaluateEntry(*startingPlan);
  if (failed(start))
    return failure();
  current = best = episodeBest = *start;
  episodeBestMoves = counters.moves;
  noteEpisodeOverflow(/*restarted=*/true);
  traceBest(*best, ConvergenceTrace::Source::Start, /*previous=*/nullptr);
  auto noteHeld = [&] {
    if (current->feasible() && current->record.overflow > 0)
      counters.memory.heldOverflow = true;
  };
  noteHeld();
  LLVM_DEBUG(llvm::dbgs() << "lns start: " << describe(*current) << "\n");

  // Moves since the restart, the last new best (the search's or the
  // episode's, as Settings::patienceScope says), or under patienceOnOverflow
  // the last fall of the episode's overflow.
  unsigned stale = 0;
  // Marks the search's last rollout when an evaluation since `rolloutsBefore`
  // rolled a plan out.
  auto noteRollout = [&](unsigned rolloutsBefore) {
    if (counters.rollouts != rolloutsBefore)
      lastRollout = {counters.moves, counters.restarts};
  };
  SearchEnd end;
  while (true) {
    if (counters.rollouts >= settings.rollouts) {
      end = SearchEnd::Rollouts;
      break;
    }
    if (counters.moves >= settings.moves) {
      end = SearchEnd::Moves;
      break;
    }
    if (stopsEarly()) {
      end = SearchEnd::EarlyStop;
      break;
    }
    unsigned rolloutsBefore = counters.rollouts;
    ++counters.moves;
    Plan childPlan;
    std::optional<uint64_t> aim;
    {
      // cpu.moves is the move's time less its heuristics, fix ranking,
      // estimates and memory work (the pressure repair's relief).
      auto rankingCpu = [&] {
        return counters.cpu.heuristics + counters.cpu.fix +
               counters.cpu.estimates + counters.cpu.memory;
      };
      double moveCpu = 0;
      double rankingBefore = rankingCpu();
      FailureOr<Draft> draft;
      FailureOr<Plan> repaired = failure();
      {
        CpuTimer timer(moveCpu);
        aim = pressureAim(*current);
        if (aim && settings.pressureWalkDestroys) {
          DestroyKind kind;
          draft = walkDestroy(current->plan, current->binding, &kind);
          ++counters.destroys[kind].used;
        } else
          draft = drawDestroy(*current);
        if (succeeded(draft))
          repaired = aim ? pressureRepair(*draft, *current, *aim)
                         : repair(*draft, *current);
      }
      counters.cpu.moves += moveCpu - (rankingCpu() - rankingBefore);
      if (failed(draft) || failed(repaired))
        return failure();
      childPlan = std::move(*repaired);
    }
    FailureOr<const Scored *> child = screen(childPlan, *current);
    if (failed(child))
      return failure();
    noteRollout(rolloutsBefore);
    // Read from the account overflows, which every child has whether it was
    // screened, rolled out or found infeasible, so that the back-off and the
    // counters don't depend on whether the child was screened.
    if (aim) {
      uint64_t parentOverflow = *current->accountOverflow;
      uint64_t childOverflow = *(*child)->accountOverflow;
      if (childOverflow == 0)
        ++counters.memory.pressureFit;
      if (childOverflow < parentOverflow)
        ++counters.memory.pressureImproved;
      if (planId(childPlan) == planId(current->plan))
        ++counters.memory.pressureParentAgain;
      if (parentOverflow > 0 && childOverflow >= parentOverflow) {
        pressureShare = std::max(settings.pressureFloor, pressureShare / 2);
        backedOffAt = parentOverflow;
      }
    }

    bool newBest = searchBetter(**child, best);
    if (newBest) {
      const Scored *previous = best;
      best = *child;
      ++counters.newBests;
      traceBest(*best, ConvergenceTrace::Source::Move, previous);
    }
    // A new best of the search is one of the episode too, since the episode's
    // best is never better than the search's.
    bool newEpisodeBest = searchBetter(**child, episodeBest);
    if (newEpisodeBest) {
      episodeBest = *child;
      episodeBestMoves = counters.moves;
    }
    bool progress = settings.patienceScope == PatienceScope::Episode
                        ? newEpisodeBest
                        : newBest;
    stale = progress ? 0 : stale + 1;
    // Accept a child that is not worse.
    bool accepted = !searchBetter(*current, *child);
    if (accepted) {
      current = *child;
      ++counters.accepted;
      noteHeld();
      if (noteEpisodeOverflow(/*restarted=*/false) &&
          settings.patienceOnOverflow)
        stale = 0;
    }
    LLVM_DEBUG(llvm::dbgs()
               << "lns move " << counters.moves << ": child "
               << describe(**child) << (newBest ? ", new best" : "")
               << (accepted ? ", accepted" : ", rejected") << "; current uid "
               << current->uid << ", best uid " << best->uid << "\n");

    if (stale > settings.patience) {
      endEpisode(/*restarted=*/true);
      FailureOr<Plan> restart = restartPlan();
      if (failed(restart))
        return failure();
      rolloutsBefore = counters.rollouts;
      FailureOr<const Scored *> fresh = evaluateEntry(*restart);
      if (failed(fresh))
        return failure();
      // The restart plan becomes the current plan whatever its record, and is
      // kept if it is a new best, so the search never loses it.
      current = episodeBest = *fresh;
      episodeBestMoves = counters.moves;
      noteEpisodeOverflow(/*restarted=*/true);
      pressureShare = 1;
      backedOffAt.reset();
      noteHeld();
      stale = 0;
      ++counters.restarts;
      noteRollout(rolloutsBefore);
      if (searchBetter(*current, best)) {
        const Scored *previous = best;
        best = current;
        traceBest(*best, ConvergenceTrace::Source::Restart, previous);
      }
      LLVM_DEBUG(llvm::dbgs()
                 << "lns restart " << counters.restarts << " after move "
                 << counters.moves << ": " << describe(*current)
                 << "; best uid " << best->uid << "\n");
    }
  }
  endEpisode(/*restarted=*/false);
  trace.end = ConvergenceTrace::End{end, effortSoFar()};
  if (!evaluator.judgesFinalists() || !best->feasible())
    return best;
  FailureOr<JudgedAnswer> answer = judgeFinalists(evaluator, counters);
  if (failed(answer))
    return failure();
  judged = std::move(*answer);
  traceBest(judged->scored, ConvergenceTrace::Source::Finish,
            /*previous=*/nullptr);
  return &judged->scored;
}

ConvergenceTrace::Effort SearchCore::effortSoFar() const {
  return effortSince(startTime, startCpu, counters, evaluator);
}

void SearchCore::traceBest(const Scored &found, ConvergenceTrace::Source source,
                           const Scored *previous) {
  appendBest(trace, found, source, previous, settings.earlyStop.epsilon,
             effortSoFar());
}

bool SearchCore::stopsEarly() {
  const EarlyStop &rule = settings.earlyStop;
  if (rule.mode == EarlyStopMode::Off)
    return false;
  // Asked before the stop point is checked, so that under Check the release
  // is recorded even when idle moves held first.
  bool released = floorReleased();
  if (trace.stop)
    return false;
  std::optional<EarlyStopRule> held;
  if (released && earlyStopReached(trace, counters.rollouts, counters.restarts,
                                   rule, settings.earlyStopMinStall()))
    held = EarlyStopRule::Stall;
  else if (idleMovesReached(counters.moves, counters.restarts, lastRollout,
                            rule, settings.earlyStopIdleMoves()))
    held = EarlyStopRule::IdleMoves;
  if (!held)
    return false;
  // While the best plan overflows, a recent fall of the episode's overflow
  // may still lead below the best's, which the rules' clocks don't see: they
  // run on rollouts and moves since a new best or rollout. Any fall counts,
  // however far the episode is above the best.
  if (rule.overflowHold && overflowFellAt && *best->accountOverflow > 0 &&
      counters.moves - *overflowFellAt < settings.patience) {
    ++counters.memory.earlyStopHeld;
    return false;
  }
  trace.stop = ConvergenceTrace::StopPoint{*held, effortSoFar(),
                                           trace.bests.size(), lastRollout};
  return rule.mode == EarlyStopMode::On;
}

bool SearchCore::floorReleased() {
  if (trace.floorRelease)
    return true;
  const EarlyStop &rule = settings.earlyStop;
  if (rule.minRollouts) {
    if (counters.rollouts < *rule.minRollouts)
      return false;
  } else if (rule.minSeconds > 0) {
    if (floorAskedAt == counters.rollouts)
      return false;
    floorAskedAt = counters.rollouts;
    if (effortSoFar().cpuSeconds < rule.minSeconds)
      return false;
  }
  trace.floorRelease = effortSoFar();
  return true;
}

bool SearchCore::noteEpisodeOverflow(bool restarted) {
  if (restarted) {
    episodeLeastOverflow.reset();
    overflowFellAt.reset();
  }
  // Without a capacity there is no overflow; an infeasible plan's overflow
  // ranks nothing, since every feasible plan beats it.
  if (!current->accountOverflow || !current->feasible())
    return false;
  uint64_t overflow = *current->accountOverflow;
  if (!episodeLeastOverflow) {
    episodeLeastOverflow = overflow;
    return false;
  }
  if (overflow >= *episodeLeastOverflow)
    return false;
  episodeLeastOverflow = overflow;
  overflowFellAt = counters.moves;
  ++counters.memory.overflowFalls;
  return true;
}

void SearchCore::endEpisode(bool restarted) {
  trace.episodes.push_back({standingOf(*episodeBest), episodeBestMoves,
                            counters.moves, counters.rollouts, restarted});
}

//===----------------------------------------------------------------------===//
// Shared by the search strategies
//===----------------------------------------------------------------------===//

ConvergenceTrace::Standing standingOf(const Scored &scored) {
  ConvergenceTrace::Standing standing{scored.uid, std::nullopt, 0};
  if (scored.feasible()) {
    standing.time = scored.record.rankTime();
    standing.overflow = scored.record.overflow;
  }
  return standing;
}

ConvergenceTrace::Effort
effortSince(std::chrono::steady_clock::time_point start, double startCpu,
            const Counters &counters, const Evaluator &evaluator) {
  ConvergenceTrace::Effort effort;
  effort.moves = counters.moves;
  effort.rollouts = counters.rollouts;
  effort.plans = counters.plans;
  effort.restarts = counters.restarts;
  // cpu.logging also holds the parts read for memory-check and check-parts.
  effort.cpuSeconds = processSeconds() - startCpu - counters.cpu.logging;
  effort.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  effort.answers = evaluator.sparseAnswers();
#if defined(__linux__)
  // ru_maxrss is in kilobytes on Linux.
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) == 0)
    effort.peakResidentBytes = static_cast<uint64_t>(usage.ru_maxrss) * 1024;
#endif
  return effort;
}

void appendBest(ConvergenceTrace &trace, const Scored &found,
                ConvergenceTrace::Source source, const Scored *previous,
                double epsilon, const ConvergenceTrace::Effort &effort) {
  std::optional<double> gain;
  if (previous && previous->feasible() && found.feasible() &&
      previous->record.overflow == found.record.overflow) {
    // `found` ranks below `previous` at equal overflow, so `previous`'s time
    // is positive.
    assert(previous->record.rankTime() > 0 && "a new best ranks lower");
    gain = (previous->record.rankTime() - found.record.rankTime()) /
           previous->record.rankTime();
  }
  ConvergenceTrace::Standing standing = standingOf(found);
  bool significant = isSignificantBest(trace, standing, source, epsilon);
  trace.bests.push_back({standing, source, gain, significant, effort});
}

FailureOr<JudgedAnswer> judgeFinalists(Evaluator &evaluator,
                                       Counters &counters) {
  auto rank = [](const Scored &scored) {
    return std::make_tuple(scored.record.overflow, scored.record.time,
                           scored.uid);
  };
  Evaluator::Finalists finalists =
      evaluator.finalists(evaluator.getChunkOptions().finalists);
  assert(!finalists.plans.empty() && "the search holds a feasible plan");
  std::optional<JudgedAnswer> judged;
  for (const Scored *finalist : finalists.plans) {
    FailureOr<Evaluator::JudgedFinalist> found =
        evaluator.judgeFinalist(*finalist, counters);
    if (failed(found))
      return failure();
    Scored scored = *finalist;
    scored.record.time = found->judged.time;
    scored.record.runs = found->judged.runs;
    scored.record.refined = true;
    if (!judged || rank(scored) < rank(judged->scored))
      judged = JudgedAnswer{std::move(scored), std::move(*found),
                            finalists.plainBest};
  }
  return std::move(*judged);
}

//===----------------------------------------------------------------------===//
// Entry point
//===----------------------------------------------------------------------===//

FailureOr<std::unique_ptr<Evaluator>>
buildEvaluator(ModuleOp module, const LnsOptions &options) {
  return Evaluator::build(module, options.dumpKernelModulesTo,
                          options.partCache, options.units, options.partsCheck,
                          options.memory, options.partKeyFault, options.chunks,
                          options.rolloutOrder);
}

FailureOr<LnsWinner>
finishSearch(ModuleOp module, const LnsOptions &options, Evaluator &evaluator,
             const Scored &answer, Counters counters,
             const ConvergenceTrace &trace, const JudgedAnswer *judged,
             double cpuStart, std::chrono::steady_clock::time_point wallStart) {
  assert((!judged || &answer == &judged->scored) &&
         "the chunk runs written are the judged answer's");
  // Each pricing step checks for faults as it ends; this check catches a
  // fault from any pricing outside those steps before the answer is reported.
  if (failed(evaluator.checkUnitPricing("the search's last move")))
    return failure();
  counters.cpu.memory += evaluator.getMemoryBuildSeconds();
  bool accountsMemory = evaluator.accountsMemory();
  std::optional<uint64_t> capacity = evaluator.getMachine().capacity;
  bool feasible = answer.feasible();
  // The answer's units as the sparse deriver priced them in the search.
  // Search mode doesn't write the unit level of the cost cache, so they are
  // kept there for distributed-manifest-units.
  std::optional<llvm::json::Array> winnerUnits;
  // The answer's runs are written only where the program emits its chunks.
  bool writesChunks = feasible && judged &&
                      !judged->finalist.judged.runs.empty() &&
                      evaluator.getMachine().overlap == Overlap::Emit;
  std::vector<ChunkWrite> chunkWrites;
  SmallVector<bool> writtenRuns;
  if ((options.units.plans == UnitPlans::Sparse && feasible) || writesChunks) {
    FailureOr<LeafParts> parts = evaluator.answerParts(answer);
    if (failed(parts))
      return failure();
    if (writesChunks)
      chunkWrites = lns::chunkWrites(
          judged->finalist.events, judged->finalist.judged.runs,
          evaluator.getOrder(), evaluator.getProgram(), *parts,
          options.chunks.runs.maxChunks, &writtenRuns);
    if (options.units.plans == UnitPlans::Sparse && feasible) {
      evaluator.keepSparseAnswers(answer, *parts);
      winnerUnits.emplace();
      for (const KernelPart &part : parts->kernels)
        if (part.cost.unit)
          if (std::optional<llvm::json::Object> unit =
                  winnerUnitToJson(part, *part.cost.unit))
            winnerUnits->push_back(std::move(*unit));
    }
  }
  // Runs planned on list order are written as their items stand in the IR,
  // so the order they were planned in stays.
  std::optional<WinnerSchedule> winnerSchedule;
  bool writesOrder =
      !(writesChunks && options.rolloutOrder == RolloutOrder::List);
  // The schedule is measured for the log alone.
  bool logs = evaluator.getLoggingRoot().has_value();
  if (options.scheduleWinner && feasible && (writesOrder || logs)) {
    FailureOr<WinnerSchedule> scheduled = evaluator.winnerSchedule(
        answer, /*measure=*/logs, counters.cpu.simulation);
    if (failed(scheduled))
      return failure();
    winnerSchedule = std::move(*scheduled);
  }
  if (const std::optional<std::string> &root = evaluator.getLoggingRoot()) {
    std::chrono::duration<double> wall =
        std::chrono::steady_clock::now() - wallStart;
    std::optional<llvm::json::Object> chunkWinner;
    if (judged)
      chunkWinner = chunkWinnerToJson(*judged, llvm::count(writtenRuns, true));
    std::optional<ChunkRefine> chunkRefine;
    if (options.chunks.mode == ChunkMode::Search)
      chunkRefine = options.chunks.refine;
    if (failed(writeLnsMainInfo(
            module, *root, evaluator.getProgram().axes.size(), answer,
            options.settings, counters, trace, evaluator.getPartCache(),
            evaluator.getMedianPartCache(), evaluator.getSparseStats(),
            winnerUnits, accountsMemory, capacity, evaluator.getChunkCounters(),
            chunkRefine, evaluator.creditRankings(), evaluator.getChunkStudy(),
            evaluator.getServedStalls(), std::move(chunkWinner),
            evaluator.getScheduleCounts(),
            winnerSchedule ? &*winnerSchedule : nullptr, writesOrder,
            processSeconds() - cpuStart, wall.count())))
      return failure();
  }
  if (!feasible) {
    mlir::emitError(module.getLoc())
        << "distributed-search-strategies: no viable candidate found (every "
           "plan the search evaluated was infeasible; the first: "
        << *evaluator.getFirstInfeasible() << ")";
    return failure();
  }
  if (uint64_t overflow = answer.record.overflow; overflow > 0)
    mlir::emitWarning(module.getLoc())
        << "distributed-search-strategies: the plan search's answer "
           "overflows the device memory capacity by "
        << overflow << " bytes";
  std::vector<BodyOrder> order;
  if (winnerSchedule && writesOrder)
    order = std::move(winnerSchedule->order);
  return LnsWinner{evaluator.decisions(answer),
                   evaluator.getFactors(),
                   counters,
                   trace,
                   answer,
                   capacity,
                   std::move(chunkWrites),
                   options.chunks.runs.maxChunks,
                   std::move(order)};
}

FailureOr<LnsWinner> runLnsStrategy(ModuleOp module,
                                    const LnsOptions &options) {
  double cpuStart = processSeconds();
  auto wallStart = std::chrono::steady_clock::now();
  FailureOr<std::unique_ptr<Evaluator>> evaluator =
      buildEvaluator(module, options);
  if (failed(evaluator))
    return failure();
  SearchCore core(options.settings, **evaluator);
  FailureOr<const Scored *> answer = core.run();
  if (failed(answer))
    return failure();
  const std::optional<JudgedAnswer> &judged = core.getJudged();
  return finishSearch(module, options, **evaluator, **answer,
                      core.getCounters(), core.getTrace(),
                      judged ? &*judged : nullptr, cpuStart, wallStart);
}

} // namespace mlir::enzyme::distributed::lns
