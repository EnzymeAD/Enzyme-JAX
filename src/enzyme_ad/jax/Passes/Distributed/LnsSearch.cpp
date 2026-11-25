#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SearchLogging.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Timer.h"

#include <algorithm>
#include <cassert>
#include <cmath>

#define DEBUG_TYPE "distributed-lns-search"

namespace mlir::enzyme::distributed::lns {

namespace {

double processSeconds() {
  return llvm::TimeRecord::getCurrentTime(/*Start=*/false).getProcessTime();
}

// Adds the process time from its construction to its destruction to `total`.
class CpuTimer {
public:
  explicit CpuTimer(double &total) : total(total), start(processSeconds()) {}
  ~CpuTimer() { total += processSeconds() - start; }

private:
  double &total;
  double start;
};

std::string describe(const Scored &scored) {
  std::string text = "uid " + std::to_string(scored.uid) + " plan " +
                     formatGroups(planId(scored.plan).groups) + " ";
  if (scored.record.infeasible)
    return text + "infeasible";
  return text + std::to_string(scored.record.time) + " ns";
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

// MCTS's axis_bindings shape: for each logical axis in DigitProgram::axes
// order (the indices a group's `axes` use), its distributed.logging_id and its
// factors' printed types, so readers join either strategy's candidates against
// op_axis_tags.json alike.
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

// <root>/Candidates/<uid>, the directory a rolled-out plan's log is written to.
llvm::SmallString<128> candidateLogDir(llvm::StringRef root, unsigned uid) {
  llvm::SmallString<128> dir(root);
  llvm::sys::path::append(dir, "Candidates", llvm::Twine(uid));
  return dir;
}

// Writes Candidates/<uid>/info.json and parts.json for a plan rolled out.
// parts.json is `{"error": readError}` when `parts` is null (the parts could
// not be read).
//
// info.json's fields follow MCTS's candidate log where they mean the same:
//  - `uid`, `parent_uid` and `axis_bindings`;
//  - `priced_ok`, which here means feasible;
//  - `summary`, only for a feasible plan, with the rollout's time beside the
//    sum of the parts;
//  - the scoring order: `scored_sequence` (the uid) and `scored_at_ms`.
// The plan's own fields are `strategy`, `plan`, `plan_id`, `binding` and
// `infeasible`; `running_best_rollout_time` is the best time among the plans
// met so far, this one included, null while none is feasible.
LogicalResult writeLnsCandidateLog(ModuleOp module, llvm::StringRef root,
                                   const Scored &scored,
                                   const AxisDecisions &decisions,
                                   const LeafParts *parts,
                                   llvm::StringRef readError,
                                   const SearchProgress &progress) {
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
  info["running_best_rollout_time"] =
      jsonDoubleOrNull(runningBest->record.time);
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

// Writes <root>/Main/info.json once the search has ended.
LogicalResult writeLnsMainInfo(ModuleOp module, llvm::StringRef root,
                               unsigned numLogicalAxes, const Scored &answer,
                               const Settings &settings,
                               const Counters &counters, double cpuTotal,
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
  info["num_candidates_scored"] = static_cast<int64_t>(counters.rollouts);
  info["num_candidates_failed"] = static_cast<int64_t>(counters.failed);
  info["lns"] = llvm::json::Object{
      {"budget", static_cast<int64_t>(settings.rollouts)},
      {"rollouts", static_cast<int64_t>(counters.rollouts)},
      {"moves", static_cast<int64_t>(counters.moves)},
      {"met_plan_hits", static_cast<int64_t>(counters.metPlanHits)},
      {"restarts", static_cast<int64_t>(counters.restarts)},
      {"new_bests", static_cast<int64_t>(counters.newBests)},
      {"accepted", static_cast<int64_t>(counters.accepted)},
      {"infeasible", static_cast<int64_t>(counters.infeasible)},
      {"failed", static_cast<int64_t>(counters.failed)},
      {"wall_seconds", wallSeconds},
      {"cpu_seconds", llvm::json::Object{
                          {"moves", counters.cpu.moves},
                          {"binding", counters.cpu.binding},
                          {"parts", counters.cpu.parts},
                          {"events", counters.cpu.events},
                          {"simulation", counters.cpu.simulation},
                          {"total", cpuTotal},
                      }}};

  llvm::SmallString<128> path(root);
  llvm::sys::path::append(path, "Main", "info.json");
  return writeJsonAtomically(module, path, llvm::json::Value(std::move(info)));
}

} // namespace

bool searchBetter(const Scored &a, const Scored *b) {
  if (!b)
    return true;
  if (a.feasible() != b->feasible())
    return a.feasible();
  return a.feasible() && better(a.record, b->record);
}

//===----------------------------------------------------------------------===//
// Evaluator
//===----------------------------------------------------------------------===//

Evaluator::Evaluator(ModuleOp module, DigitProgram program,
                     std::shared_ptr<LeafFactors> factors,
                     PreparedProgram prepared, ProgramOrder order,
                     Machine machine, llvm::StringRef dumpKernelModulesTo,
                     bool failOnBadCandidate)
    : module(module), program(std::move(program)), factors(std::move(factors)),
      prepared(std::move(prepared)),
      query(this->prepared.setup, dumpKernelModulesTo, UnitPlans::Fixed),
      order(std::move(order)), machine(std::move(machine)),
      failOnBadCandidate(failOnBadCandidate) {
  if (auto root = module->getAttrOfType<StringAttr>("distributed.logging_root"))
    loggingRoot = root.getValue().str();
}

FailureOr<std::unique_ptr<Evaluator>>
Evaluator::build(ModuleOp module, llvm::StringRef dumpKernelModulesTo,
                 bool failOnBadCandidate) {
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
  Machine machine = Machine::build(*findUniquePhysicalMesh(module), *program,
                                   MachineOptions{});
  return std::unique_ptr<Evaluator>(
      new Evaluator(module, std::move(*program), std::move(factors),
                    std::move(*prepared), std::move(*order), std::move(machine),
                    dumpKernelModulesTo, failOnBadCandidate));
}

FailureOr<const Scored *>
Evaluator::evaluate(const Plan &plan, std::optional<unsigned> parentUid,
                    function_ref<Binding(const Plan &)> bind,
                    Counters &counters, const SearchProgress &progress) {
  assert(!legality(program, plan) && "only legal plans are evaluated");
  PlanId id = planId(plan);
  if (auto found = memo.find(id); found != memo.end()) {
    ++counters.metPlanHits;
    return &found->second;
  }

  ++counters.rollouts;
  Scored scored{plan, {}, {}, {}, counters.rollouts, parentUid};
  {
    CpuTimer timer(counters.cpu.binding);
    scored.binding = bind(plan);
  }

  // A plan that can't run is rolled out as an empty, infeasible event list,
  // so its record has the rollout's infeasible form.
  std::optional<std::string> refusal;
  std::optional<std::string> badReason;
  std::optional<LeafParts> parts;
  std::string readError;
  AxisDecisions decisions;
  {
    CpuTimer timer(counters.cpu.parts);
    decisions = this->decisions(scored);
    LeafBindings view = leafBindingsView(decisions);
    ErrorCollector errors(module.getContext(),
                          "the plan's parts can't be read");
    FailureOr<LeafParts> read = leafParts(prepared, query, leafResolver(view));
    if (failed(read)) {
      readError = errors.str();
      badReason = readError;
    } else {
      parts = std::move(*read);
      scored.sumOfParts = sumLeafCost(*parts);
    }
  }
  // The parts tell a unit the fixed plan refuses, which makes the plan
  // infeasible, from a part that can't be priced for another reason, which is
  // a bad candidate and takes precedence.
  if (parts) {
    for (const KernelPart &part : parts->kernels) {
      if (part.cost.latency)
        continue;
      std::string reason = "kernel at " + debugString(part.kernel->getLoc()) +
                           " can't be priced: " + part.cost.rejection;
      if (part.cost.unit) {
        if (!refusal)
          refusal = std::move(reason);
      } else if (!badReason) {
        badReason = std::move(reason);
      }
    }
    for (const CollectivePart &part : parts->collectives)
      if (!part.cost && !badReason)
        badReason = "collective at " + debugString(part.collective->getLoc()) +
                    " can't be planned: " + part.unplannable;
  }

  // A bad candidate is rolled out as infeasible too, so that under
  // fail-on-bad-candidate its log is written before the search fails.
  EventList events;
  if (badReason) {
    events.infeasible = badReason;
  } else if (refusal) {
    events.infeasible = std::move(refusal);
  } else {
    CpuTimer timer(counters.cpu.events);
    events = boundEvents(order, *parts, machine);
  }

  FailureOr<CostRecord> record;
  {
    CpuTimer timer(counters.cpu.simulation);
    record = rollout(events, machine,
                     [&] { return mlir::emitError(module.getLoc()); });
  }
  if (failed(record))
    return failure();
  scored.record = std::move(*record);

  if (loggingRoot && failed(writeLnsCandidateLog(
                         module, *loggingRoot, scored, decisions,
                         parts ? &*parts : nullptr, readError, progress)))
    return failure();

  if (badReason) {
    if (failOnBadCandidate) {
      // On a bare location, since an op-based error would attach the whole
      // module as a note.
      mlir::emitError(module.getLoc())
          << "distributed-search-strategies: lns candidate " << scored.uid
          << " (plan " << formatGroups(id.groups)
          << ") can't be priced: " << *badReason;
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

AxisDecisions Evaluator::decisions(const Scored &scored) {
  return leafBindingsOf(program, scored.plan, scored.binding, *factors);
}

//===----------------------------------------------------------------------===//
// SearchCore
//===----------------------------------------------------------------------===//

SearchCore::SearchCore(const Settings &settings, Evaluator &evaluator)
    : settings(settings), evaluator(evaluator), rng(settings.seed) {}

unsigned SearchCore::uniform(unsigned low, unsigned high) {
  return std::uniform_int_distribution<unsigned>(low, high)(rng);
}

FailureOr<const Scored *>
SearchCore::evaluate(const Plan &plan, std::optional<unsigned> parentUid) {
  return evaluator.evaluate(
      plan, parentUid, [&](const Plan &toBind) { return bind(toBind); },
      counters, SearchProgress{startTime, best});
}

Binding SearchCore::bind(const Plan &plan) {
  return firstFitBinding(evaluator.getProgram(), plan);
}

FailureOr<const Scored *> SearchCore::screen(const Plan &child,
                                             const Scored &parent) {
  return evaluate(child, parent.uid);
}

Plan SearchCore::startPlan() { return Plan{}; }

Plan SearchCore::restartPlan() {
  unsigned digits = 0;
  for (const LogicalAxis &axis : evaluator.getProgram().axes)
    digits += axis.primes.size();
  return randomRepair(Plan{}, digits);
}

SearchCore::Draft SearchCore::drawDestroy(const Scored &current) {
  unsigned sharded = shardedDigits(current.plan).size();
  unsigned largest = std::max(
      1u, unsigned(std::floor(settings.destroyFraction * double(sharded))));
  return randomDestroy(current, uniform(1, largest));
}

Plan SearchCore::repair(const Draft &draft) {
  return randomRepair(draft.plan, draft.removed);
}

const Scored *SearchCore::finish() { return best; }

SearchCore::Draft SearchCore::randomDestroy(const Scored &current,
                                            unsigned size) {
  llvm::SmallVector<ShardedDigit> digits = shardedDigits(current.plan);
  unsigned taken = std::min<unsigned>(size, digits.size());
  // A partial Fisher-Yates shuffle: the first `taken` digits are a uniform
  // sample without replacement.
  for (unsigned index = 0; index < taken; ++index)
    std::swap(digits[index], digits[uniform(index, digits.size() - 1)]);
  digits.truncate(taken);
  return {drop(current.plan, digits), taken};
}

Plan SearchCore::randomRepair(const Plan &draft, unsigned removed) {
  const DigitProgram &program = evaluator.getProgram();
  Plan plan = draft;
  unsigned additions = uniform(0, removed + 1);
  for (unsigned added = 0; added < additions; ++added) {
    auto candidates = addable(program, plan);
    if (candidates.empty())
      break;
    const auto &[digit, groups] = candidates[uniform(0, candidates.size() - 1)];
    plan = add(program, plan, digit, groups[uniform(0, groups.size() - 1)]);
  }
  assert(!legality(program, plan) && "a repair keeps the plan legal");
  return plan;
}

FailureOr<const Scored *> SearchCore::run() {
  startTime = std::chrono::steady_clock::now();
  FailureOr<const Scored *> start = evaluate(startPlan(), std::nullopt);
  if (failed(start))
    return failure();
  current = best = *start;
  LLVM_DEBUG(llvm::dbgs() << "lns start: " << describe(*current) << "\n");

  // Moves since the last new best or restart.
  unsigned stale = 0;
  double searchRollouts = (1 - settings.finishFraction) * settings.rollouts;
  while (counters.rollouts < searchRollouts &&
         counters.moves < settings.moves) {
    ++counters.moves;
    Plan childPlan;
    {
      CpuTimer timer(counters.cpu.moves);
      childPlan = repair(drawDestroy(*current));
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
    }
    LLVM_DEBUG(llvm::dbgs()
               << "lns move " << counters.moves << ": child "
               << describe(**child) << (newBest ? ", new best" : "")
               << (accepted ? ", accepted" : ", rejected") << "; current uid "
               << current->uid << ", best uid " << best->uid << "\n");

    if (stale > settings.patience) {
      FailureOr<const Scored *> fresh = evaluate(restartPlan(), std::nullopt);
      if (failed(fresh))
        return failure();
      // The restart plan becomes the current plan whatever its record, and is
      // kept if it is a new best, so the search never loses it.
      current = *fresh;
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
      module, options.dumpKernelModulesTo, options.failOnBadCandidate);
  if (failed(evaluator))
    return failure();
  SearchCore core(options.settings, **evaluator);
  FailureOr<const Scored *> answer = core.run();
  if (failed(answer))
    return failure();
  if (const std::optional<std::string> &root = (*evaluator)->getLoggingRoot()) {
    std::chrono::duration<double> wall =
        std::chrono::steady_clock::now() - wallStart;
    if (failed(writeLnsMainInfo(module, *root,
                                (*evaluator)->getProgram().axes.size(),
                                **answer, options.settings, core.getCounters(),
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
  return LnsWinner{(*evaluator)->decisions(**answer),
                   (*evaluator)->getFactors(), core.getCounters(), **answer};
}

} // namespace mlir::enzyme::distributed::lns
