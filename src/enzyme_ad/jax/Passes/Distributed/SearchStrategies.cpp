#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CheckParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SearchLogging.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace mlir::enzyme::distributed {
using namespace mlir::enzyme::axis;

#define GEN_PASS_DEF_DISTRIBUTEDSEARCHSTRATEGIESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

// distributed-search-strategies: chooses how each logical axis is distributed
// by a plan search (runLnsStrategy, LnsSearch.h) and binds the winner's
// decisions into the module in place, for the search lowering pipeline to
// lower. Under a logging root it first writes the search-wide logs
// (logical_axes.json, op_axis_tags.json), which the search's candidate logs
// refer to.
namespace {

// log-progress's convergence lines, one per change of the best plan
// (lns::ConvergenceTrace). They hold only what a seed fixes, so that two
// runs' logs can be compared whole. The effort's times and memory are left to
// Main/info.json, as are the episodes' bests: a search that has met every
// plan restarts thousands of times.
static void logConvergenceTrace(const lns::ConvergenceTrace &trace,
                                bool accountsMemory) {
  for (auto [index, change] : llvm::enumerate(trace.bests)) {
    const lns::ConvergenceTrace::Standing &standing = change.standing;
    const lns::ConvergenceTrace::Effort &effort = change.effort;
    llvm::errs() << "distributed-search-strategies: lns best " << index + 1
                 << ": " << lns::describeBestSource(change.source) << ", uid "
                 << standing.uid << ", ";
    if (!standing.time) {
      llvm::errs() << "infeasible";
    } else {
      llvm::errs() << "time " << llvm::format("%g", *standing.time) << " ns";
      if (accountsMemory)
        llvm::errs() << ", overflow " << standing.overflow << " B";
    }
    if (change.significant)
      llvm::errs() << ", significant";
    if (change.gain)
      llvm::errs() << ", gain " << llvm::format("%g", *change.gain);
    llvm::errs() << ", after " << effort.moves << " moves, " << effort.rollouts
                 << " rollouts, " << effort.plans << " plans, "
                 << effort.restarts << " restarts\n";
  }
}

// log-progress's early stop line under early-stop=on or check: which rule
// held first and where, the best then and, under check, what the rest of the
// budget found after (lns::foundAfterStop). Like the trace lines, it holds
// only what a seed fixes.
static void logEarlyStop(const lns::ConvergenceTrace &trace,
                         lns::EarlyStopMode mode) {
  if (mode == lns::EarlyStopMode::Off)
    return;
  llvm::errs() << "distributed-search-strategies: lns early stop: "
               << lns::describeEarlyStopMode(mode) << ", ";
  if (!trace.stop) {
    llvm::errs() << "not reached\n";
    return;
  }
  const lns::ConvergenceTrace::Effort &effort = trace.stop->effort;
  llvm::errs() << (mode == lns::EarlyStopMode::On ? "stopped" : "would stop")
               << " by " << lns::describeEarlyStopRule(trace.stop->rule)
               << " after " << effort.moves << " moves, " << effort.rollouts
               << " rollouts, " << effort.restarts << " restarts, best uid "
               << trace.bests[trace.stop->bests - 1].standing.uid;
  if (mode == lns::EarlyStopMode::Check) {
    lns::FoundAfterStop after = lns::foundAfterStop(trace);
    llvm::errs() << "; then " << after.bests << " bests";
    if (after.gain)
      llvm::errs() << ", gain " << llvm::format("%g", *after.gain);
  }
  llvm::errs() << "\n";
}

// log-progress's floor line under early-stop=on or check: the floor and where
// it was released. Under a floor in seconds the release depends on the
// machine; the rollouts it gives, as early-stop-min-rollouts, replay the run.
static void logStopFloor(const lns::ConvergenceTrace &trace,
                         const lns::EarlyStop &rule) {
  if (rule.mode == lns::EarlyStopMode::Off)
    return;
  llvm::errs() << "distributed-search-strategies: lns floor: ";
  if (rule.minRollouts)
    llvm::errs() << *rule.minRollouts << " rollouts, ";
  else
    llvm::errs() << llvm::format("%g", rule.minSeconds) << " s, ";
  if (!trace.floorRelease) {
    llvm::errs() << "not released\n";
    return;
  }
  llvm::errs() << "released after " << trace.floorRelease->moves << " moves, "
               << trace.floorRelease->rollouts << " rollouts\n";
}

// log-progress's end line: what ended the search's moves, and the moves,
// rollouts and CPU seconds then.
static void logSearchEnd(const lns::ConvergenceTrace &trace) {
  const lns::ConvergenceTrace::End &end = *trace.end;
  llvm::errs() << "distributed-search-strategies: lns end: "
               << lns::describeSearchEnd(end.reason) << " after "
               << end.effort.moves << " moves, " << end.effort.rollouts
               << " rollouts, " << llvm::format("%.1f", end.effort.cpuSeconds)
               << " s CPU\n";
}

// Writes <loggingRoot>/Main/logical_axes.json: every logical/device-local
// axis in the module, keyed by a distributed.logging_id that this walk mints
// and stamps on each axis op.
//
// Axis ops are created by several passes that do not know whether logging is
// active, so ids are minted here, gated like every other logging output.
// logging_id therefore exists on a module only when logging is on.
// resolvePartitioningAxesToLoggingIds relies on this having already stamped
// every axis op.
//
// Broader than findAllLogicalAxes, which collects only LogicalMeshAxesOps with
// live users (the axes the search decides over). A DeviceLocalAxisOp is never
// searched over but still occupies a slot in a tensor's sharding index space,
// so it is listed here too.
static LogicalResult writeLogicalAxesJson(ModuleOp moduleOp,
                                          llvm::StringRef loggingRoot) {
  llvm::json::Array axesJson;
  int64_t nextLoggingId = 1;
  Builder builder(moduleOp.getContext());
  moduleOp.walk([&](Operation *op) {
    llvm::StringRef kind;
    uint64_t extent;
    if (auto axesOp = dyn_cast<LogicalMeshAxesOp>(op)) {
      kind = "logical_mesh";
      extent = axesOp.getExtent();
    } else if (auto localOp = dyn_cast<DeviceLocalAxisOp>(op)) {
      kind = "device_local";
      extent = localOp.getExtent();
    } else {
      return;
    }
    int64_t loggingId = nextLoggingId++;
    op->setAttr("distributed.logging_id", builder.getI64IntegerAttr(loggingId));
    llvm::json::Object entry;
    entry["logging_id"] = loggingId;
    entry["extent"] = static_cast<int64_t>(extent);
    entry["kind"] = kind;
    axesJson.push_back(std::move(entry));
  });

  llvm::json::Object root;
  root["axes"] = std::move(axesJson);
  llvm::SmallString<128> path(loggingRoot);
  llvm::sys::path::append(path, "Main", "logical_axes.json");
  return writeJsonAtomically(moduleOp, path,
                             llvm::json::Value(std::move(root)));
}

// Logging id of a partitioning axis that has no logical axis behind it.
static constexpr int64_t kNoLoggingId = -1;

// Resolves each of `kernelOp`'s partitioning_axes operands (its ordered
// logical-axis index space, see DistributedKernelOp's description) to the SSA
// value of the LogicalMeshAxesOp/DeviceLocalAxisOp behind it, or a null Value
// when the operand has no logical axis (an empty product: an extent-1 axis).
//
// Otherwise assumes the def-chain ClusterDistributedKernels.cpp builds for
// every operand (kernelPartitioningAxes there): an axis.product
// wrapping exactly one axis.factor whose axis operand is the axis op itself.
// That is the only site that builds partitioning_axes at the point this pass
// walks the module (MergeAdjacentTrivialKernels, the other creator of
// DistributedKernelOp, runs later in the per-candidate lowering pipeline), so
// a product that is neither empty nor exactly one logical
// factor is a genuine invariant violation, not a case to log around.
static llvm::SmallVector<Value>
resolvePartitioningAxesToAxisValues(DistributedKernelOp kernelOp) {
  llvm::SmallVector<Value> axisValues;
  axisValues.reserve(kernelOp.getPartitioningAxes().size());
  for (Value axisOperand : kernelOp.getPartitioningAxes()) {
    auto factorGroup = cast<TypedValue<FactorGroupType>>(axisOperand);
    auto factors = getProductProvenanceFactors(factorGroup);
    assert(succeeded(factors) &&
           "a DistributedKernelOp's partitioning_axes operand is always "
           "built via axis.product (viewFactorsAsProduct)");
    if (factors->empty()) {
      axisValues.push_back(nullptr);
      continue;
    }
    assert(factors->size() == 1 &&
           "a kernel's partitioning_axes group wraps at most one logical "
           "factor (ClusterDistributedKernels.cpp's kernelPartitioningAxes)");
    auto axisValue = getFactorProvenanceAxis((*factors)[0]);
    assert(succeeded(axisValue) &&
           "a partitioning-axis factor is always built via axis.factor "
           "(viewAxisAsFactor)");
    axisValues.push_back(*axisValue);
  }
  return axisValues;
}

// Resolves each of `kernelOp`'s partitioning_axes operands to the
// distributed.logging_id of the axis resolvePartitioningAxesToAxisValues
// finds behind it (kNoLoggingId when there is none). Requires
// writeLogicalAxesJson to have already stamped logging_id on every
// LogicalMeshAxesOp/DeviceLocalAxisOp in the module.
static llvm::SmallVector<int64_t>
resolvePartitioningAxesToLoggingIds(DistributedKernelOp kernelOp) {
  llvm::SmallVector<int64_t> loggingIds;
  for (Value axisValue : resolvePartitioningAxesToAxisValues(kernelOp)) {
    if (!axisValue) {
      loggingIds.push_back(kNoLoggingId);
      continue;
    }
    auto loggingId = axisValue.getDefiningOp()->getAttrOfType<IntegerAttr>(
        "distributed.logging_id");
    assert(loggingId && "writeLogicalAxesJson stamps every LogicalMeshAxesOp/"
                        "DeviceLocalAxisOp in the module before this walk "
                        "runs, and the two are only ever called together, "
                        "in that order, from runOnOperation");
    loggingIds.push_back(loggingId.getInt());
  }
  return loggingIds;
}

// Resolves one IndexedTensorShardingAttr's index-space fields
// (dim_partitioning_axes and unreduced_axes, both indices into the owning
// DistributedKernelOp's partitioning_axes list) to logging ids.
static llvm::json::Object
shardingToJson(IndexedTensorShardingAttr sharding,
               llvm::ArrayRef<int64_t> axisIndexToLoggingId) {
  llvm::json::Array dims;
  for (DenseI64ArrayAttr dimAxes : sharding.getDimPartitioningAxes()) {
    llvm::json::Array dimIds;
    for (int64_t idx : dimAxes.asArrayRef())
      if (axisIndexToLoggingId[idx] != kNoLoggingId)
        dimIds.push_back(axisIndexToLoggingId[idx]);
    dims.push_back(std::move(dimIds));
  }
  llvm::json::Array unreducedIds;
  for (int64_t idx : sharding.getUnreducedAxes().asArrayRef())
    if (axisIndexToLoggingId[idx] != kNoLoggingId)
      unreducedIds.push_back(axisIndexToLoggingId[idx]);
  llvm::json::Object obj;
  obj["dims"] = std::move(dims);
  obj["unreduced_axes"] = std::move(unreducedIds);
  return obj;
}

static llvm::json::Array
shardingsToJson(IndexedTensorShardingPerValueAttr perValue,
                llvm::ArrayRef<int64_t> axisIndexToLoggingId) {
  llvm::json::Array result;
  for (IndexedTensorShardingAttr sharding : perValue.getShardings())
    result.push_back(shardingToJson(sharding, axisIndexToLoggingId));
  return result;
}

// Writes <loggingRoot>/Main/op_axis_tags.json: the op-to-logical-axis
// correspondence that ClusterDistributedKernels fixes before search starts. A
// candidate only decides which physical factor binds to a logical axis, so one
// walk over the original module covers every candidate.
static LogicalResult writeOpAxisTagsJson(ModuleOp moduleOp,
                                         llvm::StringRef loggingRoot) {
  llvm::json::Array opsJson;
  llvm::DenseMap<Operation *, llvm::SmallVector<int64_t>> kernelAxisCache;
  moduleOp.walk([&](Operation *op) {
    auto argShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.argument_shardings");
    auto outShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.output_shardings");
    if (!argShardings && !outShardings)
      return;

    // ClusterDistributedKernels.cpp is the only site that sets these
    // attributes, and only on ops inside a DistributedKernelOp body.
    auto kernelOp = op->getParentOfType<DistributedKernelOp>();
    assert(kernelOp && "distributed.argument_shardings/output_shardings only "
                       "ever appears on a DistributedKernelOp body member");
    Operation *kernelOpPtr = kernelOp.getOperation();

    auto cacheIt = kernelAxisCache.find(kernelOpPtr);
    if (cacheIt == kernelAxisCache.end())
      cacheIt = kernelAxisCache
                    .try_emplace(kernelOpPtr,
                                 resolvePartitioningAxesToLoggingIds(kernelOp))
                    .first;
    llvm::ArrayRef<int64_t> axisIndexToLoggingId = cacheIt->second;

    llvm::json::Object entry;
    entry["location"] = mlir::debugString(op->getLoc());
    if (argShardings)
      entry["argument_shardings"] =
          shardingsToJson(argShardings, axisIndexToLoggingId);
    if (outShardings)
      entry["output_shardings"] =
          shardingsToJson(outShardings, axisIndexToLoggingId);
    opsJson.push_back(std::move(entry));
  });

  llvm::json::Object root;
  root["ops"] = std::move(opsJson);
  llvm::SmallString<128> path(loggingRoot);
  llvm::sys::path::append(path, "Main", "op_axis_tags.json");
  return writeJsonAtomically(moduleOp, path,
                             llvm::json::Value(std::move(root)));
}

struct DistributedSearchStrategiesPass
    : public impl::DistributedSearchStrategiesPassBase<
          DistributedSearchStrategiesPass> {
  using DistributedSearchStrategiesPassBase::
      DistributedSearchStrategiesPassBase;

  // Checks the search's options, and warns about options given explicitly
  // that the chosen unit plans ignore. Runs before anything is built from the
  // module.
  LogicalResult checkStrategyOptions() {
    ModuleOp moduleOp = getOperation();
    auto general = [](double value) {
      std::string text;
      llvm::raw_string_ostream(text) << llvm::format("%g", value);
      return text;
    };
    std::optional<size_t> partsToCheck = parsePartsToCheck(checkParts);
    if (!partsToCheck)
      return moduleOp.emitError()
             << "distributed-search-strategies: check-parts must be empty, "
                "'all' or a count, got '"
             << checkParts << "'";
    std::optional<UnitPlans> unitPlansSource = parseUnitPlans(unitPlans);
    if (!unitPlansSource)
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown unit-plans '"
             << unitPlans << "' (known: fixed, sparse)";
    if (*unitPlansSource == UnitPlans::Sparse)
      if (std::optional<std::string> error =
              sparseUnitOptionsError(SparseUnitOptions{unitBudgetDoublings}))
        return moduleOp.emitError()
               << "distributed-search-strategies: " << *error;
    if (!lns::parseKeyReduction(atomKey))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown atom-key '" << atomKey
             << "' (known: on, off, check)";
    if (!lns::parsePartCacheMode(partCache))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown part-cache '"
             << partCache << "' (known: on, positional, off, check)";
    if (!lns::parsePartKeyFault(forcePartKeyFault))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown force-part-key-fault '"
             << forcePartKeyFault << "' (known: kernel, edge, carries)";
    // A key fault shows only where a hit is compared with a fresh read: on
    // every hit in check mode, and in on and positional mode at each record
    // binding detail() reads for the candidate log, memory-check or
    // check-parts. Without those, only the answer's binding is compared, and
    // off mode keeps no keys, so the fault would mostly give stale prices.
    // detail() compares a kernel's canonical slots, not its price, so there it
    // catches a stale derivation unit or term kernel only where the dropped
    // axis changes the canonical slots.
    // A carries fault shows only where chunk carries are cached and every hit
    // is compared: chunks=search under part-cache=check. An unknown chunks
    // mode is reported below.
    std::optional<lns::ChunkMode> chunkMode = lns::parseChunkMode(chunks);
    if (*lns::parsePartKeyFault(forcePartKeyFault) ==
            lns::PartKeyFault::Carries &&
        chunkMode &&
        (*lns::parsePartCacheMode(partCache) != lns::PartCacheMode::Check ||
         *chunkMode != lns::ChunkMode::Search))
      return moduleOp.emitError()
             << "distributed-search-strategies: force-part-key-fault=carries "
                "is unchecked: it needs part-cache=check and chunks=search";
    if (*lns::parsePartKeyFault(forcePartKeyFault) != lns::PartKeyFault::None) {
      lns::PartCacheMode mode = *lns::parsePartCacheMode(partCache);
      bool readsDetail =
          moduleOp->getAttrOfType<StringAttr>("distributed.logging_root") ||
          memoryCheck || *partsToCheck > 0;
      if (mode != lns::PartCacheMode::Check &&
          (mode == lns::PartCacheMode::Off || !readsDetail))
        return moduleOp.emitError()
               << "distributed-search-strategies: force-part-key-fault="
               << forcePartKeyFault
               << " is unchecked: it needs part-cache=check, or "
                  "part-cache=on or positional with a candidate log, "
                  "memory-check or check-parts";
    }
    if (!lns::parseStartBinding(bindingStart))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown binding-start '"
             << bindingStart << "' (known: assignment, first-fit)";
    if (tagOrder && !scheduleWinner)
      return moduleOp.emitError()
             << "distributed-search-strategies: tag-order needs "
                "schedule-winner";
    if (!lns::parsePatienceScope(patienceScope))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown patience-scope '"
             << patienceScope << "' (known: overall, episode)";
    if (!lns::parseRolloutOrder(rolloutOrder))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown rollout-order '"
             << rolloutOrder << "' (known: list, greedy, greedy-walk)";
    if (!lns::parseGainLinks(gainLinks))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown gain-links '"
             << gainLinks << "' (known: median, hinted, optimistic, random)";
    if (!lns::parseMemoryScreen(memoryScreen))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown memory-screen '"
             << memoryScreen << "' (known: dominance, off)";
    if (!lns::parseMemoryEntry(memoryEntry))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown memory-entry '"
             << memoryEntry << "' (known: fit, off)";
    if (entryDraws == 0)
      return moduleOp.emitError()
             << "distributed-search-strategies: entry-draws must be positive";
    if (!lns::parseMemoryRepair(memoryRepair))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown memory-repair '"
             << memoryRepair << "' (known: pressure, off)";
    if (!(entryGroupShare >= 0 && entryGroupShare <= 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: entry-group-share must be in "
                "[0, 1], got "
             << general(entryGroupShare);
    if (!(pressureBandShare >= 0 && pressureBandShare <= 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: pressure-band-share must be "
                "in [0, 1], got "
             << general(pressureBandShare);
    if (!(memoryMargin >= 0 && memoryMargin < 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: memory-margin must be in "
                "[0, 1), got "
             << general(memoryMargin);
    if (!forcePricingFault.empty() && !lns::parseForcedFault(forcePricingFault))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown force-pricing-fault '"
             << forcePricingFault
             << "' (known: atom-key, sparse-reprice, each optionally "
                "followed by @start, @candidate or @estimate)";
    if (searchRollouts == 0)
      return moduleOp.emitError() << "distributed-search-strategies: "
                                     "search-rollouts must be positive";
    if (!(destroyFraction > 0 && destroyFraction <= 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: destroy-fraction must be in "
                "(0, 1], got "
             << general(destroyFraction);
    if (!lns::parseEarlyStopMode(earlyStop))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown early-stop '"
             << earlyStop << "' (known: on, off, check)";
    if (!(earlyStopEpsilon >= 0 && earlyStopEpsilon < 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-epsilon must be in "
                "[0, 1), got "
             << general(earlyStopEpsilon);
    if (!(std::isfinite(earlyStopFactor) && earlyStopFactor >= 0))
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-factor must be "
                "finite and non-negative, got "
             << general(earlyStopFactor);
    if (earlyStopMinStall > std::numeric_limits<unsigned>::max())
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-min-stall must be "
                "at most "
             << std::numeric_limits<unsigned>::max() << ", got "
             << earlyStopMinStall.getValue();
    if (earlyStopIdleMoves > std::numeric_limits<unsigned>::max())
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-idle-moves must be "
                "at most "
             << std::numeric_limits<unsigned>::max() << ", got "
             << earlyStopIdleMoves.getValue();
    if (!(std::isfinite(earlyStopMinSeconds) && earlyStopMinSeconds >= 0))
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-min-seconds must "
                "be finite and non-negative, got "
             << general(earlyStopMinSeconds);
    if (earlyStopMinRollouts > std::numeric_limits<unsigned>::max())
      return moduleOp.emitError()
             << "distributed-search-strategies: early-stop-min-rollouts must "
                "be at most "
             << std::numeric_limits<unsigned>::max() << ", got "
             << earlyStopMinRollouts.getValue();
    if (!lns::parseChunkMode(chunks))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown chunks '" << chunks
             << "' (known: off, winner, search)";
    if (!lns::parseChunkEstimate(chunkEstimate))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown chunk-estimate '"
             << chunkEstimate << "' (known: model, check)";
    if (!lns::parseSplitJoinCharge(chunkSplitJoin))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown chunk-split-join '"
             << chunkSplitJoin << "' (known: free, pass)";
    std::optional<lns::ChunkRefine> refine = lns::parseChunkRefine(chunkRefine);
    if (!refine)
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown chunk-refine '"
             << chunkRefine << "' (known: always, credited, check)";
    if (*refine != lns::ChunkRefine::Always &&
        *chunkMode != lns::ChunkMode::Search)
      return moduleOp.emitError()
             << "distributed-search-strategies: chunk-refine=" << chunkRefine
             << " needs chunks=search";
    // Under a scheduled rollout order, chunk runs are planned on the
    // schedule's events and target its stalls, so writing them onto IR left in
    // list order would place them on an order they were not planned on.
    if (*chunkMode != lns::ChunkMode::Off &&
        *lns::parseRolloutOrder(rolloutOrder) != lns::RolloutOrder::List &&
        !scheduleWinner)
      return moduleOp.emitError()
             << "distributed-search-strategies: chunks=" << chunks
             << " under rollout-order=" << rolloutOrder
             << " needs schedule-winner (or chunks=off, or rollout-order=list "
                "for list-ordered IR with chunk runs)";
    if (chunkFinalists == 0)
      return moduleOp.emitError() << "distributed-search-strategies: "
                                     "chunk-finalists must be positive";
    if (runReach == 0)
      return moduleOp.emitError()
             << "distributed-search-strategies: run-reach must be positive";
    if (memoryPasses == 0)
      return moduleOp.emitError()
             << "distributed-search-strategies: memory-passes must be positive";
    if (!(std::isfinite(memoryRho) && memoryRho >= 0))
      return moduleOp.emitError()
             << "distributed-search-strategies: memory-rho must be finite and "
                "non-negative, got "
             << general(memoryRho);
    if (!(memoryDamping > 0 && memoryDamping <= 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: memory-damping must be in "
                "(0, 1], got "
             << general(memoryDamping);
    if (!(stallCoverage >= 0 && stallCoverage < 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: stall-coverage must be in "
                "[0, 1), got "
             << general(stallCoverage);
    std::string error;
    if (!lns::parseDestroyKinds(lnsDestroys, error))
      return moduleOp.emitError()
             << "distributed-search-strategies: lns-destroys '" << lnsDestroys
             << "': " << error;
    if (!lns::parseRepairKinds(lnsRepairs, error))
      return moduleOp.emitError()
             << "distributed-search-strategies: lns-repairs '" << lnsRepairs
             << "': " << error;
    if (std::optional<lns::ForcedFault> fault =
            lns::parseForcedFault(forcePricingFault);
        fault && *unitPlansSource == UnitPlans::Sparse) {
      lns::UnitPricing units;
      units.plans = *unitPlansSource;
      lns::KeyReduction keyReduction = *lns::parseKeyReduction(atomKey);
      units.atomKeys = {keyReduction, keyReduction, keyReduction, keyReduction};
      llvm::SmallVector<lns::DestroyKind> destroys =
          *lns::parseDestroyKinds(lnsDestroys, error);
      llvm::SmallVector<lns::RepairKind> repairs =
          *lns::parseRepairKinds(lnsRepairs, error);
      bool movesEstimate =
          llvm::is_contained(destroys, lns::DestroyKind::Opportunity) ||
          llvm::is_contained(repairs, lns::RepairKind::Greedy) ||
          llvm::is_contained(repairs, lns::RepairKind::Regret);
      if (std::optional<std::string> faultError = lns::forcedFaultError(
              *fault, units, *lns::parseStartBinding(bindingStart),
              movesEstimate))
        return moduleOp.emitError()
               << "distributed-search-strategies: force-pricing-fault="
               << forcePricingFault << " can never fire: the check "
               << *faultError;
    }

    llvm::SmallVector<llvm::StringRef> ignored;
    auto noteIgnored = [&](const auto &option) {
      if (option.hasValue())
        ignored.push_back(option.ArgStr);
    };
    if (unitPlansSource != UnitPlans::Sparse) {
      noteIgnored(checkUnitPrices);
      noteIgnored(atomKey);
      noteIgnored(unitBudgetDoublings);
      noteIgnored(forcePricingFault);
    }
    if (!ignored.empty())
      moduleOp.emitWarning()
          << "distributed-search-strategies: unit-plans=" << unitPlans
          << " ignores " << llvm::join(ignored, ", ");
    return success();
  }

  // Searches by large neighbourhood search and applies the winner in place.
  void runLnsSearch() {
    ModuleOp moduleOp = getOperation();
    lns::LnsOptions options;
    options.settings.rollouts = searchRollouts;
    options.settings.moves = searchMoves;
    options.settings.seed = searchSeed;
    options.settings.destroyFraction = destroyFraction;
    options.settings.patience = patience;
    options.settings.patienceOnOverflow = patienceOnOverflow;
    options.settings.walk = bindingWalk;
    options.settings.walkMoves = bindingWalkMoves;
    options.settings.earlyStop.mode = *lns::parseEarlyStopMode(earlyStop);
    options.settings.earlyStop.epsilon = earlyStopEpsilon;
    options.settings.earlyStop.restarts = earlyStopRestarts;
    // Below 0 the min stall follows the patience.
    options.settings.earlyStop.minStall =
        earlyStopMinStall >= 0
            ? std::optional<unsigned>(static_cast<unsigned>(earlyStopMinStall))
            : std::nullopt;
    options.settings.earlyStop.factor = earlyStopFactor;
    if (earlyStopIdleMoves >= 0)
      options.settings.earlyStop.idleMoves =
          static_cast<unsigned>(earlyStopIdleMoves);
    options.settings.earlyStop.overflowHold = earlyStopOverflowHold;
    options.settings.earlyStop.minSeconds = earlyStopMinSeconds;
    if (earlyStopMinRollouts >= 0)
      options.settings.earlyStop.minRollouts =
          static_cast<unsigned>(earlyStopMinRollouts);
    options.dumpKernelModulesTo = dumpKernelModulesTo;
    // checkStrategyOptions has parsed these.
    options.partCache = *lns::parsePartCacheMode(partCache);
    options.partKeyFault = *lns::parsePartKeyFault(forcePartKeyFault);
    options.settings.start = *lns::parseStartBinding(bindingStart);
    options.settings.patienceScope = *lns::parsePatienceScope(patienceScope);
    std::string error;
    options.settings.destroys = *lns::parseDestroyKinds(lnsDestroys, error);
    options.settings.repairs = *lns::parseRepairKinds(lnsRepairs, error);
    options.units.plans = *parseUnitPlans(unitPlans);
    options.units.budgetDoublings = unitBudgetDoublings;
    options.units.checkUnitPrices = checkUnitPrices;
    lns::KeyReduction keyReduction = *lns::parseKeyReduction(atomKey);
    options.units.atomKeys = {keyReduction, keyReduction, keyReduction,
                              keyReduction};
    options.partsCheck.plans = *parsePartsToCheck(checkParts);
    if (memoryCapacity > 0)
      options.memory.capacity = memoryCapacity;
    options.memory.check = memoryCheck;
    options.settings.memoryScreen = *lns::parseMemoryScreen(memoryScreen);
    options.settings.gainLinks = *lns::parseGainLinks(gainLinks);
    options.rolloutOrder = *lns::parseRolloutOrder(rolloutOrder);
    options.scheduleWinner = scheduleWinner;
    options.settings.memoryEntry = *lns::parseMemoryEntry(memoryEntry);
    options.settings.entryDraws = entryDraws;
    options.settings.entryKicks = entryKicks;
    options.settings.entryGroupShare = entryGroupShare;
    options.settings.pressureWalkDestroys = pressureWalkDestroys;
    options.settings.memoryMargin = memoryMargin;
    options.settings.memoryRepair = *lns::parseMemoryRepair(memoryRepair);
    options.settings.pressureBandShare = pressureBandShare;
    options.chunks.mode = *lns::parseChunkMode(chunks);
    options.chunks.finalists = chunkFinalists;
    options.chunks.estimate = *lns::parseChunkEstimate(chunkEstimate);
    options.chunks.refine = *lns::parseChunkRefine(chunkRefine);
    options.chunks.runs.runReach = runReach;
    options.chunks.runs.splitJoin = *lns::parseSplitJoinCharge(chunkSplitJoin);
    options.chunks.model.memoryPasses = memoryPasses;
    options.chunks.model.memoryRho = memoryRho;
    options.chunks.model.memoryDamping = memoryDamping;
    options.chunks.stallCoverage = stallCoverage;
    // The clones' units are manifested as the winner's lowering manifests
    // them.
    options.partsCheck.options = PartsCheckOptions{
        disableVerifier, UnitLoweringOptions{unitPlans, unitBudgetDoublings}};
    // checkStrategyOptions warns that it is ignored under the fixed plans.
    if (!forcePricingFault.empty() && options.units.plans == UnitPlans::Sparse)
      options.units.forcedFault = lns::parseForcedFault(forcePricingFault);

    // The search-wide logs, before the search: the candidate logs read the
    // logging ids the logical-axes log stamps.
    auto loggingRoot =
        moduleOp->getAttrOfType<StringAttr>("distributed.logging_root");
    if (loggingRoot) {
      if (failed(writeLogicalAxesJson(moduleOp, loggingRoot.getValue())))
        return signalPassFailure();
      if (failed(writeOpAxisTagsJson(moduleOp, loggingRoot.getValue())))
        return signalPassFailure();
    }

    FailureOr<lns::LnsWinner> winner = lns::runLnsStrategy(moduleOp, options);
    if (failed(winner))
      return signalPassFailure();
    const lns::Scored &scored = winner->scored;

    if (dumpBest) {
      // Under unit-plans=sparse, the lowering reads the plans the search kept
      // for its answer. The clone takes only the decisions: the
      // answer's chunk run items name the original module's ops.
      UnitLoweringOptions units{unitPlans, unitBudgetDoublings};
      bool pipelineOk;
      OwningOpRef<ModuleOp> clonedModule =
          cloneAndApplyDecisions(moduleOp, winner->decisions, winner->keepAlive,
                                 disableVerifier, units, pipelineOk);
      std::string note;
      llvm::raw_string_ostream(note)
          << "rollout " << scored.record.time << " ns, sum of parts "
          << scored.sumOfParts.total() << " ns";
      if (winner->capacity)
        llvm::raw_string_ostream(note)
            << ", overflow " << scored.record.overflow << " B";
      std::optional<uint64_t> parentUid;
      if (scored.parentUid)
        parentUid = *scored.parentUid;
      dumpSearchModule("Best search candidate", *clonedModule, pipelineOk,
                       scored.uid, parentUid, note);
    }

    OpPassManager applyPm(ModuleOp::getOperationName());
    applyPm.addPass(createApplyDecisionsInPlacePass(
        std::move(winner->decisions), std::move(winner->keepAlive),
        std::move(winner->chunkWrites), winner->maxChunks));
    if (failed(runPipeline(applyPm, moduleOp)))
      return signalPassFailure();
    // Applying decisions leaves the kernels and collectives in place, so the
    // order's ops are still the module's.
    for (const BodyOrder &order : winner->order)
      if (failed(applyBodyOrder(order, tagOrder)))
        return signalPassFailure();
    // The winner's own lowering writes its IR checkpoints under its uid.
    if (loggingRoot)
      moduleOp->setAttr(
          "distributed.logging_candidate_uid",
          Builder(moduleOp.getContext()).getI64IntegerAttr(scored.uid));

    if (logProgress) {
      const lns::Counters &counters = winner->counters;
      llvm::errs() << "distributed-search-strategies: lns: "
                   << counters.rollouts << " rollouts, " << counters.moves
                   << " moves, " << counters.metPlanHits << " met-plan hits, "
                   << counters.restarts << " restarts, " << counters.newBests
                   << " new bests, " << counters.accepted << " accepted, "
                   << counters.infeasible << " infeasible, " << counters.plans
                   << " plans, " << counters.walkKept << " walk trials kept\n";
      if (winner->capacity || memoryCheck)
        llvm::errs()
            << "distributed-search-strategies: lns memory: capacity "
            << (winner->capacity ? std::to_string(*winner->capacity)
                                 : std::string("none"))
            << ", answer overflow " << scored.record.overflow << " B, "
            << counters.memory.overflowingRollouts << " overflowing rollouts, "
            << counters.memory.checks << " checks, screened "
            << counters.memory.screened << ", screened again "
            << counters.memory.screenedAgain << ", rolled out after screening "
            << counters.memory.rolledOutAfterScreening << ", entry plans "
            << counters.memory.entryPlans << ", entry unfit "
            << counters.memory.entryUnfit << ", entry draws "
            << counters.memory.entryDraws << ", entry kicks "
            << counters.memory.entryKicks << ", entry walked fit "
            << counters.memory.entryWalkedFit << ", entry relief steps "
            << counters.memory.entryRelief.steps << ", entry evictions "
            << counters.memory.entryRelief.evictions << ", pressure repairs "
            << counters.memory.pressureRepairs << ", pressure relief steps "
            << counters.memory.pressureRelief.steps << ", pressure evictions "
            << counters.memory.pressureRelief.evictions << ", pressure fit "
            << counters.memory.pressureFit << ", pressure improved "
            << counters.memory.pressureImproved << ", pressure parent again "
            << counters.memory.pressureParentAgain << ", moves over "
            << counters.memory.movesOver << ", moves in band "
            << counters.memory.movesInBand << ", overflow falls "
            << counters.memory.overflowFalls << ", early stop held "
            << counters.memory.earlyStopHeld << "\n";
      if (winner->capacity || memoryCheck) {
        llvm::errs() << "distributed-search-strategies: lns start: ";
        if (counters.memory.startDraws == 0)
          llvm::errs() << "nothing sharded";
        else
          llvm::errs() << "entry plan, draws " << counters.memory.startDraws;
        if (std::optional<uint64_t> violation = counters.memory.startViolation)
          llvm::errs() << ", " << (*violation == 0 ? "fits" : "unfit")
                       << ", violation " << *violation;
        llvm::errs() << "\n";
      }
      logConvergenceTrace(winner->trace, winner->capacity || memoryCheck);
      logEarlyStop(winner->trace, options.settings.earlyStop.mode);
      logStopFloor(winner->trace, options.settings.earlyStop);
      logSearchEnd(winner->trace);
    }
  }

  void runOnOperation() override {
    if (failed(checkStrategyOptions()))
      return signalPassFailure();
    runLnsSearch();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
