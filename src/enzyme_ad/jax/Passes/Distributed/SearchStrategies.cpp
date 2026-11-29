#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CheckParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SearchLogging.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SharedOpRef.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace mlir::enzyme::distributed {
using namespace mlir::enzyme::axis;

#define GEN_PASS_DEF_DISTRIBUTEDSEARCHSTRATEGIESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

/**
 * Plan for this pass:
 * To discover efficient distribution plans, search over mappings from logical
 * axes to either physical device axes, temporal pipelines (TODO), or
 * within-device axes (i.e. serialization, though we don't care if the device
 * chooses to internally parallelize.) The search is Monte Carlo tree search
 * over a decision tree:
 *  - Ahead of search, freeze an order of axes to decide. This deduplicates
 *    search effort, since different decision orders lead to the same result.
 *    This should attempt to place "expensive" / impactful axes earlier in the
 *    order heuristically.
 *  - For an axis being decided, make decisions for subfactors at a time rather
 *    than the whole axis at once, allowing hybrid strategies. Exception:
 *    serialization decisions should take the entire remaining axis at once.
 *  - Decide factors from outermost / least contiguous to innermost. This means
 *    that we serialize local chunks of tensors. (Not a hard invariant: reshapes
 *    can introduce strides)
 *  - TODO: figure out how we can avoid invoking the device cost model for
 *    identical / unchanged kernels. Should only need to recalculate kernels
 *    and collectives affected by the latest decision.
 *  - To avoid needing to mantain multiple modules (including IR mapping
 *    bookeeping) we maintain a single module and replay decisions onto it.
 *    during each lowering pass.
 */
namespace {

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
    if (strategy != "lns")
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown strategy '" << strategy
             << "' (known: lns)";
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
    // parseUnitPlans also knows explored, which only the print passes and
    // distributed-manifest-units read.
    if (!unitPlansSource || *unitPlansSource == UnitPlans::Explored)
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown unit-plans '"
             << unitPlans << "' (known: fixed, guide, sparse)";
    if (*unitPlansSource == UnitPlans::Guide && *partsToCheck > 0)
      return moduleOp.emitError()
             << "distributed-search-strategies: check-parts can't check "
                "unit-plans=guide: its candidates price units from their "
                "mask frontiers, while the lowering manifests the plans the "
                "finishing phase solves";
    // describePartsMismatch compares a unit term by term with its plan's
    // parts only for a fixed plan: a sparse plan's relayouts carry no
    // assignment and its end relayouts no term.
    if (*unitPlansSource == UnitPlans::Sparse && *partsToCheck > 0)
      return moduleOp.emitError()
             << "distributed-search-strategies: not yet implemented: "
                "check-parts under unit-plans=sparse (a sparse unit isn't "
                "compared term by term with its manifested plan)";
    if (*unitPlansSource == UnitPlans::Guide)
      if (std::optional<std::string> error = guideUnitOptionsError(
              GuideUnitOptions{unitBudgetDoublings, finishLevel}))
        return moduleOp.emitError()
               << "distributed-search-strategies: " << *error;
    if (*unitPlansSource == UnitPlans::Sparse)
      if (std::optional<std::string> error =
              sparseUnitOptionsError(SparseUnitOptions{unitBudgetDoublings}))
        return moduleOp.emitError()
               << "distributed-search-strategies: " << *error;
    if (!lns::parseKeyReduction(atomKey))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown atom-key '" << atomKey
             << "' (known: on, off, check)";
    if (!parsePathPrune(pathPrune))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown path-prune '"
             << pathPrune << "' (known: on, off, check)";
    if (!parseRelayoutKey(pathRelayoutKey))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown path-relayout-key '"
             << pathRelayoutKey << "' (known: on, off, check)";
    if (!parseTableReuse(pathTables))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown path-tables '"
             << pathTables << "' (known: on, off, check)";
    if (!parseTermKey(pathTermKey))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown path-term-key '"
             << pathTermKey << "' (known: on, off, check)";
    if (!lns::parseUnitEstimates(unitEstimates))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown unit-estimates '"
             << unitEstimates << "' (known: charges, none)";
    if (!lns::parsePartCacheMode(partCache))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown part-cache '"
             << partCache << "' (known: on, off, check)";
    if (!lns::parseStartBinding(bindingStart))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown binding-start '"
             << bindingStart << "' (known: assignment, first-fit)";
    if (!forcePricingFault.empty() && !lns::parseForcedFault(forcePricingFault))
      return moduleOp.emitError()
             << "distributed-search-strategies: unknown force-pricing-fault '"
             << forcePricingFault
             << "' (known: term-key, relayout-key, tables, atom-key, "
                "solve-summary, frontier-summary, sparse-reprice, each "
                "optionally followed by @start, @candidate, @estimate or "
                "@finish)";
    if (searchRollouts == 0)
      return moduleOp.emitError() << "distributed-search-strategies: "
                                     "search-rollouts must be positive";
    if (!(destroyFraction > 0 && destroyFraction <= 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: destroy-fraction must be in "
                "(0, 1], got "
             << general(destroyFraction);
    if (!(finishFraction >= 0 && finishFraction < 1))
      return moduleOp.emitError()
             << "distributed-search-strategies: finish-fraction must be in "
                "[0, 1), got "
             << general(finishFraction);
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
        fault && (*unitPlansSource == UnitPlans::Guide ||
                  *unitPlansSource == UnitPlans::Sparse)) {
      lns::UnitPricing units;
      units.plans = *unitPlansSource;
      units.relayoutKey = *parseRelayoutKey(pathRelayoutKey);
      units.tables = *parseTableReuse(pathTables);
      units.termKey = *parseTermKey(pathTermKey);
      units.estimates = *lns::parseUnitEstimates(unitEstimates);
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
    }
    if (unitPlansSource != UnitPlans::Guide &&
        unitPlansSource != UnitPlans::Sparse)
      noteIgnored(unitBudgetDoublings);
    if (unitPlansSource != UnitPlans::Guide) {
      noteIgnored(finishLevel);
      noteIgnored(frontierSamples);
      noteIgnored(frontierCheck);
      noteIgnored(keyCounters);
      noteIgnored(pathPrune);
      noteIgnored(pathRelayoutKey);
      noteIgnored(pathTables);
      noteIgnored(pathTermKey);
      noteIgnored(unitEstimates);
    }
    if (unitPlansSource != UnitPlans::Guide &&
        unitPlansSource != UnitPlans::Sparse)
      noteIgnored(forcePricingFault);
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
    options.settings.finishFraction = finishFraction;
    options.settings.walk = bindingWalk;
    options.dumpKernelModulesTo = dumpKernelModulesTo;
    options.failOnBadCandidate = failOnBadCandidate;
    // checkStrategyOptions has parsed these.
    options.partCache = *lns::parsePartCacheMode(partCache);
    options.settings.start = *lns::parseStartBinding(bindingStart);
    std::string error;
    options.settings.destroys = *lns::parseDestroyKinds(lnsDestroys, error);
    options.settings.repairs = *lns::parseRepairKinds(lnsRepairs, error);
    options.units.plans = *parseUnitPlans(unitPlans);
    options.units.budgetDoublings = unitBudgetDoublings;
    options.units.finishLevel = finishLevel;
    options.units.frontier.samples = frontierSamples;
    options.units.frontier.check = frontierCheck;
    options.units.frontier.keyCounters = keyCounters || frontierCheck;
    options.units.prune = *parsePathPrune(pathPrune);
    options.units.relayoutKey = *parseRelayoutKey(pathRelayoutKey);
    options.units.tables = *parseTableReuse(pathTables);
    options.units.termKey = *parseTermKey(pathTermKey);
    options.units.estimates = *lns::parseUnitEstimates(unitEstimates);
    options.units.checkUnitPrices = checkUnitPrices;
    lns::KeyReduction keyReduction = *lns::parseKeyReduction(atomKey);
    options.units.atomKeys = {keyReduction, keyReduction, keyReduction,
                              keyReduction};
    options.partsCheck.plans = *parsePartsToCheck(checkParts);
    options.partsCheck.options =
        PartsCheckOptions{disableVerifier, UnitLoweringOptions{unitPlans}};
    // checkStrategyOptions warns that it is ignored under the fixed plans.
    if (!forcePricingFault.empty() &&
        (options.units.plans == UnitPlans::Guide ||
         options.units.plans == UnitPlans::Sparse))
      options.units.forcedFault = lns::parseForcedFault(forcePricingFault);

    // The same search-wide logs as MCTS writes, before the search: the
    // candidate logs read the logging ids the logical-axes log stamps.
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
      // Under unit-plans=guide, the search's solve options let the lowering
      // read the plans the finishing phase solved; under sparse, the plans
      // the search kept for its answer.
      UnitLoweringOptions units{unitPlans, finishLevel, unitBudgetDoublings};
      bool pipelineOk;
      OwningOpRef<ModuleOp> clonedModule =
          cloneAndApplyDecisions(moduleOp, winner->decisions, winner->keepAlive,
                                 disableVerifier, units, pipelineOk);
      std::string note;
      llvm::raw_string_ostream(note)
          << "rollout " << scored.record.time << " ns, sum of parts "
          << scored.sumOfParts.total() << " ns";
      if (scored.finishRecord)
        llvm::raw_string_ostream(note)
            << ", finishing " << scored.finishRecord->time << " ns";
      std::optional<uint64_t> parentUid;
      if (scored.parentUid)
        parentUid = *scored.parentUid;
      dumpSearchModule("Best search candidate", *clonedModule, pipelineOk,
                       scored.uid, parentUid, std::nullopt, note);
    }

    OpPassManager applyPm(ModuleOp::getOperationName());
    applyPm.addPass(createApplyDecisionsInPlacePass(
        std::move(winner->decisions), std::move(winner->keepAlive)));
    if (failed(runPipeline(applyPm, moduleOp)))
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
                   << counters.infeasible << " infeasible, " << counters.failed
                   << " failed, " << counters.plans << " plans, "
                   << counters.walkKept << " walk trials kept, "
                   << counters.badTrials << " bad trials\n";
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
