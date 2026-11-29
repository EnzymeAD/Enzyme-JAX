// The pricing of derivation units: KernelCostQuery::priceUnit and the scratch
// lowering of a plan's terms, and of term kernels whose term is lowered the
// same way (KernelCostQuery::priceTermKernel).

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Lookup.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"
#include "src/enzyme_ad/jax/Passes/Distributed/UnitExplorer.h"

#include <algorithm>
#include <array>
#include <limits>

namespace mlir::enzyme::distributed {

std::string meshStridesKey(const CostSetup &setup) {
  std::string strides = "id strides ";
  for (PhysicalCommAxisType axis : getPhysicalAxes(setup.mesh))
    strides += std::to_string(axis.getIdStride()) + ",";
  return strides;
}

namespace {

// Why `doublings` is out of range for unit-budget-doublings, or none when it is
// in range. The range is tile-doublings': every shift of an int64 tile by it
// stays defined.
std::optional<std::string> budgetDoublingsError(int doublings) {
  if (doublings < -62 || doublings > 62)
    return "unit-budget-doublings " + std::to_string(doublings) +
           " is outside -62 to 62";
  return std::nullopt;
}

} // namespace

std::optional<std::string>
guideUnitOptionsError(const GuideUnitOptions &options) {
  if (std::optional<std::string> error =
          budgetDoublingsError(options.budgetDoublings))
    return error;
  if (options.level != 1 && options.level != 2)
    return "finish-level " + std::to_string(options.level) +
           " is neither 1 nor 2";
  return std::nullopt;
}

std::optional<std::string>
sparseUnitOptionsError(const SparseUnitOptions &options) {
  return budgetDoublingsError(options.budgetDoublings);
}

namespace {

// The guide store options of solve mode's path solves under `guide`.
lns::StoreOptions solveStoreOptions(const GuideUnitOptions &guide) {
  lns::StoreOptions options;
  options.prune = guide.prune;
  options.relayoutKey = guide.relayoutKey;
  options.tables = guide.tables;
  options.termKey = guide.termKey;
  return options;
}

// `unitPlans` as unitCacheKey's text names it.
std::string unitPlansKey(UnitPlans unitPlans, const GuideUnitOptions &guide,
                         const SparseUnitOptions &sparse) {
  switch (unitPlans) {
  case UnitPlans::Fixed:
    return "fixed";
  case UnitPlans::Explored:
    return "explored";
  case UnitPlans::Guide:
    return "guide level " + std::to_string(guide.level) + " budget doublings " +
           std::to_string(guide.budgetDoublings) +
           lns::checkModesKey(solveStoreOptions(guide));
  case UnitPlans::Sparse:
    return "sparse budget doublings " + std::to_string(sparse.budgetDoublings);
  }
  llvm_unreachable("unknown unit plans");
}

// `archive`'s answer for `unit` within `budget`, the byte budget doubled while
// none fits, which leaves `budget` at the one that found it and counts each
// doubling in `widenings`. Fails, with an error at the unit's op, when a
// budget that holds every boundary tensor with no mask digit held
// (lns::unheldBytes) has no plan: a plan that holds no mask digit fits there,
// so that is a fault.
FailureOr<const lns::ArchiveEntry *> widenedAnswer(lns::SparseArchive &archive,
                                                   const DerivationUnit &unit,
                                                   lns::PathBudget &budget,
                                                   size_t &widenings) {
  assert(*budget.maxBytes > 0 && "a widened budget starts above zero bytes");
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  int64_t unheld = lns::unheldBytes(unit);
  while (true) {
    FailureOr<const lns::ArchiveEntry *> found = archive.answer(unit, budget);
    if (failed(found) || *found)
      return found;
    if (*budget.maxBytes >= unheld)
      return unit.op->emitError()
             << "the unit has no sparse plan even within a budget of "
             << *budget.maxBytes
             << " bytes per device, where every mask digit can be unheld";
    budget.maxBytes = *budget.maxBytes > most / 2 ? most : *budget.maxBytes * 2;
    ++widenings;
  }
}

// The byte budget a guide unit is priced within (see guideUnit): its
// tileBudget at `doublings`, floored at the bytes of its contract's ends.
// None below the unit's tile (negative doublings), with `entry` refused.
std::optional<lns::PathBudget> guideBudget(const FlatPlanUnit &unit,
                                           int doublings,
                                           CostCache::UnitEntry &entry) {
  lns::PathBudget budget = lns::tileBudget(unit, doublings);
  // Below the unit's unreplicated tile no layout fits.
  if (doublings < 0) {
    entry.refused = true;
    entry.rejection = "the unit's budget of " +
                      std::to_string(*budget.maxBytes) +
                      " bytes per device is below its unreplicated tile";
    return std::nullopt;
  }
  // The unit may always hold what it is handed and hands on.
  budget.maxBytes = std::max({*budget.maxBytes, layoutBytes(unit, unit.lin),
                              layoutBytes(unit, unit.lout)});
  return budget;
}

} // namespace

FailureOr<std::string>
unitCacheKey(DistributedKernelOp unit, const TermAssignment &contract,
             const CostSetup &setup, const MeshCostParams &meshParams,
             UnitPlans unitPlans, const GuideUnitOptions &guide,
             const SparseUnitOptions &sparse, const std::string *fingerprint) {
  FailureOr<std::string> built = failure();
  if (!fingerprint) {
    built = kernelFingerprint(unit);
    if (failed(built))
      return failure();
    fingerprint = &*built;
  }
  return sha256Hex(
      *fingerprint + "\n" +
      mlir::debugString(printTermAssignment(unit.getContext(), contract)) +
      "\n" + setup.backend->name().str() + "\n" + setup.target.cacheKey() +
      "\n" + meshParamsKey(meshParams) + "\n" + meshStridesKey(setup) +
      "\nunit plans " + unitPlansKey(unitPlans, guide, sparse));
}

KernelCost KernelCostQuery::priceUnit(DistributedKernelOp kernel,
                                      const KernelReading &reading,
                                      const KernelFingerprint *fingerprint) {
  assert((!fingerprint || fingerprint->digest || !fingerprint->error.empty()) &&
         "a fingerprint holds a digest or the errors building it raised");
  MLIRContext *context = kernel.getContext();
  CostCache &cache = getCostCache(context);
  ErrorCollector errors(context, "the derivation unit can't be priced");
  auto rejected = [&]() {
    CostCache::UnitEntry entry;
    entry.rejection = errors.str();
    return entry;
  };

  // A unit is a singleton kernel: its body is the one op and the yield.
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  if (succeeded(contract) && fingerprint && !fingerprint->digest) {
    KernelCost cost{std::nullopt, fingerprint->error, /*cached=*/false};
    cost.unit = CostCache::UnitEntry();
    cost.unit->rejection = fingerprint->error;
    return cost;
  }
  bool frontierMode = unitPlans == UnitPlans::Guide && guide.frontiers;
  bool searchMode = unitPlans == UnitPlans::Sparse && sparse.archive;
  if (succeeded(contract) && frontierMode) {
    FailureOr<CostCache::UnitEntry> priced = guideUnit(op, *contract);
    CostCache::UnitEntry entry =
        succeeded(priced) ? std::move(*priced) : rejected();
    KernelCost cost{entry.latency, entry.rejection, /*cached=*/false};
    cost.unit = std::move(entry);
    return cost;
  }
  if (succeeded(contract) && searchMode) {
    // A unit that has no derivation unit is rejected as a bad part. Once it
    // has one, every failure of sparseUnit is a fault of the pricing
    // (sparseUnitOrFault), as is a failed check under `checkUnitPrices`; the
    // search fails on either (TermPricer::pricingFaults, checkFailure), and
    // the entry is rejected, never cached.
    FailureOr<DerivationUnit> unit = getDerivationUnit(op, *contract);
    FailureOr<CostCache::UnitEntry> priced = failure();
    if (succeeded(unit))
      priced = sparseUnitOrFault(op, *unit, sparse.archive, errors);
    bool checkFailed = succeeded(priced) && checkUnitPrices &&
                       priced->segmentPlan &&
                       failed(checkSparseUnit(op, *contract, *priced));
    if (checkFailed && !firstCheckFailure)
      firstCheckFailure = errors.str();
    CostCache::UnitEntry entry =
        succeeded(priced) && !checkFailed ? std::move(*priced) : rejected();
    KernelCost cost{entry.latency, entry.rejection, /*cached=*/false};
    cost.unit = std::move(entry);
    return cost;
  }
  FailureOr<std::string> key = failure();
  if (succeeded(contract))
    key = unitCacheKey(kernel, *contract, setup, meshParams, unitPlans, guide,
                       sparse, fingerprint ? &*fingerprint->digest : nullptr);
  if (failed(contract) || failed(key)) {
    KernelCost cost{std::nullopt, errors.str(), /*cached=*/false};
    cost.unit = rejected();
    return cost;
  }

  // While a test forces the solve-summary check, a unit solved before is
  // solved again: the check runs on every solve rather than in a mode the key
  // names, so a cached solve would skip it.
  bool forced = pricingChecked() &&
                getFaultSource().forcesFault(PricingCheck::SolveSummary);
  std::optional<CostCache::UnitEntry> entry =
      forced ? std::nullopt : cache.lookupUnit(*key);
  bool cached = entry.has_value();
  if (!entry) {
    // A pricing fault met while solving the unit (TermPricer::pricingFaults)
    // is the pricing's rather than the unit's, so its rejection isn't
    // cached; the setup keeps the fault for the search to fail on.
    size_t faultsBefore = pricingFaultCount();
    FailureOr<CostCache::UnitEntry> planned =
        unitPlans == UnitPlans::Explored ? exploreUnit(op, *contract, reading)
        : unitPlans == UnitPlans::Guide  ? solveGuideUnit(op, *contract)
        : unitPlans == UnitPlans::Sparse
            ? solveSparseUnit(op, *contract, errors)
            : planUnit(op, *contract, *key);
    entry = succeeded(planned) ? std::move(*planned) : rejected();
    if (pricingFaultCount() == faultsBefore)
      cache.insertUnit(*key, *entry);
  }
  // The check runs on every explored unit and every guide or sparse unit
  // priced in solve mode, cache hits included:
  // - an explored unit has an explore key;
  // - a solved guide unit has a level, which only solve mode sets;
  // - a sparse unit has a segment plan, unless it was refused.
  // A failure is reported without being cached, since it indicates a bug in
  // the pricing rather than a property of the unit. A solved guide or sparse
  // unit's failure is also kept (checkFailure).
  bool checkFailed = false;
  if (checkUnitPrices && entry->exploreKey)
    checkFailed = failed(checkExploredUnit(op, *contract, reading, *entry));
  if (checkUnitPrices && entry->segmentPlan &&
      failed(checkSparseUnit(op, *contract, *entry))) {
    checkFailed = true;
    if (!firstCheckFailure)
      firstCheckFailure = errors.str();
  }
  if (checkUnitPrices && entry->level &&
      failed(checkSolvedGuideUnit(op, *contract, *entry))) {
    checkFailed = true;
    if (!firstCheckFailure)
      firstCheckFailure = errors.str();
  }
  if (checkFailed) {
    CostCache::UnitEntry failedCheck;
    failedCheck.rejection = errors.str();
    KernelCost cost{std::nullopt, failedCheck.rejection, cached};
    cost.unit = std::move(failedCheck);
    return cost;
  }
  KernelCost cost{entry->latency, entry->rejection, cached};
  cost.unit = std::move(*entry);
  return cost;
}

TermPricer &KernelCostQuery::getFaultSource() {
  if (!faultSource)
    faultSource = getTermPricer(setup, /*dumpKernelModulesTo=*/"");
  return *faultSource;
}

bool KernelCostQuery::pricingChecked() const {
  return unitPlans == UnitPlans::Guide || unitPlans == UnitPlans::Sparse;
}

size_t KernelCostQuery::pricingFaultCount() {
  if (!pricingChecked())
    return 0;
  return getFaultSource().pricingFaults().size();
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::exploreUnit(Operation *op, const TermAssignment &contract,
                             const KernelReading &reading) {
  MLIRContext *context = op->getContext();
  // Explore's mesh digits are prime, as the fixed plan's are.
  TermAssignment primeContract = refineToPrimeMesh(contract);
  warnNonPowerOfTwoDigits(op, contract);
  if (!explorer)
    explorer = &UnitExplorer::get(setup, dumpKernelModulesTo);
  // The access is held across the query and the lookup, which explore under it.
  // Nothing called from here may take another access.
  DerivationCache::Access derivation = getDerivationCache(context).use();
  FailureOr<UnitQuery> query =
      unitQuery(derivation, op, primeContract, &reading);
  if (failed(query))
    return failure();
  ExploreCache &cache = explorer->getCache();
  FailureOr<Lookup> found = lookup(cache, derivation, *query, op->getLoc());
  if (failed(found)) {
    // The lookup's own error names the key; the contract it read is the
    // unit's.
    op->emitError() << "pricing the unit by explore failed at the contract "
                    << query->contractText;
    return failure();
  }

  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Explored;
  entry.exploreKey = std::make_shared<const ExploreKey>(std::move(query->key));
  entry.exploreEntry = found->entry;
  entry.latency = found->price;
  return entry;
}

LogicalResult KernelCostQuery::checkExploredUnit(
    Operation *op, const TermAssignment &contract, const KernelReading &reading,
    const CostCache::UnitEntry &entry) {
  TermAssignment primeContract = refineToPrimeMesh(contract);
  if (!explorer)
    explorer = &UnitExplorer::get(setup, dumpKernelModulesTo);
  DerivationCache::Access derivation =
      getDerivationCache(op->getContext()).use();
  FailureOr<UnitQuery> query =
      unitQuery(derivation, op, primeContract, &reading);
  if (failed(query))
    return failure();
  ExploreCache &cache = explorer->getCache();
  // Present already unless the entry came from an explorer that is gone.
  if (failed(cache.explore(derivation, query->key, op->getLoc())))
    return failure();
  if (failed(checkUnitQueryDigits(*query, primeContract, op)))
    return failure();
  return cache.checkEntryPrice(query->key, *entry.exploreEntry, query->binding,
                               query->volume, *entry.latency, op->getLoc());
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::guideUnit(Operation *op, const TermAssignment &contract) {
  assert(guide.frontiers && "frontier mode has frontiers");
  FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, contract);
  if (failed(unit))
    return failure();
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Guide;
  std::optional<lns::PathBudget> budget =
      guideBudget(*unit, guide.budgetDoublings, entry);
  if (!budget)
    return entry;
  FailureOr<lns::FrontierPrice> priced =
      guide.frontiers->priceWidened(*unit, *budget, meshParams);
  if (failed(priced))
    return failure();
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      guide.frontiers->terms(*unit, *priced, meshParams);
  if (failed(terms))
    return failure();
  entry.terms = std::move(*terms);
  entry.flatPlan = std::make_shared<const FlatPlan>(std::move(*priced->plan));
  entry.member = priced->member;
  entry.peakReplication = priced->peak.replication;
  entry.peakBytes = priced->peak.bytes;
  entry.latency = priced->cost;
  return entry;
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::solveGuideUnit(Operation *op, const TermAssignment &contract) {
  assert(!guide.frontiers && "solve mode has no frontiers");
  FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, contract);
  if (failed(unit))
    return failure();
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Guide;
  std::optional<lns::PathBudget> budget =
      guideBudget(*unit, guide.budgetDoublings, entry);
  if (!budget)
    return entry;
  FailureOr<lns::GuideStore *> store =
      lns::GuideStore::get(*unit, setup, solveStoreOptions(guide));
  if (failed(store))
    return failure();
  lns::PathPricing &pricing =
      lns::pricingAt(setup, meshParams, guide.relayoutKey, guide.termKey);
  lns::Priced priced;
  FailureOr<size_t> widenings = lns::widenUntilPlanned(
      *unit, *budget, [&](const lns::PathBudget &within) -> FailureOr<bool> {
        FailureOr<lns::Priced> solved =
            (*store)->price(*unit, pricing, within, guide.level);
        if (failed(solved))
          return failure();
        priced = std::move(*solved);
        return priced.plan.has_value();
      });
  if (failed(widenings))
    return failure();
  ++guideSolveStats.solves;
  guideSolveStats.widenings += *widenings;

  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      lns::solvedPlanTerms(*unit, *priced.plan, pricing, meshParams,
                           guide.tables);
  if (failed(terms))
    return failure();
  double total = 0;
  for (const CostCache::UnitEntry::Term &term : *terms)
    total += term.latency;
  // The summary prices the plan as the solve's tables and relayout memo did,
  // so a difference is a fault of the pricing.
  if (!lns::pricesAgree(total, priced.cost) ||
      pricing.termPricer->forcesFault(PricingCheck::SolveSummary)) {
    std::string message;
    llvm::raw_string_ostream(message)
        << "the unit's level " << guide.level << " plan "
        << lns::formatPlan(*priced.plan) << " costs "
        << llvm::formatv("{0:f6}", priced.cost) << " solved but "
        << llvm::formatv("{0:f6}", total) << " from its summary";
    return pricing.termPricer->emitPricingFault(op->getLoc(),
                                                std::move(message));
  }
  entry.terms = std::move(*terms);
  entry.flatPlan = std::make_shared<const FlatPlan>(std::move(*priced.plan));
  entry.level = guide.level;
  entry.peakReplication = priced.peakReplication;
  entry.peakBytes = priced.peakBytes;
  entry.latency = total;
  return entry;
}

LogicalResult
KernelCostQuery::checkSolvedGuideUnit(Operation *op,
                                      const TermAssignment &contract,
                                      const CostCache::UnitEntry &entry) {
  FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, contract);
  if (failed(unit))
    return failure();
  FailureOr<PlacedFlatPlan> materialized =
      materializeFlatPlan(*unit, *entry.flatPlan);
  if (failed(materialized))
    return failure();
  FailureOr<lns::FlatPlanPrice> reprice = lns::priceFlatPlan(
      lns::pricingAt(setup, meshParams, guide.relayoutKey, guide.termKey).query,
      *materialized);
  if (failed(reprice))
    return failure();
  if (!lns::pricesAgree(*entry.latency, reprice->total))
    return op->emitError() << "the unit's solved plan "
                           << lns::formatPlan(*entry.flatPlan) << " costs "
                           << llvm::formatv("{0:f6}", *entry.latency) << " but "
                           << llvm::formatv("{0:f6}", reprice->total)
                           << " term by term";
  return success();
}

void KernelCostQuery::setSparseArchive(lns::SparseArchive &archive) {
  assert(unitPlans == UnitPlans::Sparse && "only sparse units read an archive");
  assert(&archive.getDeriver().getQuery() == this &&
         "the archive's deriver prices at this query's links");
  sparse.archive = &archive;
}

void KernelCostQuery::keepSparseAnswer(DistributedKernelOp kernel,
                                       const KernelReading &reading,
                                       const CostCache::UnitEntry &entry) {
  assert(unitPlans == UnitPlans::Sparse && sparse.archive &&
         "only a search's sparse answers are kept");
  assert(entry.source == CostCache::UnitEntry::Source::Sparse &&
         entry.segmentPlan && "a kept answer has a segment plan");
  // The search priced the unit at this reading, so its contract and
  // fingerprint were built then. The archive isn't part of the key, so a
  // solve-mode query, which has none, reads the entry at the same key.
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  assert(succeeded(contract) && "a priced unit has a contract");
  FailureOr<std::string> key = unitCacheKey(
      kernel, *contract, setup, meshParams, unitPlans, guide, sparse);
  assert(succeeded(key) && "a priced unit has a fingerprint");
  getCostCache(kernel.getContext()).keepSearchAnswer(*key, entry);
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::solveSparseUnit(Operation *op, const TermAssignment &contract,
                                 const ErrorCollector &errors) {
  FailureOr<DerivationUnit> unit = getDerivationUnit(op, contract);
  if (failed(unit))
    return failure();
  return sparseUnitOrFault(op, *unit, /*archive=*/nullptr, errors);
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::sparseUnitOrFault(Operation *op, const DerivationUnit &unit,
                                   lns::SparseArchive *archive,
                                   const ErrorCollector &errors) {
  size_t faultsBefore = pricingFaultCount();
  FailureOr<CostCache::UnitEntry> priced = sparseUnit(op, unit, archive);
  if (failed(priced) && pricingFaultCount() == faultsBefore)
    getFaultSource().notePricingFault(errors.str());
  return priced;
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::sparseUnit(Operation *op, const DerivationUnit &unit,
                            lns::SparseArchive *archive) {
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Sparse;
  // As guideBudget: below the unit's unreplicated tile no layout fits.
  if (sparse.budgetDoublings < 0) {
    entry.refused = true;
    entry.rejection = "the unit's budget of 2^" +
                      std::to_string(sparse.budgetDoublings) +
                      " times its unreplicated tile fits no layout";
    return entry;
  }
  double start = lns::processSeconds();
  llvm::scope_exit countSeconds(
      [&] { sparseStats.seconds += lns::processSeconds() - start; });
  // Solve mode's deriver and archive are the unit's alone, so its first
  // answer reads no ledger or skeleton another unit filled.
  std::unique_ptr<lns::SparseDeriver> ownDeriver;
  std::unique_ptr<lns::SparseArchive> ownArchive;
  if (!archive) {
    ownDeriver = std::make_unique<lns::SparseDeriver>(*this);
    ownArchive = std::make_unique<lns::SparseArchive>(*ownDeriver);
    archive = ownArchive.get();
  }
  lns::PathBudget budget = lns::tileBudget(unit, sparse.budgetDoublings);
  FailureOr<const lns::ArchiveEntry *> answer =
      widenedAnswer(*archive, unit, budget, sparseStats.widenings);
  if (failed(answer))
    return failure();
  ++sparseStats.answers;

  // The archived entry keeps the price alone; the terms, with their
  // relayouts' steps and kind terms' pieces, which the rollout times, come
  // from pricing its plan again through the deriver's ledger, which knows
  // every atom.
  lns::SparseDeriver &deriver = archive->getDeriver();
  const Skeleton &skeleton = deriver.skeleton(unit, (*answer)->skeleton);
  SegmentPlan plan = archive->planFor(unit, **answer);
  FailureOr<lns::PricedPlan> priced =
      deriver.pricer().price(unit, skeleton, plan.layouts, budget,
                             /*withSteps=*/true, /*withPieces=*/true);
  if (failed(priced))
    return failure();
  std::string planText = formatSegmentPlan(skeleton, plan);
  assert(!priced->refused && "an archived plan is legal within its budget");
  // The re-price prices the archived plan through the same ledger, so a
  // difference is a fault of the pricing.
  if (!lns::pricesAgree(priced->cost, (*answer)->cost) ||
      getFaultSource().forcesFault(PricingCheck::SparseReprice)) {
    std::string message;
    llvm::raw_string_ostream(message)
        << "the unit's sparse plan " << planText << " is archived at "
        << llvm::formatv("{0:f6}", (*answer)->cost) << " but costs "
        << llvm::formatv("{0:f6}", priced->cost) << " term by term";
    return getFaultSource().emitPricingFault(op->getLoc(), std::move(message));
  }
  entry.terms = std::move(priced->terms);
  entry.segmentPlan = std::make_shared<const std::string>(std::move(planText));
  entry.peakReplication = priced->peakReplication;
  entry.peakBytes = priced->peakBytes;
  entry.latency = priced->cost;
  return entry;
}

LogicalResult
KernelCostQuery::checkSparseUnit(Operation *op, const TermAssignment &contract,
                                 const CostCache::UnitEntry &entry) {
  FailureOr<DerivationUnit> unit = getDerivationUnit(op, contract);
  if (failed(unit))
    return failure();
  // The plan was legal within the budget it was found at; the check is of
  // its price, so no budget limits it here. Atoms are keyed positionally, so
  // two atoms the deriver's canonical keys wrongly merged are priced apart.
  FailureOr<lns::PricedPlan> reprice = lns::priceSegmentPlanAfresh(
      *this, *unit, *entry.segmentPlan, lns::PathBudget{},
      lns::AtomKeyOptions::positional());
  if (failed(reprice))
    return failure();
  if (reprice->refused)
    return op->emitError() << "the unit's sparse plan " << *entry.segmentPlan
                           << " is refused when priced afresh: "
                           << reprice->rejection;
  if (!lns::pricesAgree(*entry.latency, reprice->cost))
    return op->emitError() << "the unit's sparse plan " << *entry.segmentPlan
                           << " costs "
                           << llvm::formatv("{0:f6}", *entry.latency) << " but "
                           << llvm::formatv("{0:f6}", reprice->cost)
                           << " priced afresh";
  return success();
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::planUnit(Operation *op, const TermAssignment &contract,
                          llvm::StringRef unitKey) {
  FailureOr<MaterializedPlan> plan = choosePlan(op, contract);
  if (failed(plan))
    return failure();

  CostCache::UnitEntry entry;
  entry.key = plan->plan.key;
  entry.frontierIndex = plan->plan.frontierIndex;
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      priceTerms(op, *plan, unitKey);
  if (failed(terms))
    return failure();
  entry.terms = std::move(*terms);
  double total = 0;
  for (const CostCache::UnitEntry::Term &term : entry.terms)
    total += term.latency;
  entry.latency = total;
  return entry;
}

FailureOr<std::vector<CostCache::UnitEntry::Term>>
KernelCostQuery::priceTerms(Operation *op, const MaterializedPlan &materialized,
                            llvm::StringRef unitKey) {
  const GrammarRegistry &registry = getGrammarRegistry(op->getContext());
  std::vector<CostCache::UnitEntry::Term> terms;
  for (auto [index, kind, assignment, loweringOp] :
       llvm::enumerate(materialized.plan.kinds, materialized.plan.assignments,
                       materialized.loweringOps)) {
    CostCache::UnitEntry::Term term{
        kind,
        mlir::debugString(printTermAssignment(op->getContext(), assignment)),
        describeTensorPlacement(assignment.inputs.front()) + " -> " +
            describeTensorPlacement(assignment.outputs.front()),
        0};
    if (kind == "relayout") {
      Type elementType = getElementTypes(loweringOp).first.front();
      FailureOr<double> latency =
          priceRelayout(assignment.inputs.front(), assignment.outputs.front(),
                        assignment.mesh, elementType, op, &term.steps);
      if (failed(latency))
        return failure();
      term.latency = *latency;
    } else {
      const GrammarKindEntry *kindEntry = registry.lookup(kind);
      assert(kindEntry && "a plan's terms are of registered kinds");
      std::string dumpStem = "unit-" + unitKey.substr(0, 12).str() + "-term" +
                             std::to_string(index);
      FailureOr<double> latency =
          lowerTerm(*kindEntry, loweringOp, assignment, dumpStem,
                    /*parts=*/nullptr, /*kernelTextKeys=*/nullptr, &term.cut);
      if (failed(latency))
        return failure();
      term.latency = *latency;
    }
    terms.push_back(std::move(term));
  }
  return terms;
}

FailureOr<double> KernelCostQuery::priceRelayout(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  FailureOr<std::optional<NormalizedCollective>> form =
      relayoutForm(from, to, termMesh, elementType, op);
  if (failed(form))
    return failure();
  if (!*form)
    return 0.0;
  return priceForm(**form, meshParams, op, steps);
}

FailureOr<std::optional<NormalizedCollective>> KernelCostQuery::relayoutForm(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op) {
  return collectiveFromLayouts(setup.mesh, termMesh, from, to, elementType,
                               op->getLoc(), /*reduction=*/std::nullopt,
                               verifyScratch);
}

FailureOr<double>
priceForm(const NormalizedCollective &form, const MeshCostParams &params,
          Operation *op,
          std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  bool collectiveCached;
  CostCache::CollectiveEntry priced =
      priceNormalized(form, params, op->getContext(), collectiveCached);
  if (!priced.cost)
    return op->emitError() << "a relayout of the unit's plan can't be planned: "
                           << priced.unplannable;
  if (steps)
    *steps = std::move(priced.steps);
  return *priced.cost;
}

double minimumMovePrice(const MeshCostParams &params) {
  return params.launchLatency;
}

FailureOr<double> KernelCostQuery::priceKindTerm(
    const GrammarKindEntry &entry, Operation *op,
    const TermAssignment &assignment, llvm::StringRef dumpStem,
    SmallVector<Part, 4> *parts, SmallVectorImpl<std::string> *kernelTextKeys) {
  if (parts && entry.parts) {
    FailureOr<SmallVector<Part, 4>> handWritten = entry.parts(op, assignment);
    if (failed(handWritten))
      return failure();
    *parts = std::move(*handWritten);
    parts = nullptr;
  }
  return lowerTerm(entry, op, assignment, dumpStem, parts, kernelTextKeys);
}

FailureOr<double>
KernelCostQuery::annotatedLatency(ModuleOp simplifiedKernelModule,
                                  SmallVectorImpl<std::string> *textKeys) {
  CostCache &cache = getCostCache(simplifiedKernelModule.getContext());
  std::string textKey =
      kernelTextKey(*setup.backend, setup.target, simplifiedKernelModule);
  if (textKeys)
    textKeys->push_back(textKey);
  if (std::optional<double> latency = cache.lookupAnnotatedLatency(textKey))
    return *latency;
  FailureOr<CostCache::AnnotatedKernel> annotated = annotateAndCache(
      cache, textKey, *setup.backend, setup.target, simplifiedKernelModule);
  if (failed(annotated))
    return failure();
  return annotated->latency;
}

double withoutFusedTransposes(double latency, double fused) {
  assert(fused <= latency &&
         "a kernel costs at least the transposes it holds alone");
  return latency - fused;
}

namespace {

// The grammar kind `op` is a term of, or for a program op a recognizer
// describes, its op name.
std::string getKindName(Operation *op) {
  if (auto term = dyn_cast<GrammarTermOp>(op))
    return term.getKind().str();
  if (auto term = dyn_cast<TermOp>(op))
    return term.getKind().str();
  return op->getName().getStringRef().str();
}

// The per-device bytes of `kernel`'s @kernel arguments and results, a run's
// local tensors, the partition id among them.
double runTouchedBytes(ModuleOp kernel) {
  auto function = kernel.lookupSymbol<func::FuncOp>("kernel");
  FunctionType type = function.getFunctionType();
  double bytes = 0;
  for (Type value :
       llvm::concat<const Type>(type.getInputs(), type.getResults())) {
    std::optional<double> tensorBytes = staticTensorBytes(value);
    assert(tensorBytes && "a run's local types are static and sized");
    bytes += *tensorBytes;
  }
  return bytes;
}

// A communicating term kernel's pieces as the per-device lowering emits them
// (KernelCost::pieces): the glue kernel `before`, the term's cut `termCut`
// (priceCut's record), then the glue kernel `after`, each present when `glue`
// has that kernel. Reads and outputs are translated from the term's values to
// the kernel's through `glue`:
// - a term input read directly or from the glue kernel before the term reads
//   that kernel argument or glue result;
// - a term input whose chain folds is read at the chain's start, a kernel
//   argument, by the term's first run, and at the result that run exports
//   for it (UnfoldedTermGlue::foldedOutputs) by later pieces and outputs;
// - a term piece's index moves past the glue piece before it.
// The first run's result numbers are those of the cut without glue, then the
// exported ones. They can differ from the lowering's, which is harmless: the
// events read only which piece a read names.
std::shared_ptr<const CostCache::UnitEntry::Cut>
recordTermKernelPieces(const CostCache::UnitEntry::Cut &termCut,
                       const UnfoldedTermGlue &glue,
                       std::optional<CostCache::UnitEntry::Piece> before,
                       std::optional<CostCache::UnitEntry::Piece> after) {
  using Piece = CostCache::UnitEntry::Piece;
  using Read = Piece::Read;
  using Kind = TermKernelValue::Kind;
  assert(before.has_value() == bool(glue.before) &&
         after.has_value() == bool(glue.after) &&
         "one glue piece per glue kernel");
  unsigned shift = before ? 1 : 0;
  unsigned afterPiece = shift + termCut.pieces.size();
  auto argumentOrGlueBefore = [](TermKernelValue value) -> Read {
    if (value.kind == Kind::Argument)
      return {Read::Kind::TermInput, value.index};
    assert(value.kind == Kind::GlueBefore &&
           "a term operand is a kernel argument or glue before the term");
    return {Read::Kind::PieceOutput, 0, value.index};
  };
  // A read of the term's piece `piece` (the term's outputs read as no
  // piece's).
  auto ofTermRead = [&](Read read, std::optional<size_t> piece) -> Read {
    switch (read.kind) {
    case Read::Kind::TermInput: {
      const UnfoldedTermGlue::TermOperand &operand =
          glue.termOperands[read.index];
      if (operand.folded && piece != 0) {
        auto exported = glue.foldedOutputs.find(read.index);
        assert(exported != glue.foldedOutputs.end() &&
               "the first run exports each folded input read after it");
        return {Read::Kind::PieceOutput, shift, exported->second};
      }
      return argumentOrGlueBefore(operand.source);
    }
    case Read::Kind::PieceOutput:
      read.index += shift;
      return read;
    case Read::Kind::PartitionId:
    case Read::Kind::CopiedOp:
      return read;
    }
    llvm_unreachable("unknown read kind");
  };
  auto ofValue = [&](TermKernelValue value) -> Read {
    switch (value.kind) {
    case Kind::Argument:
    case Kind::GlueBefore:
      return argumentOrGlueBefore(value);
    case Kind::TermResult:
      return ofTermRead(termCut.outputs[value.index], std::nullopt);
    case Kind::GlueAfter:
      return {Read::Kind::PieceOutput, afterPiece, value.index};
    }
    llvm_unreachable("unknown value kind");
  };

  auto cut = std::make_shared<CostCache::UnitEntry::Cut>();
  if (before) {
    llvm::transform(glue.beforeReads, std::back_inserter(before->reads),
                    ofValue);
    cut->pieces.push_back(std::move(*before));
  }
  for (auto [index, piece] : llvm::enumerate(termCut.pieces)) {
    Piece &translated = cut->pieces.emplace_back(piece);
    for (Read &read : translated.reads)
      read = ofTermRead(read, index);
  }
  if (after) {
    llvm::transform(glue.afterReads, std::back_inserter(after->reads), ofValue);
    cut->pieces.push_back(std::move(*after));
  }
  llvm::transform(glue.results, std::back_inserter(cut->outputs), ofValue);
  return cut;
}

} // namespace

FailureOr<double> KernelCostQuery::lowerTerm(
    const GrammarKindEntry &entry, Operation *op,
    const TermAssignment &assignment, llvm::StringRef dumpStem,
    SmallVector<Part, 4> *parts, SmallVectorImpl<std::string> *kernelTextKeys,
    std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut,
    PhysicalMeshOp loweringMesh) {
  assert(!(loweringMesh && parts) && "a chunk's lowering reads no parts");
  PhysicalMeshOp mesh = loweringMesh ? loweringMesh : setup.mesh;
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(entry, op, assignment, mesh);
  if (failed(lowered))
    return failure();
  if (parts) {
    FailureOr<SmallVector<Part, 4>> emitted = readParts(
        lowered->getEmittedOps(), getPhysicalAxes(setup.mesh), op->getLoc());
    if (failed(emitted))
      return failure();
    *parts = std::move(*emitted);
  }
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  return priceCut(cut, op, mesh, dumpStem, kernelTextKeys, recordedCut);
}

FailureOr<double> KernelCostQuery::priceCut(
    TermPieces &cut, Operation *op, PhysicalMeshOp mesh,
    llvm::StringRef dumpStem, SmallVectorImpl<std::string> *kernelTextKeys,
    std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut) {
  using Piece = CostCache::UnitEntry::Piece;
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(mesh);
  std::optional<size_t> chunkAxis = getChunkAxis(mesh);
  // Filled per piece as it is priced, kinds and reads last.
  std::vector<Piece> recorded(recordedCut ? cut.pieces.size() : 0);
  // The latency of run `piece`'s `kernel` simplified, less its fused
  // transposes, with its text key in `key`. The fused transposes are read off
  // the simplified module before the backend annotates it, which may move ops
  // out of @kernel.
  auto priceRun = [&](unsigned piece, ModuleOp kernel,
                      std::string &key) -> FailureOr<double> {
    if (failed(simplifier(kernel)))
      return failure();
    if (!dumpStem.empty() && !dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(op, kernel, dumpKernelModulesTo, dumpStem)))
      return failure();
    FailureOr<double> fused = fusedLatency(cut, piece);
    if (failed(fused))
      return failure();
    SmallVector<std::string, 1> keys;
    FailureOr<double> latency = annotatedLatency(kernel, &keys);
    key = std::move(keys.back());
    if (kernelTextKeys)
      kernelTextKeys->push_back(key);
    if (failed(latency))
      return failure();
    return withoutFusedTransposes(*latency, *fused);
  };

  // A local term is one kernel. A term that communicates pays each of its
  // collectives through its normal form, each communication op through its
  // summary alone (priceCommunication), and each local run between them as a
  // kernel of its own, as a kernel and the collectives around it would be,
  // less its fused transposes (getFusedTransposes), each priced by the
  // backend as a kernel holding that transpose alone.
  // Collectives and communication ops are summed before runs, not in piece
  // order:
  // - floating-point addition depends on order, and a term's price is defined
  //   as its collectives' and communication ops' costs, then its runs', each in
  //   emission order;
  // - a collective that can't be planned fails the term before any run is
  //   simplified, dumped or recorded in `kernelTextKeys`.
  double total = 0;
  for (auto [index, piece] : llvm::enumerate(cut.pieces)) {
    if (auto *communication =
            std::get_if<TermPiece::Communication>(&piece.content)) {
      assert(!hasDeviceIds(communication->op) &&
             "pricing lowerings build no ids");
      PrimitiveStep step = priceCommunication(
          *readCommunicationSummary(communication->op), meshParams);
      double latency = step.isolatedDuration();
      total += latency;
      if (recordedCut) {
        recorded[index].form = describeCommunication(communication->op);
        recorded[index].latency = latency;
        recorded[index].steps =
            std::make_shared<const std::vector<PrimitiveStep>>(1,
                                                               std::move(step));
      }
      continue;
    }
    auto *collective = std::get_if<TermPiece::Collective>(&piece.content);
    if (!collective)
      continue;
    std::string reason;
    std::optional<NormalizedCollective> form =
        normalizeCollective(collective->op, physicalAxes, reason);
    assert(form && "a lowering emits atomic collectives, which normalize");
    if (chunkAxis)
      form = withoutChunkAxis(std::move(*form), *chunkAxis);
    bool cached;
    CostCache::CollectiveEntry priced =
        priceNormalized(*form, meshParams, op->getContext(), cached);
    if (!priced.cost)
      return op->emitError()
             << "the " << getKindName(op)
             << " term's collective can't be planned: " << priced.unplannable;
    total += *priced.cost;
    if (recordedCut) {
      recorded[index].form = describeNormalizedCollective(*form);
      recorded[index].latency = *priced.cost;
      recorded[index].steps = std::move(priced.steps);
    }
  }
  for (auto [index, piece] : llvm::enumerate(cut.pieces)) {
    auto *run = std::get_if<TermPiece::Run>(&piece.content);
    if (!run)
      continue;
    std::string key;
    FailureOr<double> latency = priceRun(index, *run->kernel, key);
    if (failed(latency))
      return failure();
    total += *latency;
    if (recordedCut) {
      recorded[index].form = std::move(key);
      recorded[index].latency = *latency;
      recorded[index].touchedBytes = runTouchedBytes(*run->kernel);
    }
  }
  if (!recordedCut)
    return total;
  for (auto [piece, record] : llvm::zip_equal(cut.pieces, recorded)) {
    record.kind = std::holds_alternative<TermPiece::Run>(piece.content)
                      ? Piece::Kind::Run
                  : std::holds_alternative<TermPiece::Collective>(piece.content)
                      ? Piece::Kind::Collective
                      : Piece::Kind::Communication;
    llvm::transform(piece.reads, std::back_inserter(record.reads),
                    recordSource);
  }
  auto cutRecord = std::make_shared<CostCache::UnitEntry::Cut>();
  cutRecord->pieces = std::move(recorded);
  llvm::transform(cut.outputs, std::back_inserter(cutRecord->outputs),
                  recordSource);
  *recordedCut = std::move(cutRecord);
  return total;
}

FailureOr<double> KernelCostQuery::fusedLatency(const TermPieces &cut,
                                                unsigned piece) {
  SmallVector<stablehlo::TransposeOp> fused = getFusedTransposes(cut, piece);
  double total = 0;
  for (stablehlo::TransposeOp transpose : fused) {
    FailureOr<double> latency = transposeLatency(transpose);
    if (failed(latency))
      return failure();
    total += *latency;
  }
  fusedTransposeCount += fused.size();
  return total;
}

FailureOr<double>
KernelCostQuery::heldFusedLatency(ModuleOp kernelModule,
                                  ArrayRef<stablehlo::TransposeOp> fused) {
  // Transposes are matched by kind, so this relies on the simplifier
  // (canonicalization and CSE) never composing a transpose into another of
  // the same kind: a fused term transpose that the glued module lost while one
  // of its kind survives would otherwise still be taken off.
  auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  SmallVector<stablehlo::TransposeOp> held(
      kernel.getOps<stablehlo::TransposeOp>());
  double total = 0;
  size_t count = 0;
  for (stablehlo::TransposeOp transpose : fused) {
    auto *match = llvm::find_if(held, [&](stablehlo::TransposeOp candidate) {
      return candidate &&
             candidate.getOperand().getType() ==
                 transpose.getOperand().getType() &&
             candidate.getPermutation() == transpose.getPermutation();
    });
    if (match == held.end())
      continue;
    *match = nullptr;
    FailureOr<double> latency = transposeLatency(transpose);
    if (failed(latency))
      return failure();
    total += *latency;
    ++count;
  }
  fusedTransposeCount += count;
  return total;
}

FailureOr<double>
KernelCostQuery::transposeLatency(stablehlo::TransposeOp transpose) {
  std::pair<Type, Attribute> kind{transpose.getOperand().getType(),
                                  transpose.getPermutationAttr()};
  if (auto found = transposeLatencies.find(kind);
      found != transposeLatencies.end())
    return found->second;
  Location loc = transpose.getLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(transpose.getContext());
  builder.setInsertionPointToEnd(module->getBody());
  auto kernel = builder.create<func::FuncOp>(
      loc, "kernel",
      builder.getFunctionType(transpose.getOperand().getType(),
                              transpose.getType()));
  builder.setInsertionPointToEnd(kernel.addEntryBlock());
  Value alone = builder.create<stablehlo::TransposeOp>(
      loc, transpose.getType(), kernel.getArgument(0),
      transpose.getPermutationAttr());
  builder.create<func::ReturnOp>(loc, alone);
  if (failed(simplifier(*module)))
    return failure();
  FailureOr<double> latency = annotatedLatency(*module);
  if (succeeded(latency))
    transposeLatencies[kind] = *latency;
  return latency;
}

FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
KernelCostQuery::termCut(const GrammarKindEntry &entry, Operation *op,
                         const TermAssignment &assignment) {
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(entry, op, assignment, setup.mesh);
  if (failed(lowered))
    return failure();
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  std::shared_ptr<const CostCache::UnitEntry::Cut> recordedCut;
  if (failed(priceCut(cut, op, setup.mesh, /*dumpStem=*/"",
                      /*kernelTextKeys=*/nullptr, &recordedCut)))
    return failure();
  return recordedCut;
}

std::optional<KernelCost> KernelCostQuery::priceTermKernel(
    DistributedKernelOp kernel, const KernelReading &reading,
    PhysicalMeshOp mesh,
    SmallVectorImpl<stablehlo::TransposeOp> &fusedTransposes,
    OwningOpRef<ModuleOp> &fusedSource) {
  if (!isTermKernel(kernel))
    return std::nullopt;
  auto term = *kernel.getBody().front().getOps<TermOp>().begin();
  // A kind without a base case is `lower`'s to reject.
  const GrammarKindEntry *entry = getRegisteredBaseCase(term);
  if (!entry)
    return std::nullopt;
  ErrorCollector errors(kernel.getContext(),
                        "the term kernel can't be lowered");
  auto rejected = [&] {
    return KernelCost{std::nullopt, errors.str(), /*cached=*/false};
  };
  FailureOr<TermAssignment> assignment = assignmentFromIR(term, reading);
  if (failed(assignment))
    return rejected();
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(*entry, term, *assignment, mesh);
  if (failed(lowered))
    return rejected();
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  // A term without cut points (collectives and communication ops) is one run,
  // which the carrier lowers with its glue in one kernel; the term's run is
  // simplified as priceCut simplifies it, to find the same fused transposes,
  // and outlives this call in `fusedSource`.
  if (!cut.source) {
    OwningOpRef<ModuleOp> &run =
        std::get<TermPiece::Run>(cut.pieces.front().content).kernel;
    // Without a simplified run there is nothing to take off; `lower` prices
    // the kernel, or rejects it, as for any other kernel.
    if (failed(simplifier(*run)))
      return std::nullopt;
    llvm::append_range(fusedTransposes, getFusedTransposes(cut, 0));
    fusedSource = std::move(run);
    return std::nullopt;
  }
  // Glue the lowering can't fold into the term's runs is a kernel of its own
  // there, so it is priced as one; folded glue is free, as in the term's
  // price. The glue is read off the cut before priceCut simplifies its runs.
  FailureOr<UnfoldedTermGlue> glue =
      buildUnfoldedTermGlue(kernel, reading, mesh, cut);
  if (failed(glue))
    return rejected();
  std::shared_ptr<const CostCache::UnitEntry::Cut> termCut;
  FailureOr<double> latency = priceCut(cut, term, mesh,
                                       /*dumpStem=*/"term-kernel",
                                       /*kernelTextKeys=*/nullptr, &termCut);
  if (failed(latency))
    return rejected();
  // Each glue kernel as a run piece, in emission order; none for a side
  // without one.
  std::optional<CostCache::UnitEntry::Piece> gluePieces[2];
  for (auto [side, module] :
       llvm::enumerate(std::array<OwningOpRef<ModuleOp> *, 2>{&glue->before,
                                                              &glue->after})) {
    if (!*module)
      continue;
    if (failed(simplifier(**module)))
      return rejected();
    if (!dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(term, **module, dumpKernelModulesTo,
                                "term-kernel-glue")))
      return rejected();
    SmallVector<std::string, 1> keys;
    FailureOr<double> glueLatency = annotatedLatency(**module, &keys);
    if (failed(glueLatency))
      return rejected();
    *latency += *glueLatency;
    CostCache::UnitEntry::Piece &piece = gluePieces[side].emplace();
    piece.kind = CostCache::UnitEntry::Piece::Kind::Run;
    piece.form = std::move(keys.back());
    piece.latency = *glueLatency;
    piece.touchedBytes = runTouchedBytes(**module);
  }
  KernelCost cost{*latency, "", /*cached=*/false};
  cost.pieces = recordTermKernelPieces(
      *termCut, *glue, std::move(gluePieces[0]), std::move(gluePieces[1]));
  return cost;
}

} // namespace mlir::enzyme::distributed
