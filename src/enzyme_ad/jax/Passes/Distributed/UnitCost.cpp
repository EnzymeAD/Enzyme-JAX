// The pricing of derivation units: KernelCostQuery::priceUnit and the scratch
// lowering of a plan's terms.

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FormatVariadic.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Lookup.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"
#include "src/enzyme_ad/jax/Passes/Distributed/UnitExplorer.h"

#include <algorithm>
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
  if (cached && unitPlans == UnitPlans::Explored)
    ++stats.answeredFromUnitCache;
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
  if (!explorer) {
    explorer = &UnitExplorer::get(setup, dumpKernelModulesTo);
    keysAtFirstUse = explorer->getCache().numKeys();
  }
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
  ++stats.lookups;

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
  if (!explorer) {
    explorer = &UnitExplorer::get(setup, dumpKernelModulesTo);
    keysAtFirstUse = explorer->getCache().numKeys();
  }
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
  // relayouts' steps, come from pricing its plan again through the deriver's
  // ledger, which knows every atom.
  lns::SparseDeriver &deriver = archive->getDeriver();
  const Skeleton &skeleton = deriver.skeleton(unit, (*answer)->skeleton);
  SegmentPlan plan = archive->planFor(unit, **answer);
  FailureOr<lns::PricedPlan> priced = deriver.pricer().price(
      unit, skeleton, plan.layouts, budget, /*withSteps=*/true);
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
          priceKindTerm(*kindEntry, loweringOp, assignment, dumpStem);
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

// A term's lowered body cut at its collectives into local runs. Run k holds
// the StableHLO ops that run between collectives k - 1 and k, the last run
// those after the last collective. Each op is placed in the latest run its
// users allow, so that work which needn't precede a collective (decoding the
// device coordinates, say) joins the run after it rather than costing a
// launch of its own. Ops without operands (constants, iotas) are not placed:
// each run that reads one gets its own copy.
class LocalRuns {
public:
  LocalRuns(Block &body, ArrayRef<DistributedCollectiveOp> collectives)
      : body(body), numRuns(collectives.size() + 1) {
    for (auto [index, collective] : llvm::enumerate(collectives))
      collectiveIndex[collective] = index;
    for (Operation &op : llvm::reverse(body.without_terminator()))
      if (isPlaced(op))
        runOf[&op] = latestRun(op);
  }

  // Run `run` as a @kernel function from the values it reads to the values
  // others read, in a module of its own; null when the run has no op.
  OwningOpRef<ModuleOp> buildModule(size_t run, Location loc) {
    SmallVector<Operation *> ops;
    for (Operation &op : body.without_terminator())
      if (isPlaced(op) && runOf.lookup(&op) == run)
        ops.push_back(&op);
    if (ops.empty())
      return nullptr;
    llvm::SmallPtrSet<Operation *, 16> inRun(ops.begin(), ops.end());

    SmallVector<Value> inputs, outputs;
    for (Operation *op : ops)
      for (Value operand : getReadValues(op)) {
        Operation *producer = operand.getDefiningOp();
        if ((producer && (inRun.contains(producer) || isCopied(*producer))) ||
            llvm::is_contained(inputs, operand))
          continue;
        inputs.push_back(operand);
      }
    for (Operation *op : ops)
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !inRun.contains(body.findAncestorOpInBlock(*user));
            }))
          outputs.push_back(result);

    OpBuilder builder(loc.getContext());
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    builder.setInsertionPointToStart(module->getBody());
    auto function = builder.create<func::FuncOp>(
        loc, "kernel",
        builder.getFunctionType(ValueRange(inputs).getTypes(),
                                ValueRange(outputs).getTypes()));
    Block *entry = function.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    IRMapping mapping;
    mapping.map(inputs, entry->getArguments());
    for (Operation *op : ops) {
      for (Value operand : getReadValues(op))
        if (Operation *producer = operand.getDefiningOp();
            producer && isCopied(*producer) && !mapping.contains(operand))
          builder.clone(*producer, mapping);
      builder.clone(*op, mapping);
    }
    builder.create<func::ReturnOp>(
        loc, llvm::map_to_vector(outputs, [&](Value output) {
          return mapping.lookup(output);
        }));
    return module;
  }

  size_t getNumRuns() const { return numRuns; }

private:
  static bool isStablehlo(Operation &op) {
    return isa_and_nonnull<stablehlo::StablehloDialect>(op.getDialect());
  }
  static bool isCopied(Operation &op) {
    return isStablehlo(op) && op.getNumOperands() == 0;
  }
  static bool isPlaced(Operation &op) {
    return isStablehlo(op) && !isCopied(op);
  }

  // The values `op` reads from outside itself: its operands, and those its
  // regions read from above.
  static SmallVector<Value> getReadValues(Operation *op) {
    SmallVector<Value> values(op->getOperands());
    llvm::SetVector<Value> above;
    getUsedValuesDefinedAbove(op->getRegions(), above);
    values.append(above.begin(), above.end());
    return values;
  }

  // The latest run `op` may join: no later than any run that reads it, and
  // than the run before any collective it feeds.
  size_t latestRun(Operation &op) {
    size_t run = numRuns - 1;
    for (Operation *nestedUser : op.getUsers()) {
      Operation *user = body.findAncestorOpInBlock(*nestedUser);
      if (auto collective = dyn_cast<DistributedCollectiveOp>(user))
        run = std::min(run, collectiveIndex.lookup(collective));
      else if (isPlaced(*user))
        run = std::min(run, runOf.lookup(user));
      else
        assert(isa<func::ReturnOp>(user) &&
               "a lowering's StableHLO values feed StableHLO ops, "
               "collectives and its outputs");
    }
    return run;
  }

  Block &body;
  size_t numRuns;
  llvm::DenseMap<Operation *, size_t> collectiveIndex;
  llvm::DenseMap<Operation *, size_t> runOf;
};

} // namespace

FailureOr<double> KernelCostQuery::lowerTerm(
    const GrammarKindEntry &entry, Operation *op,
    const TermAssignment &assignment, llvm::StringRef dumpStem,
    SmallVector<Part, 4> *parts, SmallVectorImpl<std::string> *kernelTextKeys) {
  MLIRContext *context = op->getContext();
  Location loc = op->getLoc();
  auto [inputElementTypes, outputElementTypes] = getElementTypes(op);
  SmallVector<Type> inputTypes;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.inputs, inputElementTypes))
    inputTypes.push_back(getLocalType(tensor, elementType));

  // The lowered term: a @kernel function from the local inputs to the local
  // outputs, with the device coordinates decoded from a hoisted partition id
  // argument, as hoistPartitionId leaves a lowered kernel. The module holds a
  // copy of the mesh for the axis values a collective names.
  OpBuilder builder(context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  Operation *meshCopy = builder.clone(*setup.mesh);
  auto function = builder.create<func::FuncOp>(
      loc, "kernel", builder.getFunctionType(inputTypes, {}));
  Block *body = function.addEntryBlock();
  builder.setInsertionPointToStart(body);
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(setup.mesh);
  LoweringContext lowering{builder, loc,
                           decodeDeviceCoordinates(builder, loc,
                                                   assignment.mesh.digits,
                                                   physicalAxes),
                           setup.mesh};
  size_t setupOps = body->getOperations().size();
  FailureOr<SmallVector<Value>> outputs =
      entry.lower(lowering, op, assignment, body->getArguments());
  if (failed(outputs))
    return failure();
  if (parts) {
    FailureOr<SmallVector<Part, 4>> emitted =
        readParts(llvm::drop_begin(*body, setupOps), physicalAxes, loc);
    if (failed(emitted))
      return failure();
    *parts = std::move(*emitted);
  }
  builder.create<func::ReturnOp>(loc, *outputs);
  // Every partition id, nested ones too, becomes one new argument, as
  // hoistPartitionId does to a kernel.
  SmallVector<stablehlo::PartitionIdOp> partitionIds;
  function.walk([&](stablehlo::PartitionIdOp partitionId) {
    partitionIds.push_back(partitionId);
  });
  if (!partitionIds.empty()) {
    BlockArgument hoisted =
        body->addArgument(partitionIds.front().getType(), loc);
    for (stablehlo::PartitionIdOp partitionId : partitionIds) {
      partitionId.getResult().replaceAllUsesWith(hoisted);
      partitionId.erase();
    }
  }
  function.setType(builder.getFunctionType(body->getArgumentTypes(),
                                           ValueRange(*outputs).getTypes()));

  auto priceKernel = [&](ModuleOp kernel) -> FailureOr<double> {
    if (failed(simplifier(kernel)))
      return failure();
    if (!dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(op, kernel, dumpKernelModulesTo, dumpStem)))
      return failure();
    return annotatedLatency(kernel, kernelTextKeys);
  };

  // A local term is one kernel. A term that communicates pays each of its
  // collectives through its normal form and each local run between them as a
  // kernel of its own, as a kernel and the collectives around it would be.
  SmallVector<DistributedCollectiveOp> collectives(
      body->getOps<DistributedCollectiveOp>());
  if (collectives.empty()) {
    meshCopy->erase();
    return priceKernel(*module);
  }
  // Ops no output or collective reads (device coordinates of digits the
  // lowering doesn't read) would make a run of their own a launch.
  // Walks the whole block, terminator included (never trivially dead), so
  // that erasing the current op leaves the early-incremented iterator valid.
  for (Operation &dead : llvm::make_early_inc_range(llvm::reverse(*body)))
    if (isOpTriviallyDead(&dead))
      dead.erase();
  double total = 0;
  for (DistributedCollectiveOp collective : collectives) {
    std::string reason;
    std::optional<NormalizedCollective> form =
        normalizeCollective(collective, physicalAxes, reason);
    assert(form && "a lowering emits atomic collectives, which normalize");
    bool cached;
    CostCache::CollectiveEntry priced =
        priceNormalized(*form, meshParams, context, cached);
    if (!priced.cost)
      return op->emitError()
             << "the " << getKindName(op)
             << " term's collective can't be planned: " << priced.unplannable;
    total += *priced.cost;
  }
  LocalRuns runs(*body, collectives);
  for (size_t run = 0; run < runs.getNumRuns(); ++run) {
    OwningOpRef<ModuleOp> kernel = runs.buildModule(run, loc);
    if (!kernel)
      continue;
    FailureOr<double> latency = priceKernel(*kernel);
    if (failed(latency))
      return failure();
    total += *latency;
  }
  return total;
}

} // namespace mlir::enzyme::distributed
