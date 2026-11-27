// The pricing of derivation units: KernelCostQuery::priceUnit and the scratch
// lowering of a plan's terms.

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/FormatVariadic.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Lookup.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"
#include "src/enzyme_ad/jax/Passes/Distributed/UnitExplorer.h"

#include <algorithm>

namespace mlir::enzyme::distributed {

std::string meshStridesKey(const CostSetup &setup) {
  std::string strides = "id strides ";
  for (PhysicalCommAxisType axis : getPhysicalAxes(setup.mesh))
    strides += std::to_string(axis.getIdStride()) + ",";
  return strides;
}

std::optional<std::string>
guideUnitOptionsError(const GuideUnitOptions &options) {
  // As tile-doublings: every shift of an int64 tile stays defined.
  if (options.budgetDoublings < -62 || options.budgetDoublings > 62)
    return "unit-budget-doublings " + std::to_string(options.budgetDoublings) +
           " is outside -62 to 62";
  if (options.level != 1 && options.level != 2)
    return "finish-level " + std::to_string(options.level) +
           " is neither 1 nor 2";
  return std::nullopt;
}

namespace {

// `unitPlans` as unitCacheKey's text names it.
std::string unitPlansKey(UnitPlans unitPlans, const GuideUnitOptions &guide) {
  switch (unitPlans) {
  case UnitPlans::Fixed:
    return "fixed";
  case UnitPlans::Explored:
    return "explored";
  case UnitPlans::Guide:
    return "guide level " + std::to_string(guide.level) + " budget doublings " +
           std::to_string(guide.budgetDoublings);
  }
  llvm_unreachable("unknown unit plans");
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
             const std::string *fingerprint) {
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
      "\nunit plans " + unitPlansKey(unitPlans, guide));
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
  if (succeeded(contract) && unitPlans == UnitPlans::Guide && guide.frontiers) {
    FailureOr<CostCache::UnitEntry> priced = guideUnit(op, *contract);
    CostCache::UnitEntry entry =
        succeeded(priced) ? std::move(*priced) : rejected();
    KernelCost cost{entry.latency, entry.rejection, /*cached=*/false};
    cost.unit = std::move(entry);
    return cost;
  }
  FailureOr<std::string> key = failure();
  if (succeeded(contract))
    key = unitCacheKey(kernel, *contract, setup, meshParams, unitPlans, guide,
                       fingerprint ? &*fingerprint->digest : nullptr);
  if (failed(contract) || failed(key)) {
    KernelCost cost{std::nullopt, errors.str(), /*cached=*/false};
    cost.unit = rejected();
    return cost;
  }

  std::optional<CostCache::UnitEntry> entry = cache.lookupUnit(*key);
  bool cached = entry.has_value();
  if (!entry) {
    FailureOr<CostCache::UnitEntry> planned =
        unitPlans == UnitPlans::Explored ? exploreUnit(op, *contract, reading)
        : unitPlans == UnitPlans::Guide  ? solveGuideUnit(op, *contract)
                                         : planUnit(op, *contract, *key);
    entry = succeeded(planned) ? std::move(*planned) : rejected();
    cache.insertUnit(*key, *entry);
  }
  if (cached && unitPlans == UnitPlans::Explored)
    ++stats.answeredFromUnitCache;
  // The check runs on every explored or solved guide unit, cache hits
  // included. A failure is reported without being cached, since it indicates
  // a bug in the pricing rather than a property of the unit. A solved unit's
  // failure is also kept (checkFailure). Only solve mode sets a level.
  bool checkFailed = false;
  if (checkUnitPrices && entry->exploreKey)
    checkFailed = failed(checkExploredUnit(op, *contract, reading, *entry));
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
  lns::StoreOptions storeOptions;
  storeOptions.prune = guide.prune;
  storeOptions.relayoutKey = guide.relayoutKey;
  storeOptions.tables = guide.tables;
  FailureOr<lns::GuideStore *> store =
      lns::GuideStore::get(*unit, setup, storeOptions);
  if (failed(store))
    return failure();
  lns::PathPricing &pricing =
      lns::pricingAt(setup, meshParams, guide.relayoutKey);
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
  // The summary prices the plan as the solve's tables and relayout memo did.
  if (!lns::pricesAgree(total, priced.cost))
    return op->emitError() << "the unit's level " << guide.level << " plan "
                           << lns::formatPlan(*priced.plan) << " costs "
                           << llvm::formatv("{0:f6}", priced.cost)
                           << " solved but " << llvm::formatv("{0:f6}", total)
                           << " from its summary";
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
      lns::pricingAt(setup, meshParams, guide.relayoutKey).query,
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

FailureOr<double>
KernelCostQuery::priceKindTerm(const GrammarKindEntry &entry, Operation *op,
                               const TermAssignment &assignment,
                               llvm::StringRef dumpStem,
                               SmallVector<Part, 4> *parts) {
  if (!entry.lower && !entry.parts)
    return op->emitError() << "the term's grammar kind has neither a lowering "
                              "nor parts to price it by";
  FailureOr<double> latency = failure();
  LogicalResult priced =
      inMeshScope(op, assignment, [&](Operation *scoped) -> LogicalResult {
        FailureOr<SmallVector<Part, 4>> kindParts = SmallVector<Part, 4>();
        if (parts || !entry.lower)
          kindParts = partsOf(entry, scoped, assignment);
        if (failed(kindParts))
          return failure();
        latency = entry.lower ? lowerTerm(entry, scoped, assignment, dumpStem)
                              : priceParts(*kindParts, scoped, dumpStem);
        if (succeeded(latency) && parts)
          *parts = std::move(*kindParts);
        return success(succeeded(latency));
      });
  if (failed(priced))
    return failure();
  return latency;
}

LogicalResult
KernelCostQuery::inMeshScope(Operation *op, const TermAssignment &assignment,
                             function_ref<LogicalResult(Operation *)> use) {
  assert(PhysicalMeshOp(setup.mesh).getSymName() ==
             assignment.mesh.symbol.getValue() &&
         "a term is priced on the setup's mesh");
  if (succeeded(
          resolveSymbolOpFromAttr<PhysicalMeshOp>(op, assignment.mesh.symbol)))
    return use(op);
  auto function = op->getParentOfType<FunctionOpInterface>();
  assert(function && "a term out of its mesh's scope sits in a function");
  OwningOpRef<ModuleOp> scratch = ModuleOp::create(op->getLoc());
  OpBuilder builder = OpBuilder::atBlockBegin(scratch->getBody());
  builder.clone(*setup.mesh);
  IRMapping mapping;
  builder.clone(*function, mapping);
  return use(mapping.lookup(op));
}

namespace {

// The comparator a sort part is priced with. Its direction doesn't change the
// price, so it is `LT`.
void buildSortComparator(OpBuilder &builder, Location loc, Region &region,
                         ArrayRef<Type> elementTypes) {
  OpBuilder::InsertionGuard guard(builder);
  Block *block = builder.createBlock(&region);
  for (Type element : elementTypes)
    for (int side = 0; side < 2; ++side)
      block->addArgument(RankedTensorType::get({}, element), loc);
  Value less = stablehlo::CompareOp::create(builder, loc, block->getArgument(0),
                                            block->getArgument(1),
                                            stablehlo::ComparisonDirection::LT);
  stablehlo::ReturnOp::create(builder, loc, less);
}

// The body a reduce_window part is priced with: a sum for one operand, and
// for two the composition of affine maps, (a1, b1) then (a2, b2) is
// (a1 a2, a2 b1 + b2), the scan kinds' monoids (Scan.cpp).
void buildScanBody(OpBuilder &builder, Location loc, Region &region,
                   ArrayRef<Type> elementTypes) {
  OpBuilder::InsertionGuard guard(builder);
  Block *block = builder.createBlock(&region);
  for (int side = 0; side < 2; ++side)
    for (Type element : elementTypes)
      block->addArgument(RankedTensorType::get({}, element), loc);
  if (elementTypes.size() == 1) {
    Value sum = stablehlo::AddOp::create(builder, loc, block->getArgument(0),
                                         block->getArgument(1));
    stablehlo::ReturnOp::create(builder, loc, sum);
    return;
  }
  assert(elementTypes.size() == 2 && "an affine scan reduces two operands");
  Value a = stablehlo::MulOp::create(builder, loc, block->getArgument(0),
                                     block->getArgument(2));
  Value scaled = stablehlo::MulOp::create(builder, loc, block->getArgument(2),
                                          block->getArgument(1));
  Value b =
      stablehlo::AddOp::create(builder, loc, scaled, block->getArgument(3));
  stablehlo::ReturnOp::create(builder, loc, ValueRange{a, b});
}

} // namespace

FailureOr<double> KernelCostQuery::priceParts(ArrayRef<Part> parts,
                                              Operation *op,
                                              llvm::StringRef dumpStem) {
  double total = 0;
  for (auto [index, part] : llvm::enumerate(parts)) {
    FailureOr<double> latency =
        std::holds_alternative<NormalizedCollective>(part.content)
            ? priceForm(std::get<NormalizedCollective>(part.content),
                        meshParams, op)
            : priceKernelPart(std::get<Part::Kernel>(part.content), op,
                              dumpStem.str() + "-part" + std::to_string(index));
    if (failed(latency))
      return failure();
    total += *latency;
  }
  return total;
}

FailureOr<double> KernelCostQuery::priceKernelPart(const Part::Kernel &kernel,
                                                   Operation *op,
                                                   llvm::StringRef dumpStem) {
  Location loc = op->getLoc();
  MLIRContext *context = loc.getContext();
  OpBuilder builder(context);
  auto typesOf = [](ArrayRef<SmallVector<int64_t>> shapes,
                    ArrayRef<Type> elementTypes) {
    SmallVector<Type> types;
    for (auto [shape, element] : llvm::zip_equal(shapes, elementTypes))
      types.push_back(RankedTensorType::get(shape, element));
    return types;
  };
  SmallVector<Type> operandTypes =
      typesOf(kernel.operandShapes, kernel.operandElementTypes);
  SmallVector<Type> resultTypes =
      typesOf(kernel.resultShapes, kernel.resultElementTypes);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  auto function = builder.create<func::FuncOp>(
      loc, "kernel", builder.getFunctionType(operandTypes, resultTypes));
  Block *body = function.addEntryBlock();
  builder.setInsertionPointToStart(body);
  OperationState state(loc, kernel.kind);
  state.addOperands(body->getArguments());
  state.addTypes(resultTypes);
  state.addAttributes(kernel.attributes.getValue());
  // A part records no regions; these two kinds are the ones that need one.
  if (kernel.kind == "stablehlo.sort")
    buildSortComparator(builder, loc, *state.addRegion(),
                        kernel.operandElementTypes);
  if (kernel.kind == "stablehlo.reduce_window")
    buildScanBody(builder, loc, *state.addRegion(),
                  ArrayRef(kernel.resultElementTypes));
  Operation *partOp = builder.create(state);
  builder.create<func::ReturnOp>(loc, partOp->getResults());
  if (failed(simplifier(*module)))
    return failure();
  if (!dumpKernelModulesTo.empty() &&
      failed(dumpKernelModule(op, *module, dumpKernelModulesTo, dumpStem)))
    return failure();
  return annotatedLatency(*module);
}

FailureOr<double>
KernelCostQuery::annotatedLatency(ModuleOp simplifiedKernelModule) {
  CostCache &cache = getCostCache(simplifiedKernelModule.getContext());
  std::string textKey =
      kernelTextKey(*setup.backend, setup.target, simplifiedKernelModule);
  if (std::optional<double> latency = cache.lookupAnnotatedLatency(textKey))
    return *latency;
  FailureOr<CostCache::AnnotatedKernel> annotated = annotateAndCache(
      cache, textKey, *setup.backend, setup.target, simplifiedKernelModule);
  if (failed(annotated))
    return failure();
  return annotated->latency;
}

namespace {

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
      : numRuns(collectives.size() + 1) {
    for (auto [index, collective] : llvm::enumerate(collectives))
      collectiveIndex[collective] = index;
    for (Operation &op : llvm::reverse(body.without_terminator()))
      if (isPlaced(op))
        runOf[&op] = latestRun(op);
  }

  // Run `run` as a @kernel function from the values it reads to the values
  // others read, in a module of its own; null when the run has no op.
  OwningOpRef<ModuleOp> buildModule(Block &body, size_t run, Location loc) {
    SmallVector<Operation *> ops;
    for (Operation &op : body.without_terminator())
      if (isPlaced(op) && runOf.lookup(&op) == run)
        ops.push_back(&op);
    if (ops.empty())
      return nullptr;
    llvm::SmallPtrSet<Operation *, 16> inRun(ops.begin(), ops.end());

    SmallVector<Value> inputs, outputs;
    for (Operation *op : ops)
      for (Value operand : op->getOperands()) {
        Operation *producer = operand.getDefiningOp();
        if ((producer && (inRun.contains(producer) || isCopied(*producer))) ||
            llvm::is_contained(inputs, operand))
          continue;
        inputs.push_back(operand);
      }
    for (Operation *op : ops)
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !inRun.contains(user);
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
      for (Value operand : op->getOperands())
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

  // The latest run `op` may join: no later than any run that reads it, and
  // than the run before any collective it feeds.
  size_t latestRun(Operation &op) {
    size_t run = numRuns - 1;
    for (Operation *user : op.getUsers()) {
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

  size_t numRuns;
  llvm::DenseMap<Operation *, size_t> collectiveIndex;
  llvm::DenseMap<Operation *, size_t> runOf;
};

} // namespace

FailureOr<double> KernelCostQuery::lowerTerm(const GrammarKindEntry &entry,
                                             Operation *op,
                                             const TermAssignment &assignment,
                                             llvm::StringRef dumpStem) {
  assert(entry.lower && "lowerTerm lowers a kind that has a base case");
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
  LoweringContext lowering{
      builder, loc,
      decodeDeviceCoordinates(builder, loc, assignment.mesh.digits,
                              getPhysicalAxes(setup.mesh))};
  FailureOr<SmallVector<Value>> outputs =
      entry.lower(lowering, op, assignment, body->getArguments());
  if (failed(outputs))
    return failure();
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
    return annotatedLatency(kernel);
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
  double total = 0;
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(setup.mesh);
  for (DistributedCollectiveOp collective : collectives) {
    std::string reason;
    std::optional<NormalizedCollective> form =
        normalizeCollective(collective, physicalAxes, reason);
    if (!form)
      return op->emitError()
             << "the term's collective can't be normalized: " << reason;
    FailureOr<double> latency = priceForm(*form, meshParams, op);
    if (failed(latency))
      return failure();
    total += *latency;
  }
  LocalRuns runs(*body, collectives);
  for (size_t run = 0; run < runs.getNumRuns(); ++run) {
    OwningOpRef<ModuleOp> kernel = runs.buildModule(*body, run, loc);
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
