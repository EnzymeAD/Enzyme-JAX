// The pricing of derivation units: KernelCostQuery::priceUnit and the scratch
// lowering of a plan's terms.

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

namespace mlir::enzyme::distributed {

FailureOr<std::string> unitCacheKey(DistributedKernelOp unit,
                                    const TermAssignment &contract,
                                    const CostSetup &setup,
                                    const MeshCostParams &meshParams) {
  FailureOr<std::string> fingerprint = kernelFingerprint(unit);
  if (failed(fingerprint))
    return failure();
  // The mesh enters the key through its device numbering as well as its
  // parameters: two meshes of the same shape and different axis strides place
  // the contract's digits on different devices.
  std::string meshStrides;
  for (PhysicalCommAxisType axis : getPhysicalAxes(setup.mesh))
    meshStrides += std::to_string(axis.getIdStride()) + ",";
  return sha256Hex(
      *fingerprint + "\n" +
      mlir::debugString(printTermAssignment(unit.getContext(), contract)) +
      "\n" + setup.backend->name().str() + "\n" + setup.target.cacheKey() +
      "\n" + meshParamsKey(meshParams) + "\nid strides " + meshStrides);
}

KernelCost KernelCostQuery::priceUnit(DistributedKernelOp kernel,
                                      const KernelReading &reading) {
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
  FailureOr<std::string> key = failure();
  if (succeeded(contract))
    key = unitCacheKey(kernel, *contract, setup, meshParams);
  if (failed(contract) || failed(key)) {
    KernelCost cost{std::nullopt, errors.str(), /*cached=*/false};
    cost.unit = rejected();
    return cost;
  }

  std::optional<CostCache::UnitEntry> entry = cache.lookupUnit(*key);
  bool cached = entry.has_value();
  if (!entry) {
    FailureOr<CostCache::UnitEntry> planned = planUnit(op, *contract, *key);
    entry = succeeded(planned) ? std::move(*planned) : rejected();
    cache.insertUnit(*key, *entry);
  }
  KernelCost cost{entry->latency, entry->rejection, cached};
  cost.unit = std::move(*entry);
  return cost;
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
  const GrammarRegistry &registry = getGrammarRegistry(op->getContext());
  double total = 0;
  for (auto [index, kind, assignment, loweringOp] : llvm::enumerate(
           plan->plan.kinds, plan->plan.assignments, plan->loweringOps)) {
    CostCache::UnitEntry::Term term{
        kind,
        mlir::debugString(printTermAssignment(op->getContext(), assignment)),
        describeTensorPlacement(assignment.inputs.front()) + " -> " +
            describeTensorPlacement(assignment.outputs.front()),
        0};
    if (kind == "relayout") {
      Type elementType = getElementTypes(loweringOp).first.front();
      FailureOr<std::optional<NormalizedCollective>> normalized =
          collectiveFromLayouts(
              setup.mesh, assignment.mesh, assignment.inputs.front(),
              assignment.outputs.front(), elementType, op->getLoc());
      if (failed(normalized))
        return failure();
      if (*normalized) {
        bool collectiveCached;
        CostCache::CollectiveEntry priced = priceNormalized(
            **normalized, meshParams, op->getContext(), collectiveCached);
        if (!priced.cost)
          return op->emitError()
                 << "a relayout of the unit's plan can't be planned: "
                 << priced.unplannable;
        term.latency = *priced.cost;
      }
    } else {
      const GrammarKindEntry *kindEntry = registry.lookup(kind);
      assert(kindEntry && "a plan's terms are of registered kinds");
      std::string dumpStem = "unit-" + unitKey.substr(0, 12).str() + "-term" +
                             std::to_string(index);
      FailureOr<double> latency =
          lowerTerm(*kindEntry, loweringOp, assignment, dumpStem);
      if (failed(latency))
        return failure();
      term.latency = *latency;
    }
    total += term.latency;
    entry.terms.push_back(std::move(term));
  }
  entry.latency = total;
  return entry;
}

FailureOr<double> KernelCostQuery::lowerTerm(const GrammarKindEntry &entry,
                                             Operation *op,
                                             const TermAssignment &assignment,
                                             llvm::StringRef dumpStem) {
  assert(entry.lower && "a plan's non-relayout terms have base cases");
  MLIRContext *context = op->getContext();
  Location loc = op->getLoc();
  auto [inputElementTypes, outputElementTypes] = getElementTypes(op);
  SmallVector<Type> inputTypes;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.inputs, inputElementTypes))
    inputTypes.push_back(getLocalType(tensor, elementType));

  // The kernel module a cost backend takes (buildKernelBodyModule's form): a
  // @kernel function from the local inputs to the local outputs, with the
  // device coordinates decoded from a hoisted partition id argument, as
  // hoistPartitionId leaves a lowered kernel.
  OpBuilder builder(context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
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

  if (failed(simplifier(*module)))
    return failure();
  if (!dumpKernelModulesTo.empty() &&
      failed(dumpKernelModule(op, *module, dumpKernelModulesTo, dumpStem)))
    return failure();
  CostCache &cache = getCostCache(context);
  std::string textKey = kernelTextKey(*setup.backend, setup.target, *module);
  if (std::optional<double> latency = cache.lookupAnnotatedLatency(textKey))
    return *latency;
  FailureOr<CostCache::AnnotatedKernel> annotated =
      annotateAndCache(cache, textKey, *setup.backend, setup.target, *module);
  if (failed(annotated))
    return failure();
  return annotated->latency;
}

} // namespace mlir::enzyme::distributed
