#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Passes/Distributed/DistributedToStablehlo.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedDeviceClasses.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::enzyme::distributed {

namespace {

bool hasStaticShape(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  return !shaped || shaped.hasStaticShape();
}

// Whether `value` depends on the device that computes it.
bool dependsOnPartitionId(Value value) {
  SetVector<Operation *> slice;
  BackwardSliceOptions options;
  options.inclusive = true;
  (void)getBackwardSlice(value, &slice, options);
  return llvm::any_of(slice, [](Operation *op) {
    return isa<stablehlo::PartitionIdOp, stablehlo::ReplicaIdOp>(op);
  });
}

bool isConstant(Operation *op) { return op->hasTrait<OpTrait::ConstantLike>(); }

// Ops that are neither members nor boundaries: constants, cloned into each
// region reading them, and partition_id, a region input.
bool isSharedLeaf(Operation *op) {
  return isConstant(op) || isa<stablehlo::PartitionIdOp>(op);
}

// The operands of `op` and of the ops nested in it that are defined in
// `body`, the entry block: what `op` reads from the program around it.
SmallVector<Value> topLevelOperands(Operation *op, Block &body) {
  SmallVector<Value> operands;
  op->walk([&](Operation *inner) {
    for (Value operand : inner->getOperands())
      if (operand.getParentBlock() == &body)
        operands.push_back(operand);
  });
  return operands;
}

double bytesOfValues(ArrayRef<Value> values) {
  double bytes = 0;
  for (Value value : values)
    bytes += staticTensorBytes(value.getType()).value_or(0);
  return bytes;
}

ComputeClass classOf(Operation *op, const OpCost &cost) {
  if (cost.unknown)
    return ComputeClass::Unknown;
  StringRef name = op->getName().getStringRef();
  name.consume_front("stablehlo.");
  return llvm::StringSwitch<ComputeClass>(name)
      .Cases({"dot", "dot_general"}, ComputeClass::Dot)
      .Case("convolution", ComputeClass::Convolution)
      .Case("fft", ComputeClass::Fft)
      .Cases({"reduce", "reduce_window", "sort"}, ComputeClass::Reduce)
      .Cases({"transpose", "broadcast_in_dim", "slice", "dynamic_slice",
              "real_dynamic_slice", "dynamic_update_slice", "concatenate",
              "pad", "convert", "reverse", "copy"},
             ComputeClass::Movement)
      .Cases({"gather", "scatter"}, ComputeClass::GatherScatter)
      .Default(cost.flops > 0 ? ComputeClass::Elementwise
                              : ComputeClass::Other);
}

// The backend's latency of `annotated`'s top-level ops by class, with the
// roofline's flops and bytes for them.
std::map<ComputeClass, ClassCost> classCosts(ModuleOp annotated) {
  std::map<ComputeClass, ClassCost> classes;
  auto kernel = SymbolTable(annotated).lookup<func::FuncOp>("kernel");
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    // An op costOp skips (no static size) is reported as skipped, not
    // unknown, so here it takes its name's class with no flops or bytes.
    std::optional<OpCost> cost = costOp(&op);
    OpCost known = cost.value_or(OpCost{});
    ClassCost &entry = classes[classOf(&op, known)];
    entry.latency += getLatency(&op).value_or(0);
    ++entry.ops;
    entry.flops += known.flops;
    entry.bytes += known.bytes;
  }
  return classes;
}

// The backend's annotated module and latency for the simplified `module`
// under `textKey`: from the CostCache, else by annotating it in place.
FailureOr<std::pair<double, std::map<ComputeClass, ClassCost>>>
annotateRegion(ModuleOp module, StringRef textKey, const CostSetup &setup,
               bool &invoked) {
  CostCache &cache = getCostCache(module.getContext());
  invoked = false;
  if (std::optional<CostCache::AnnotatedKernel> cached =
          cache.lookupAnnotated(textKey)) {
    OwningOpRef<ModuleOp> annotated = parseSourceString<ModuleOp>(
        cached->moduleText, ParserConfig(module.getContext()));
    assert(annotated && "a cached kernel module was printed from valid IR");
    return std::make_pair(cached->latency, classCosts(*annotated));
  }
  FailureOr<CostCache::AnnotatedKernel> entry =
      annotateAndCache(cache, textKey, *setup.backend, setup.target, module);
  if (failed(entry))
    return failure();
  invoked = true;
  return std::make_pair(entry->latency, classCosts(module));
}

} // namespace

const char *toString(ComputeClass computeClass) {
  switch (computeClass) {
  case ComputeClass::Dot:
    return "dot";
  case ComputeClass::Convolution:
    return "convolution";
  case ComputeClass::Fft:
    return "fft";
  case ComputeClass::Elementwise:
    return "elementwise";
  case ComputeClass::Reduce:
    return "reduce";
  case ComputeClass::Movement:
    return "movement";
  case ComputeClass::GatherScatter:
    return "gather_scatter";
  case ComputeClass::Other:
    return "other";
  case ComputeClass::Unknown:
    return "unknown";
  }
  llvm_unreachable("every compute class has a name");
}

bool isRegionBoundary(Operation *op) { return isHloCommunication(op); }

void walkIssueOrder(
    const RegionCut &cut, ArrayRef<Operation *> collectives,
    function_ref<unsigned(unsigned region, ArrayRef<unsigned> reads)> addRegion,
    function_ref<SmallVector<unsigned>(unsigned collective,
                                       ArrayRef<unsigned> reads,
                                       std::optional<unsigned> issuedAfter)>
        addCollective) {
  DenseMap<Value, SmallVector<unsigned>> producers;
  auto readsOf = [&](ValueRange values) {
    SmallVector<unsigned> nodes;
    for (Value value : values)
      if (auto it = producers.find(value); it != producers.end())
        llvm::append_range(nodes, it->second);
    llvm::sort(nodes);
    nodes.erase(llvm::unique(nodes), nodes.end());
    return nodes;
  };

  // Per region, the results of the collectives it first receives.
  std::vector<SmallVector<Value>> received(cut.regions.size());
  for (Operation *collective : collectives)
    if (auto it = cut.firstReceive.find(collective);
        it != cut.firstReceive.end() && it->second < received.size())
      llvm::append_range(received[it->second], collective->getResults());

  SmallVector<unsigned> regionNodes;
  unsigned next = 0;
  auto addCollectivesAfter = [&](unsigned regions) {
    for (; next < collectives.size() &&
           cut.regionsBefore.lookup(collectives[next]) == regions;
         ++next) {
      Operation *collective = collectives[next];
      std::optional<unsigned> issuedAfter;
      if (regions)
        issuedAfter = regionNodes[regions - 1];
      SmallVector<unsigned> resultNodes =
          addCollective(next, readsOf(collective->getOperands()), issuedAfter);
      for (Value result : collective->getResults())
        producers[result] = resultNodes;
    }
  };

  addCollectivesAfter(0);
  for (auto [index, region] : llvm::enumerate(cut.regions)) {
    SmallVector<Value> reads(region.inputs);
    llvm::append_range(reads, received[index]);
    unsigned node = addRegion(index, readsOf(reads));
    regionNodes.push_back(node);
    for (Value output : region.outputs)
      producers[output] = {node};
    addCollectivesAfter(index + 1);
  }
  assert(next == collectives.size() &&
         "every collective is issued after some number of regions");
}

RegionCut cutRegions(func::FuncOp entry) {
  RegionCut cut;
  Block &body = entry.getBody().front();
  std::vector<ExportedRegion> regions;
  // Collectives whose results nothing has received yet.
  DenseSet<Operation *> unreceived;
  // Marks the collectives `reader` reads as received by `region`, and
  // returns whether there were any.
  auto receive = [&](Operation *reader, unsigned region) {
    bool receives = false;
    for (Value operand : topLevelOperands(reader, body))
      if (Operation *producer = operand.getDefiningOp())
        if (unreceived.erase(producer)) {
          cut.firstReceive[producer] = region;
          receives = true;
        }
    return receives;
  };
  bool runOpen = false;
  // A collective closes the run before it, and its first receive opens a
  // new one. The first reader of a collective's result receives it, whether
  // compute or another collective. A collective receiving one closes the run,
  // so the next compute op opens a region, numbered regions.size(), and that
  // region is the one that waits for it.
  for (Operation &op : body.without_terminator()) {
    if (isRegionBoundary(&op)) {
      receive(&op, regions.size());
      cut.regionsBefore[&op] = regions.size();
      unreceived.insert(&op);
      runOpen = false;
      continue;
    }
    if (isSharedLeaf(&op))
      continue;
    if (receive(&op, regions.size()) || !runOpen)
      regions.emplace_back();
    runOpen = true;
    cut.regionOf[&op] = regions.size() - 1;
    regions.back().ops.push_back(&op);
  }

  for (auto [index, region] : llvm::enumerate(regions)) {
    region.representative = index;
    llvm::SetVector<Value> inputs, outputs, partitionIds;
    for (Operation *op : region.ops) {
      for (Value operand : topLevelOperands(op, body)) {
        Operation *producer = operand.getDefiningOp();
        if (producer && cut.regionOf.count(producer) &&
            cut.regionOf.lookup(producer) == index)
          continue;
        if (producer && isConstant(producer))
          continue;
        if (producer && isa<stablehlo::PartitionIdOp>(producer))
          partitionIds.insert(operand);
        else
          inputs.insert(operand);
      }
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              Operation *ancestor = body.findAncestorOpInBlock(*user);
              auto it = cut.regionOf.find(ancestor);
              return it == cut.regionOf.end() || it->second != index;
            }))
          outputs.insert(result);
    }
    region.inputs.assign(inputs.begin(), inputs.end());
    region.inputs.append(partitionIds.begin(), partitionIds.end());
    region.outputs.assign(outputs.begin(), outputs.end());
    region.bytesIn = bytesOfValues(region.inputs);
    region.bytesOut = bytesOfValues(region.outputs);
  }
  cut.regions = std::move(regions);
  return cut;
}

OwningOpRef<ModuleOp> buildRegionModule(const ExportedRegion &region,
                                        MLIRContext *context) {
  Location loc = region.ops.front()->getLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder = OpBuilder::atBlockBegin(module->getBody());
  auto type = builder.getFunctionType(ValueRange(region.inputs).getTypes(),
                                      ValueRange(region.outputs).getTypes());
  auto kernel = builder.create<func::FuncOp>(loc, "kernel", type);
  Block *block = kernel.addEntryBlock();
  builder.setInsertionPointToStart(block);
  IRMapping mapping;
  mapping.map(region.inputs, block->getArguments());
  Block &body = *region.ops.front()->getBlock();
  for (Operation *op : region.ops) {
    for (Value operand : topLevelOperands(op, body))
      if (Operation *producer = operand.getDefiningOp();
          producer && isConstant(producer) && !mapping.contains(operand))
        builder.clone(*producer, mapping);
    builder.clone(*op, mapping);
  }
  SmallVector<Value> results = llvm::map_to_vector(
      region.outputs, [&](Value value) { return mapping.lookup(value); });
  builder.create<func::ReturnOp>(loc, results);
  copyReferencedSymbols(*module, {kernel}, region.ops.front());
  return module;
}

namespace {

// Marks the parameters of `module`, the module buildRegionModule built for
// `region`, that an update of the region overwrites in place. Whether an update
// is in place is judged on the whole entry (updatesInPlace), so no op after it,
// in the region or outside, reads the original buffer.
// buildRegionModule clones the region's ops in order, so the module's
// top-level updates pair with the region's, in the same order.
void markOverwritableInputs(const ExportedRegion &region, ModuleOp module) {
  auto kernel = SymbolTable(module).lookup<func::FuncOp>("kernel");
  auto updates =
      kernel.getBody().front().getOps<stablehlo::DynamicUpdateSliceOp>();
  auto originals = llvm::map_range(
      llvm::make_filter_range(region.ops,
                              llvm::IsaPred<stablehlo::DynamicUpdateSliceOp>),
      [](Operation *op) { return cast<stablehlo::DynamicUpdateSliceOp>(op); });
  for (auto [update, original] : llvm::zip_equal(updates, originals)) {
    auto parameter = dyn_cast_or_null<BlockArgument>(updatedBuffer(update));
    if (parameter && updatesInPlace(original))
      kernel.setArgAttr(parameter.getArgNumber(), kOverwritableAttrName,
                        UnitAttr::get(module.getContext()));
  }
}

} // namespace

FailureOr<RegionPricingStats>
priceRegions(RegionCut &cut, const CostSetup &setup, bool normalizeOffsets) {
  MLIRContext *context = setup.mesh->getContext();
  KernelModuleSimplifier simplify(context);
  RegionPricingStats stats;
  llvm::StringSet<> texts, normalizedKeys;
  // Pricing key -> the representative region.
  llvm::StringMap<unsigned> representatives;
  for (auto [index, region] : llvm::enumerate(cut.regions)) {
    OwningOpRef<ModuleOp> module = buildRegionModule(region, context);
    markOverwritableInputs(region, *module);
    if (failed(simplify(*module)))
      return failure(); // The failing pass already emitted a diagnostic.
    region.textKey = kernelTextKey(*setup.backend, setup.target, *module);
    OwningOpRef<ModuleOp> normalized = module->clone();
    setup.backend->normalizeForPricing(*normalized);
    region.normalizedKey =
        kernelTextKey(*setup.backend, setup.target, *normalized);
    texts.insert(region.textKey);
    normalizedKeys.insert(region.normalizedKey);

    StringRef pricingKey =
        normalizeOffsets ? region.normalizedKey : region.textKey;
    auto [it, first] = representatives.try_emplace(pricingKey, index);
    if (!first) {
      const ExportedRegion &representative = cut.regions[it->second];
      region.representative = it->second;
      region.latency = representative.latency;
      region.classes = representative.classes;
      ++stats.cacheHits;
      continue;
    }
    bool invoked;
    auto priced = annotateRegion(*module, region.textKey, setup, invoked);
    if (failed(priced))
      return failure();
    std::tie(region.latency, region.classes) = *priced;
    stats.invocations += invoked;
    stats.cacheHits += !invoked;
  }
  stats.uniqueText = texts.size();
  stats.uniqueNormalized = normalizedKeys.size();
  DenseMap<unsigned, unsigned> shared;
  for (const ExportedRegion &region : cut.regions)
    ++shared[region.representative];
  for (ExportedRegion &region : cut.regions)
    region.multiplicity = shared.lookup(region.representative);
  return stats;
}

double rooflineNanoseconds(func::FuncOp entry, const DeviceCostParams &device) {
  double total = 0;
  for (Operation &op : entry.getBody().front().without_terminator()) {
    // Communication is not compute (a frontend program has none anyway).
    if (isRegionBoundary(&op))
      continue;
    if (std::optional<OpCost> cost = costOp(&op))
      total += cost->time(device);
  }
  return total;
}

double heavyTierThreshold(double referenceNanoseconds, double share) {
  return share * referenceNanoseconds;
}

bool isBigTicket(const ExportedRegion &region, double threshold) {
  return region.latency * region.multiplicity >= threshold;
}

void makeScoringEntryPublic(ModuleOp module, func::FuncOp entry) {
  for (auto function : module.getOps<func::FuncOp>())
    function.setVisibility(function == entry
                               ? SymbolTable::Visibility::Public
                               : SymbolTable::Visibility::Private);
}

// The inliner also drops the functions nothing calls, our export's global
// wrapper around the entry among them.
void addScoringPreparationPasses(OpPassManager &pipeline) {
  pipeline.addPass(createInlinerPass(
      /*opPipelines=*/{}, /*defaultPipelineBuilder=*/[](OpPassManager &) {}));
  // Scoring prices the entry's top-level ops, so a loop is unrolled: each
  // trip's copy of the body is priced, its collectives are timed where that
  // trip issues them, and its values are held in the memory account as
  // straight-line code's are. Only constant trip counts are unrolled
  // (maxBoundedIterations=0): a limit that is merely bounded would price the
  // bound, so that loop stays rolled and diagnoseUnpriceable rejects it.
  EnzymeHLOUnrollPassOptions unroll;
  unroll.maxBoundedIterations = 0;
  pipeline.addPass(createEnzymeHLOUnrollPass(unroll));
  pipeline.addPass(createCSEPass());
  GreedyRewriteConfig canonicalizeConfig;
  canonicalizeConfig.setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
  pipeline.addPass(createCanonicalizerPass(canonicalizeConfig));
}

void addScoringPreparationDialects(DialectRegistry &registry) {
  OpPassManager preparation(ModuleOp::getOperationName());
  addScoringPreparationPasses(preparation);
  preparation.getDependentDialects(registry);
}

LogicalResult prepareForScoring(ModuleOp copy, func::FuncOp entry) {
  makeScoringEntryPublic(copy, entry);
  PassManager passManager(copy.getContext());
  addScoringPreparationPasses(passManager);
  return passManager.run(copy);
}

LogicalResult diagnoseUnpriceable(func::FuncOp entry,
                                  std::optional<unsigned> devices) {
  bool failed = false;
  entry.walk([&](Operation *op) {
    auto fail = [&](const Twine &message) {
      op->emitError() << "exported-program scoring can't price " << message;
      failed = true;
    };
    if (auto whileOp = dyn_cast<stablehlo::WhileOp>(op)) {
      WhileLoopInfo info(whileOp);
      if (info.computeInfo().failed() || !info.isValid() || !info.isConstant())
        return fail("stablehlo.while: its trip count is not a known constant");
      return fail("stablehlo.while of " + Twine(info.getConstantNumIters()) +
                  " trips: preparation could not unroll it");
    }
    // A resolved case is priced per device class; its results still get the
    // shape check below, as a branch may return an outside value unchecked.
    bool resolvedCase = false;
    if (auto caseOp = dyn_cast<stablehlo::CaseOp>(op);
        caseOp && devices && dependsOnPartitionId(caseOp.getIndex())) {
      if (!isResolvedPerDevice(caseOp, *devices))
        return fail("stablehlo.case on partition_id: its index can't be "
                    "evaluated per device from partition_id and constants");
      resolvedCase = true;
    }
    if (!resolvedCase && isa<stablehlo::CaseOp, stablehlo::IfOp>(op)) {
      if (dependsOnPartitionId(op->getOperand(0)))
        return fail(op->getName().getStringRef() +
                    " on partition_id: each device class takes its own branch");
      return fail(op->getName().getStringRef() +
                  " on data: its branch is not known statically");
    }
    if (isa<func::CallOp>(op))
      return fail("a call left after inlining");
    // A terminator returns what an earlier op already reported.
    if (op->hasTrait<OpTrait::IsTerminator>())
      return;
    if (!llvm::all_of(op->getOperandTypes(), hasStaticShape) ||
        !llvm::all_of(op->getResultTypes(), hasStaticShape))
      return fail("non-static shapes");
  });
  return success(!failed);
}

FailureOr<func::FuncOp> findScoringEntry(ModuleOp module, StringRef name) {
  SymbolTable symbols(module);
  if (!name.empty()) {
    if (auto entry = symbols.lookup<func::FuncOp>(name))
      return entry;
    return module.emitError() << "the scoring entry @" << name
                              << " is not a function of the module";
  }
  if (auto entry = symbols.lookup<func::FuncOp>(kPerDeviceEntryName))
    return entry;
  if (auto entry = symbols.lookup<func::FuncOp>("main"))
    return entry;
  return module.emitError()
         << "the module has neither @" << kPerDeviceEntryName << " nor @main";
}

FailureOr<SmallVector<std::optional<unsigned>>>
declaredDonations(func::FuncOp entry) {
  FailureOr<SmallVector<std::optional<unsigned>>> donors =
      getDonatedArguments(entry);
  if (failed(donors))
    return failure();
  for (auto [result, argument] : llvm::enumerate(*donors))
    if (argument &&
        entry.getArgumentTypes()[*argument] != entry.getResultTypes()[result])
      argument.reset();
  return donors;
}

} // namespace mlir::enzyme::distributed
