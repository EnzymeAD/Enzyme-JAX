#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Passes/Distributed/DistributedToStablehlo.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::enzyme::distributed {

namespace {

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

// Sets every slice's starts, every pad's low padding and every constant's
// value in `module` to fixed values, keeping each op's types, so regions that
// differ only there print alike. The result still verifies.
void eraseOffsets(ModuleOp module) {
  module.walk([](Operation *op) {
    if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
      auto type = cast<RankedTensorType>(slice.getType());
      SmallVector<int64_t> starts(type.getRank(), 0), limits;
      for (auto [size, stride] :
           llvm::zip_equal(type.getShape(), slice.getStrides()))
        limits.push_back(size ? (size - 1) * stride + 1 : 0);
      slice.setStartIndices(starts);
      slice.setLimitIndices(limits);
      return;
    }
    if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
      auto operand = cast<RankedTensorType>(pad.getOperand().getType());
      auto result = cast<RankedTensorType>(pad.getType());
      SmallVector<int64_t> low(operand.getRank(), 0), high;
      for (auto [index, interior] : llvm::enumerate(pad.getInteriorPadding())) {
        int64_t size = operand.getDimSize(index);
        high.push_back(result.getDimSize(index) - size -
                       std::max<int64_t>(size - 1, 0) * interior);
      }
      pad.setEdgePaddingLow(low);
      pad.setEdgePaddingHigh(high);
      return;
    }
    if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
      auto type = cast<ShapedType>(constant.getType());
      Attribute zero = Builder(op->getContext()).getZeroAttr(type);
      if (zero)
        constant.setValueAttr(cast<ElementsAttr>(zero));
    }
  });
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

RegionCut cutRegions(func::FuncOp entry) {
  RegionCut cut;
  Block &body = entry.getBody().front();
  SmallVector<Operation *> members;
  DenseMap<Operation *, unsigned> position;
  for (Operation &op : body.without_terminator()) {
    unsigned next = position.size();
    position[&op] = next;
    unsigned depth = 0;
    for (Value operand : topLevelOperands(&op, body))
      if (Operation *producer = operand.getDefiningOp())
        depth = std::max(depth, cut.depthOf.lookup(producer) +
                                    (isRegionBoundary(producer) ? 1 : 0));
    cut.depthOf[&op] = depth;
    if (!isRegionBoundary(&op) && !isSharedLeaf(&op))
      members.push_back(&op);
  }

  // Members joined by a dataflow edge at equal depth share a region.
  llvm::EquivalenceClasses<Operation *> components;
  for (Operation *op : members) {
    components.insert(op);
    for (Value operand : topLevelOperands(op, body)) {
      Operation *producer = operand.getDefiningOp();
      if (producer && components.contains(producer) &&
          cut.depthOf.lookup(producer) == cut.depthOf.lookup(op))
        components.unionSets(producer, op);
    }
  }
  // One region per component, its ops in program order; regions in
  // canonical order.
  DenseMap<Operation *, unsigned> regionOfLeader;
  std::vector<ExportedRegion> regions;
  for (Operation *op : members) {
    Operation *leader = components.getLeaderValue(op);
    auto [it, inserted] = regionOfLeader.try_emplace(leader, regions.size());
    if (inserted)
      regions.emplace_back().depth = cut.depthOf.lookup(op);
    regions[it->second].ops.push_back(op);
  }
  llvm::stable_sort(
      regions, [&](const ExportedRegion &a, const ExportedRegion &b) {
        if (a.depth != b.depth)
          return a.depth < b.depth;
        return position.lookup(a.ops.front()) < position.lookup(b.ops.front());
      });

  for (auto [index, region] : llvm::enumerate(regions)) {
    for (Operation *op : region.ops)
      cut.regionOf[op] = index;
    region.representative = index;
  }
  for (auto [index, region] : llvm::enumerate(regions)) {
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
  return module;
}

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
    if (failed(simplify(*module)))
      return failure(); // The failing pass already emitted a diagnostic.
    region.textKey = kernelTextKey(*setup.backend, setup.target, *module);
    OwningOpRef<ModuleOp> normalized = module->clone();
    eraseOffsets(*normalized);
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

} // namespace mlir::enzyme::distributed
