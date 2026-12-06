#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/ExportedSchedulerModel.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/HloRoundTrip.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"

#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/ErrorHandling.h"

#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"

#include <cmath>
#include <limits>
#include <set>

namespace mlir::enzyme::distributed {

namespace {

// The most collectives in flight on an axis whose mesh sets no limit.
constexpr int64_t kUnlimited = std::numeric_limits<int32_t>::max();

} // namespace

FailureOr<CollectiveCosts> priceCollectives(ArrayRef<Operation *> ops,
                                            const CostSetup &setup,
                                            const lns::Machine &machine) {
  CollectiveCosts costs;
  costs.latency.assign(ops.size(), 0);
  costs.axes.resize(ops.size());
  MeshCostParams params = meshCostParamsFromPhysicalMesh(setup.mesh);
  for (auto [tag, op] : llvm::enumerate(ops)) {
    if (!isHloCommunication(op))
      continue;
    FailureOr<DecodedCommunication> decoded =
        decodeHloCommunication(op, setup.mesh, params);
    if (failed(decoded))
      return failure();
    // The axes the timeline loads: those a step moves bytes on.
    std::set<unsigned> axes;
    for (auto [chainIndex, step] : llvm::enumerate(decoded->steps)) {
      lns::CommEvent comm =
          lns::commEventOf(machine, step, chainIndex, decoded->irregular);
      for (auto [axis, volume] : llvm::enumerate(comm.volume))
        if (volume != 0)
          axes.insert(axis);
      lns::Event event{0, std::nullopt, std::move(comm)};
      costs.latency[tag] += lns::aloneSeconds(machine, event);
    }
    costs.axes[tag].assign(axes.begin(), axes.end());
  }
  return costs;
}

std::vector<double> perOpPrices(ArrayRef<Operation *> ops,
                                const CostSetup &setup) {
  std::vector<double> prices(ops.size(), 0);
  for (auto [tag, op] : llvm::enumerate(ops)) {
    if (isHloCommunication(op) || isProgramLeaf(op))
      continue;
    if (std::optional<OpCost> cost = costOp(op))
      prices[tag] = cost->time(setup.target.device);
  }
  return prices;
}

FailureOr<std::vector<double>>
spreadRegionPrices(func::FuncOp entry, ArrayRef<xla::HloInstruction *> sequence,
                   ArrayRef<double> prices, const CostSetup &setup,
                   const ScoringOptions &options) {
  // The order is written back on a copy, cut into the regions the scorer
  // would read and priced as the scorer prices them.
  OwningOpRef<ModuleOp> copy = entry->getParentOfType<ModuleOp>().clone();
  auto copied = SymbolTable(*copy).lookup<func::FuncOp>(entry.getSymName());
  SmallVector<Operation *> ops = taggedOps(copied);
  DenseMap<Operation *, unsigned> tagOfOp;
  for (auto [tag, op] : llvm::enumerate(ops))
    tagOfOp[op] = tag;
  writeBackOrder(ops, sequence);
  RegionCut cut = cutRegions(copied);
  if (failed(priceRegions(cut, scoringCostSetup(setup, options),
                          options.normalizeOffsets)))
    return failure();
  return spreadRegionPrices(cut, tagOfOp, prices);
}

std::vector<double>
spreadRegionPrices(const RegionCut &cut,
                   const DenseMap<Operation *, unsigned> &tagOfOp,
                   ArrayRef<double> prices) {
  std::vector<double> spread(prices.size(), 0);
  for (const ExportedRegion &region : cut.regions) {
    // Barriers the write-back added are members without a tag.
    SmallVector<unsigned> members;
    double total = 0;
    for (Operation *op : region.ops)
      if (auto it = tagOfOp.find(op); it != tagOfOp.end()) {
        members.push_back(it->second);
        total += prices[it->second];
      }
    // A region priced at the sum of its ops' prices, as on a backend that
    // prices per op, keeps those prices exactly: spreading would only round
    // them, and a rounded price can break the scheduler's ties differently.
    bool unchanged = std::abs(region.latency - total) <= 1e-12 * total;
    for (unsigned tag : members)
      spread[tag] = unchanged   ? prices[tag]
                    : total > 0 ? region.latency * prices[tag] / total
                                : region.latency / members.size();
  }
  return spread;
}

InstructionCosts instructionCosts(ArrayRef<xla::HloInstruction *> sequence,
                                  ArrayRef<double> prices,
                                  const CollectiveCosts &collectives) {
  InstructionCosts costs;
  for (const xla::HloInstruction *instruction : sequence) {
    std::optional<unsigned> tag = tagOf(instruction);
    if (!tag)
      continue;
    if (instruction->opcode() == xla::HloOpcode::kAsyncStart)
      costs.latency[instruction] = collectives.latency[*tag];
    if (instruction->opcode() == xla::HloOpcode::kAsyncStart ||
        instruction->opcode() == xla::HloOpcode::kAsyncDone)
      costs.axes[instruction] = collectives.axes[*tag];
  }
  for (auto [tag, index] :
       llvm::enumerate(representativeInstructions(prices.size(), sequence)))
    if (index && sequence[*index]->opcode() != xla::HloOpcode::kAsyncStart &&
        !isPlumbing(sequence[*index]))
      costs.node[sequence[*index]] = prices[tag];
  return costs;
}

xla::LatencyEstimator::TimeCost ExportedLatencyEstimator::GetLatencyBetween(
    const xla::HloGraphNode &from, const xla::HloGraphNode &target) const {
  if (!IsAsyncPair(from, target))
    return 0;
  return costs->latency.lookup(&from.GetInstr());
}

xla::LatencyEstimator::TimeCost ExportedLatencyEstimator::NodeCost(
    const xla::HloInstruction *instruction) const {
  return costs->node.lookup(instruction);
}

ExportedAsyncTracker::ExportedAsyncTracker(
    const xla::SchedulerConfig &config,
    std::shared_ptr<const InstructionCosts> costs,
    std::vector<int64_t> axisLimits)
    : xla::AsyncTracker(config), costs(std::move(costs)),
      axisLimits(std::move(axisLimits)) {
  assert(!config.top_down_scheduling &&
         "resource usage is written for bottom-up scheduling");
  for (size_t axis = 0; axis < this->axisLimits.size(); ++axis)
    names.push_back("axis" + std::to_string(axis));
}

xla::ResourcesVector ExportedAsyncTracker::GetResourcesFromInstructionImpl(
    const xla::HloInstruction &hlo) const {
  bool start = hlo.opcode() == xla::HloOpcode::kAsyncStart;
  if (!start && hlo.opcode() != xla::HloOpcode::kAsyncDone)
    return xla::AsyncTracker::GetResourcesFromInstructionImpl(hlo);
  // Bottom up, the done takes the axes and the start gives them back.
  xla::ResourceUsageType usage = start
                                     ? xla::ResourceUsageType::kResourceRelease
                                     : xla::ResourceUsageType::kResourceOccupy;
  xla::ResourcesVector resources;
  for (unsigned axis : costs->axes.lookup(&hlo))
    resources.push_back({GetTargetDefinedResourceTypeBegin() + axis, usage});
  return resources;
}

int64_t ExportedAsyncTracker::GetNumTargetDefinedResources() const {
  return axisLimits.size();
}

int64_t
ExportedAsyncTracker::GetNumAvailableResources(int64_t resourceType) const {
  int64_t axis = resourceType - GetTargetDefinedResourceTypeBegin();
  if (axis < 0)
    return xla::AsyncTracker::GetNumAvailableResources(resourceType);
  return axisLimits[axis];
}

absl::string_view
ExportedAsyncTracker::GetResourceName(int64_t resourceType) const {
  int64_t axis = resourceType - GetTargetDefinedResourceTypeBegin();
  if (axis < 0)
    return xla::AsyncTracker::GetResourceName(resourceType);
  return names[axis];
}

std::vector<int64_t> axisOverlapLimits(PhysicalMeshOp mesh) {
  // The scorer's timeline's own limits, its default included when the mesh
  // sets none (collectivesInFlightFromPhysicalMesh).
  std::vector<int64_t> limits;
  for (std::optional<unsigned> count :
       collectivesInFlightFromPhysicalMesh(mesh))
    limits.push_back(count ? int64_t(*count) : kUnlimited);
  return limits;
}

uint64_t
entryInputOutputBytes(const xla::HloModule &module,
                      const xla::HloCostAnalysis::ShapeSizeFunction &shapeSize,
                      ArrayRef<unsigned> donatedResults) {
  auto bytesOf = [&](const xla::Shape &shape) {
    uint64_t bytes = 0;
    xla::ShapeUtil::ForEachSubshape(
        shape, [&](const xla::Shape &subshape, const xla::ShapeIndex &) {
          bytes += shapeSize(subshape);
        });
    return bytes;
  };
  const xla::Shape &result = module.result_shape();
  uint64_t bytes = bytesOf(result);
  for (const xla::HloInstruction *parameter :
       module.entry_computation()->parameter_instructions())
    bytes += bytesOf(parameter->shape());
  // The exporter returns a single result untupled.
  for (unsigned index : donatedResults)
    bytes -= bytesOf(result.IsTuple() ? result.tuple_shapes(index) : result);
  return bytes;
}

SchedulerRun runLatencyHidingScheduler(
    xla::HloModule &module, ArrayRef<xla::HloInstruction *> base,
    std::shared_ptr<const InstructionCosts> costs,
    std::vector<int64_t> axisLimits, std::optional<uint64_t> capacity,
    ArrayRef<unsigned> donatedResults, bool depthBasedMemoryReduction) {
  setSchedule(module, base);
  // XLA:GPU's aggressive scheduling policies, all else at XLA's defaults but
  // the depth-based memory pressure reduction, for every program.
  xla::SchedulerConfig config;
  config.aggressive_scheduling_policies = true;
  config.depth_based_memory_pressure_reduction = depthBasedMemoryReduction;
  auto estimator = std::make_shared<const ExportedLatencyEstimator>(costs);
  auto tracker = std::make_shared<ExportedAsyncTracker>(config, costs,
                                                        std::move(axisLimits));
  xla::AliasInfo aliasInfo;
  auto context = std::make_shared<const xla::SchedulingContext>(
      &module, estimator, tracker, &aliasInfo);
  const xla::HloComputation *entry = module.entry_computation();

  // LatencyHidingStatistics times the sequence it is given but measures the
  // memory peak of the module's current schedule, so each call below runs
  // while the module's schedule is the sequence it is given: the base, set
  // above, and the scheduler's result.
  SchedulerRun run;
  xla::LatencyHidingScheduler::SchedulerStatistics before =
      xla::LatencyHidingScheduler::LatencyHidingStatistics(
          entry,
          std::vector<const xla::HloInstruction *>(base.begin(), base.end()),
          context);
  run.timeBefore = before.total_cycles;
  run.peakBefore = before.memory_pressure_peak;
  run.inputOutputBytes = entryInputOutputBytes(
      module, context->GetShapeSizeBytes(), donatedResults);
  run.limitSource = "none";
  if (capacity) {
    // The scheduler's peak leaves out the entry's parameters, so the limit
    // leaves them out of the capacity too, and its result as XLA:GPU's
    // GetSchedulerMemoryLimit does.
    uint64_t base =
        *capacity > run.inputOutputBytes ? *capacity - run.inputOutputBytes : 0;
    assert(run.peakBefore >= 0 && "a memory peak is a byte count");
    bool overBase = uint64_t(run.peakBefore) > base;
    run.memoryLimit = overBase ? uint64_t(run.peakBefore) : base;
    run.limitSource = overBase ? "as-given peak" : "capacity";
    config.memory_limit = *run.memoryLimit;
  }

  auto core = std::make_shared<xla::DefaultSchedulerCore>(context, config);
  xla::LatencyHidingScheduler scheduler(context, core);
  if (absl::StatusOr<bool> changed = scheduler.Run(&module); !changed.ok())
    llvm::report_fatal_error(
        llvm::Twine("the latency-hiding scheduler failed: ") +
        std::string(changed.status().message()));
  const std::vector<xla::HloInstruction *> &scheduled =
      module.schedule().sequence(entry).instructions();
  run.sequence = scheduled;
  xla::LatencyHidingScheduler::SchedulerStatistics after =
      xla::LatencyHidingScheduler::LatencyHidingStatistics(
          entry,
          std::vector<const xla::HloInstruction *>(scheduled.begin(),
                                                   scheduled.end()),
          context);
  run.timeAfter = after.total_cycles;
  run.peakAfter = after.memory_pressure_peak;
  return run;
}

} // namespace mlir::enzyme::distributed
