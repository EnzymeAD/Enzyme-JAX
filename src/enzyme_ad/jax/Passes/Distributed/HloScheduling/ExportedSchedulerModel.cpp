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
#include "llvm/ADT/DenseSet.h"

#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_opcode.h"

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
    std::set<unsigned> axes;
    for (auto [chainIndex, step] : llvm::enumerate(decoded->steps)) {
      lns::Event event{0, std::nullopt,
                       lns::commEventOf(machine, step, chainIndex)};
      costs.latency[tag] += lns::aloneSeconds(machine, event);
      for (const StepAtom &atom : step.atoms)
        axes.insert(atom.axis);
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
                   ArrayRef<double> prices, const CostSetup &setup) {
  OwningOpRef<ModuleOp> copy = entry->getParentOfType<ModuleOp>().clone();
  auto copied = SymbolTable(*copy).lookup<func::FuncOp>(entry.getSymName());
  SmallVector<Operation *> ops = taggedOps(copied);
  DenseMap<Operation *, unsigned> tagOfOp;
  for (auto [tag, op] : llvm::enumerate(ops))
    tagOfOp[op] = tag;
  if (failed(writeBackOrder(ops, sequence)))
    return failure();
  RegionCut cut = cutRegions(copied);
  if (failed(priceRegions(cut, setup, /*normalizeOffsets=*/true)))
    return failure();

  std::vector<double> spread(ops.size(), 0);
  for (const ExportedRegion &region : cut.regions) {
    // Barriers the write-back added are members without a tag.
    SmallVector<unsigned> members;
    double total = 0;
    for (Operation *op : region.ops)
      if (auto it = tagOfOp.find(op); it != tagOfOp.end()) {
        members.push_back(it->second);
        total += prices[it->second];
      }
    for (unsigned tag : members)
      spread[tag] = total > 0 ? region.latency * prices[tag] / total
                              : region.latency / members.size();
  }
  return spread;
}

InstructionCosts instructionCosts(ArrayRef<xla::HloInstruction *> sequence,
                                  ArrayRef<double> prices,
                                  const CollectiveCosts &collectives) {
  InstructionCosts costs;
  DenseSet<unsigned> priced;
  for (const xla::HloInstruction *instruction : sequence) {
    std::optional<unsigned> tag = tagOf(instruction);
    if (!tag)
      continue;
    switch (instruction->opcode()) {
    case xla::HloOpcode::kAsyncStart:
      costs.latency[instruction] = collectives.latency[*tag];
      costs.axes[instruction] = collectives.axes[*tag];
      break;
    case xla::HloOpcode::kAsyncDone:
      costs.axes[instruction] = collectives.axes[*tag];
      break;
    case xla::HloOpcode::kTuple:
    case xla::HloOpcode::kGetTupleElement:
      break;
    default:
      if (priced.insert(*tag).second)
        costs.node[instruction] = prices[*tag];
    }
  }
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

FailureOr<SchedulerRun> runLatencyHidingScheduler(
    xla::HloModule &module, ArrayRef<xla::HloInstruction *> base,
    std::shared_ptr<const InstructionCosts> costs,
    std::vector<int64_t> axisLimits, std::optional<uint64_t> capacity,
    Operation *errorAt) {
  if (failed(setSchedule(module, base, errorAt)))
    return failure();
  xla::SchedulerConfig config;
  config.aggressive_scheduling_policies = true;
  auto estimator = std::make_shared<const ExportedLatencyEstimator>(costs);
  auto tracker = std::make_shared<ExportedAsyncTracker>(config, costs,
                                                        std::move(axisLimits));
  xla::AliasInfo aliasInfo;
  auto context = std::make_shared<const xla::SchedulingContext>(
      &module, estimator, tracker, &aliasInfo);
  const xla::HloComputation *entry = module.entry_computation();

  SchedulerRun run;
  xla::LatencyHidingScheduler::SchedulerStatistics before =
      xla::LatencyHidingScheduler::LatencyHidingStatistics(
          entry,
          std::vector<const xla::HloInstruction *>(base.begin(), base.end()),
          context);
  run.timeBefore = before.total_cycles;
  run.peakBefore = before.memory_pressure_peak;
  run.limitSource = "none";
  if (capacity) {
    assert(run.peakBefore >= 0 && "a memory peak is a byte count");
    bool overCapacity = uint64_t(run.peakBefore) > *capacity;
    run.memoryLimit = overCapacity ? uint64_t(run.peakBefore) : *capacity;
    run.limitSource = overCapacity ? "as-given peak" : "capacity";
    config.memory_limit = *run.memoryLimit;
  }

  auto core = std::make_shared<xla::DefaultSchedulerCore>(context, config);
  xla::LatencyHidingScheduler scheduler(context, core);
  if (absl::StatusOr<bool> changed = scheduler.Run(&module); !changed.ok())
    return errorAt->emitError() << "the latency-hiding scheduler failed: "
                                << std::string(changed.status().message());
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
