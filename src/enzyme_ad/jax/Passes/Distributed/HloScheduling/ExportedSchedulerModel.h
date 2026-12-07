#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_EXPORTEDSCHEDULERMODEL_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_EXPORTEDSCHEDULERMODEL_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedScore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/latency_hiding_scheduler.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

// The cost model XLA's latency-hiding scheduler sees for an exported program
// (HloRoundTrip.h), built on the scorer's own model so that the schedule is
// the one the scorer's timeline would favour.
//
//  - Time is in nanoseconds, given to the scheduler as cycles at 1000 per
//    microsecond.
//  - Each compute op costs its price on its representative instruction
//    (HloRoundTrip.h); its other instructions, plumbing, constants and async
//    starts and dones cost nothing.
//  - A collective's start-to-done latency is its chain's time alone on the
//    scorer's timeline (lns::aloneSeconds per step), and every other edge
//    has none, as the timeline has no latency between ops.
//  - Overlap is limited per physical axis: each axis is one scheduler
//    resource, held from start to done by every collective whose chain moves
//    bytes on it, with as many in flight at once as the scorer's timeline
//    allows on that axis (collectivesInFlightFromPhysicalMesh). A chain on
//    several axes holds them all, which is cruder than the timeline's
//    per-step links. XLA's per-kind resources are unused.
namespace mlir::enzyme::distributed {

// Per tagged op of the entry (HloRoundTrip.h's taggedOps), what its
// collective costs. Compute ops and leaves hold 0 and no axes.
struct CollectiveCosts {
  // Nanoseconds: the chain's time alone.
  std::vector<double> latency;
  // The physical axes the chain moves bytes on, rising.
  std::vector<llvm::SmallVector<unsigned>> axes;
};

// Decodes and prices each collective of `ops` on `setup`'s mesh, timed alone
// on `machine`, the scorer's timeline machine of that mesh. Fails with the
// decoder's error.
FailureOr<CollectiveCosts> priceCollectives(llvm::ArrayRef<Operation *> ops,
                                            const CostSetup &setup,
                                            const lns::Machine &machine);

// Per tagged op, its per-op price in nanoseconds (costOp on the mesh's
// device); 0 for collectives, constants and partition_id.
std::vector<double> perOpPrices(llvm::ArrayRef<Operation *> ops,
                                const CostSetup &setup);

// Per tag of `prices`, the op's share of its region's price in `cut`, a
// priced cut, split in proportion to the region's ops' per-op `prices`
// (evenly where those are all 0). `tagOfOp` gives the tag of each op of the
// cut that has one; a region whose price is the sum of its ops' prices keeps
// them. Collectives, constants and partition_id are in no region and keep 0.
std::vector<double>
spreadRegionPrices(const RegionCut &cut,
                   const llvm::DenseMap<Operation *, unsigned> &tagOfOp,
                   llvm::ArrayRef<double> prices);

// spreadRegionPrices on the cut of `entry` (a prepared entry) once it is
// ordered by `sequence`, its regions priced on the mesh's backend as the
// scorer prices them under `options`. Fails with the backend's diagnostic.
FailureOr<std::vector<double>>
spreadRegionPrices(func::FuncOp entry,
                   llvm::ArrayRef<xla::HloInstruction *> sequence,
                   llvm::ArrayRef<double> prices, const CostSetup &setup,
                   const ScoringOptions &options);

// The costs the scheduler reads, per instruction of the entry computation.
struct InstructionCosts {
  llvm::DenseMap<const xla::HloInstruction *, double> node;
  // Per async start.
  llvm::DenseMap<const xla::HloInstruction *, double> latency;
  // Per async start and done.
  llvm::DenseMap<const xla::HloInstruction *, llvm::SmallVector<unsigned>> axes;
};

// Spreads per-op `prices` and `collectives` over the entry instructions of
// `sequence`: each op's price on its representative instruction
// (representativeInstructions), each collective's latency on its start and
// its axes on its start and done.
InstructionCosts
instructionCosts(llvm::ArrayRef<xla::HloInstruction *> sequence,
                 llvm::ArrayRef<double> prices,
                 const CollectiveCosts &collectives);

class ExportedLatencyEstimator : public xla::LatencyEstimator {
public:
  explicit ExportedLatencyEstimator(
      std::shared_ptr<const InstructionCosts> costs)
      : costs(std::move(costs)) {}

  TimeCost GetLatencyBetween(const xla::HloGraphNode &from,
                             const xla::HloGraphNode &target) const override;
  TimeCost NodeCost(const xla::HloInstruction *instruction) const override;
  int CyclesPerMicrosecond() const override { return 1000; }

private:
  std::shared_ptr<const InstructionCosts> costs;
};

class ExportedAsyncTracker : public xla::AsyncTracker {
public:
  ExportedAsyncTracker(const xla::SchedulerConfig &config,
                       std::shared_ptr<const InstructionCosts> costs,
                       std::vector<int64_t> axisLimits);

  xla::ResourcesVector GetResourcesFromInstructionImpl(
      const xla::HloInstruction &hlo) const override;
  int64_t GetNumTargetDefinedResources() const override;
  int64_t GetNumAvailableResources(int64_t resourceType) const override;
  absl::string_view GetResourceName(int64_t resourceType) const override;

private:
  std::shared_ptr<const InstructionCosts> costs;
  std::vector<int64_t> axisLimits;
  std::vector<std::string> names;
};

// Per physical axis of `mesh`, how many collectives may be in flight on it.
std::vector<int64_t> axisOverlapLimits(PhysicalMeshOp mesh);

// The bytes of `module`'s entry parameters and result, as XLA:GPU's
// GetSchedulerMemoryLimit counts them: they are live throughout, and the
// scheduler's memory peak leaves the parameters out. Each result in
// `donatedResults` (indices into the entry's results) shares a buffer with the
// parameter it replaces and is counted once. The module's own input/output
// aliases are ignored; the caller supplies the donations
// (declaredDonations).
uint64_t
entryInputOutputBytes(const xla::HloModule &module,
                      const xla::HloCostAnalysis::ShapeSizeFunction &shapeSize,
                      llvm::ArrayRef<unsigned> donatedResults);

// What one run of the scheduler did to the entry computation.
struct SchedulerRun {
  std::vector<xla::HloInstruction *> sequence;
  // The scheduler's own estimate of the entry's time, in nanoseconds, and its
  // memory peak in bytes, on the base sequence and on the schedule.
  double timeBefore = 0;
  double timeAfter = 0;
  int64_t peakBefore = 0;
  int64_t peakAfter = 0;
  // entryInputOutputBytes of the module and its donated results.
  uint64_t inputOutputBytes = 0;
  // The memory limit used, and why: "capacity" (the capacity less
  // inputOutputBytes), "as-given peak" (the base sequence's peak, when above
  // that) or "none" (no capacity).
  std::optional<uint64_t> memoryLimit;
  std::string limitSource;

  bool exceedsMemoryLimit() const {
    return memoryLimit && uint64_t(peakAfter) > *memoryLimit;
  }
};

// Schedules `module`'s entry computation from `base` with the latency-hiding
// scheduler under `costs` and the per-axis `axisLimits`. When `capacity` is
// given, the memory limit is it less the entry's parameters and result
// (entryInputOutputBytes of `donatedResults`), raised to the base sequence's
// own peak. With `depthBasedMemoryReduction`, the scheduler, once over the
// limit, takes an op that adds no memory, else the deepest op, which tends to
// unlock the ops that free memory, rather than the op that adds the least
// (SchedulerConfig::depth_based_memory_pressure_reduction). It may still end
// above the limit. XLA failing is an internal error.
SchedulerRun runLatencyHidingScheduler(
    xla::HloModule &module, llvm::ArrayRef<xla::HloInstruction *> base,
    std::shared_ptr<const InstructionCosts> costs,
    std::vector<int64_t> axisLimits, std::optional<uint64_t> capacity,
    llvm::ArrayRef<unsigned> donatedResults, bool depthBasedMemoryReduction);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_EXPORTEDSCHEDULERMODEL_H
