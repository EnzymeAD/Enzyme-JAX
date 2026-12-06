#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDSCORE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDSCORE_H

#include "src/enzyme_ad/jax/Passes/Distributed/ExportedDeviceClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

// The scorer's price of an exported per-device program: what
// distributed-score-exported-program reports as its time, and what
// distributed-schedule-exported-program compares orders by.
//
// The steps, on a prepared and diagnosed copy (prepareForScoring and
// diagnoseUnpriceable, ExportedRegions.h):
//  - splitDeviceClasses (ExportedDeviceClasses.h) gives each class of devices
//    that branch alike on partition_id its own program: one class of every
//    device unless the program branches on the device;
//  - each class's program is cut into regions (ExportedRegions.h), which are
//    priced, and each collective is decoded (HloCollectiveDecoding.h);
//  - the classes' regions and collectives are timed together on the search's
//    machine model, giving the overlap numbers: the makespan, the time
//    communication is hidden under compute, and the part of it that delays
//    compute (exposed). A collective shared by several classes starts once
//    the last of them issues it.
namespace mlir::enzyme::distributed {

// The scorer's options that change a region's price.
struct ScoringOptions {
  // Regions equal up to offsets share one price (priceRegions).
  bool normalizeOffsets = true;
  // The heavy tier's reference time per device, in seconds; 0 sets no tier.
  double referenceSeconds = 0;
  // The heavy tier's threshold as a share of the reference
  // (heavyTierThreshold).
  double heavyShare = 0.001;
};

// `setup` with the heavy tier `options` sets, as the scorer prices regions.
CostSetup scoringCostSetup(CostSetup setup, const ScoringOptions &options);

// A collective of the entry with its decoded price.
struct ScoredCollective {
  Operation *op;
  DecodedCommunication decoded;
  // Whether the devices of the entry's class take part in it. A collective
  // they don't take part in moves nothing for them.
  bool takesPart = true;
};

// A device class's program as priced: its regions, collectives and what
// pricing them found.
struct Score {
  CostSetup setup;
  unsigned devices;
  RegionCut cut;
  RegionPricingStats stats;
  std::vector<ScoredCollective> collectives;
  double compute = 0;
  std::optional<double> heavyThreshold;
  std::map<std::string, size_t> unknownOps;
  size_t skippedOps = 0;
};

// The rollout of a score's timeline. Times are nanoseconds.
//
// The serial time is the sum of the events' times alone, compute and
// communication, so that it bounds the makespan up to rounding. A
// collective's time alone is its planned price plus what the timeline adds
// to it, such as its traffic through the memory channel.
struct Overlap {
  double makespan = 0;
  // The kernel events' times alone, and the communication events'.
  double compute = 0;
  double communicationAlone = 0;
  // The kernel events' delay given to communication (SimResult::exposed).
  double exposed = 0;
  // The kernel events' delay given to waiting for other device classes to
  // issue the collectives they share; not communication, so in neither sum
  // above.
  double waiting = 0;
  // Per collective of the score, its events' times alone and exposure.
  std::vector<double> aloneByCollective;
  std::vector<double> exposedByCollective;
  // Per collective of the score, when the device issues it: when its first
  // step's supplier finishes (Timeline::firstSuppliers), else 0.
  std::vector<double> issueTimes;

  double serial() const { return compute + communicationAlone; }
};

// A program's score per device class. The scores and overlaps point into the
// classes' modules, so they live as long as the classes do.
struct ProgramScore {
  std::vector<DeviceClass> classes;
  std::vector<Score> scores;
  std::vector<Overlap> overlaps;

  // The class finishing last, whose makespan is the program's.
  size_t criticalClass() const;
  // In nanoseconds.
  double makespan() const { return overlaps[criticalClass()].makespan; }
};

// Prices and times each of `classes`, the device classes of a program on
// `setup`'s mesh of `devices` devices. `machine` is the timeline machine of
// that mesh. Fails with the backend's, the decoder's or the rollout's
// diagnostic; the rollout's is emitted at `errorAt`.
FailureOr<ProgramScore>
scoreDeviceClasses(std::vector<DeviceClass> classes, const CostSetup &setup,
                   unsigned devices, const ScoringOptions &options,
                   const lns::Machine &machine, Operation *errorAt);

// splitDeviceClasses on `entry`, a prepared and diagnosed entry of `module`,
// then scoreDeviceClasses.
FailureOr<ProgramScore> scoreProgram(ModuleOp module, func::FuncOp entry,
                                     const CostSetup &setup, unsigned devices,
                                     const ScoringOptions &options,
                                     const lns::Machine &machine,
                                     Operation *errorAt);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDSCORE_H
