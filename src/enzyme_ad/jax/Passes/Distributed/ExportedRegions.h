#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDREGIONS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDREGIONS_H

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

// The compute of an exported per-device program, cut into regions that a
// CostBackend prices as kernels.
//
// The cut
// -------
// Regions follow the program's own op order. A region is a maximal run of
// compute ops between two cut points, which are
//  - each collective, where the program issues it, and
//  - each collective's first receive: the first op after it, compute or
//    collective, that reads one of its results.
// So the compute between a collective and its first receive falls in regions
// of its own, which the timeline may run while the collective is in flight.
// The region that waits for the collective is the one its first receive
// starts or, when that receive is another collective, the first region after
// that collective. Every edge runs forward in program order, so contracting
// regions leaves a DAG.
// Constants are not members: each region clones the ones it reads.
// stablehlo.partition_id is not a member either: its value is a region input,
// placed last, as HoistKernelPartitionId hoists it out of a kernel. (After
// the scoring pass's CSE there is one partition_id; before it, each is an
// input.)
//
// Pricing
// -------
// Each region becomes a module holding one func.func @kernel, as
// buildKernelBodyModule builds a kernel's: values from outside are arguments
// and values read outside are results. An argument that an update of the
// region overwrites in place, judged on the whole entry (updatesInPlace), is
// marked kOverwritableAttrName (ComputeCost.h), so the update is priced in
// place. The module is simplified, keyed by kernelTextKey and priced by
// annotateAndCache. Regions are deduplicated by one of two keys:
//  - the text key, exact;
//  - the offset-normalized key: the text key of a copy whose slice starts and
//    limits, pad edge paddings and constant values are set to fixed values,
//    types kept. Regions equal under it take their price from the first of
//    them, the representative. Stacked layers that slice and pad their own
//    index of a stacked weight share it.
namespace mlir::enzyme::distributed {

// The per-op classes a region's compute is broken down by in reports.
enum class ComputeClass {
  Dot,
  Convolution,
  Fft,
  Elementwise,
  Reduce,
  Movement,
  GatherScatter,
  Other,
  Unknown,
};

const char *toString(ComputeClass computeClass);

// The roofline's view of one class of a region's ops, with the backend's
// latency for them.
struct ClassCost {
  // Nanoseconds: the backend's latency of the class's ops.
  double latency = 0;
  size_t ops = 0;
  double flops = 0;
  double bytes = 0;
};

struct ExportedRegion {
  // The member ops in program order.
  llvm::SmallVector<Operation *> ops;
  // Values read from outside the region (partition_id last), and values the
  // region defines that are read outside it, in program order.
  llvm::SmallVector<Value> inputs;
  llvm::SmallVector<Value> outputs;
  // Per-device bytes of the inputs and outputs.
  double bytesIn = 0;
  double bytesOut = 0;
  std::string textKey;
  std::string normalizedKey;
  // Nanoseconds: the backend's latency of the region's module, or of its
  // representative's.
  double latency = 0;
  // The region whose module was priced for this one: itself, or the first
  // region with the same pricing key.
  unsigned representative = 0;
  // The number of regions sharing its pricing key.
  unsigned multiplicity = 1;
  // The backend's latency by class, the representative's.
  std::map<ComputeClass, ClassCost> classes;
};

// The regions of `entry` in program order, and where its collectives sit
// among them.
struct RegionCut {
  std::vector<ExportedRegion> regions;
  llvm::DenseMap<Operation *, unsigned> regionOf;
  // Per collective, the number of regions the program starts before it: it
  // is issued once region `regionsBefore - 1` has run.
  llvm::DenseMap<Operation *, unsigned> regionsBefore;
  // Per received collective, the region that waits for it (see the cut
  // above). The collective is in flight until then. It may equal
  // regions.size() when no compute follows a collective receiver. A
  // collective that only the return reads, or nothing, has no entry.
  llvm::DenseMap<Operation *, unsigned> firstReceive;
};

// Whether `op` is a boundary of the cut rather than a member: a collective
// (isHloCommunication).
bool isRegionBoundary(Operation *op);

// Cuts `entry`, a function of one block whose calls are inlined, into its
// regions.
RegionCut cutRegions(func::FuncOp entry);

// Walks `cut`'s regions and `collectives` (the entry's, in program order) in
// the order the device issues them: the collectives issued before any
// region, then each region followed by the collectives issued after it. The
// scorer's timeline and the exported graph both place their nodes this way,
// each numbering its own.
// - addRegion(region, reads) gets the nodes producing the region's inputs and
//   those of the collectives it first receives (RegionCut::firstReceive), and
//   returns the region's node, which its outputs' readers read.
// - addCollective(collective, reads, issuedAfter) gets the nodes producing its
//   operands and the node of the region the program issues it after (none
//   before the first region), and returns the nodes its results' readers
//   read.
// `reads` rise without repeats. Arguments, constants and partition_id have no
// node.
void walkIssueOrder(const RegionCut &cut,
                    llvm::ArrayRef<Operation *> collectives,
                    llvm::function_ref<unsigned(unsigned region,
                                                llvm::ArrayRef<unsigned> reads)>
                        addRegion,
                    llvm::function_ref<llvm::SmallVector<unsigned>(
                        unsigned collective, llvm::ArrayRef<unsigned> reads,
                        std::optional<unsigned> issuedAfter)>
                        addCollective);

// The @kernel module of `region`, built in `context`, with the symbols its ops
// name (copyReferencedSymbols). The caller owns it.
OwningOpRef<ModuleOp> buildRegionModule(const ExportedRegion &region,
                                        MLIRContext *context);

// What pricing the regions did.
struct RegionPricingStats {
  size_t uniqueText = 0;
  size_t uniqueNormalized = 0;
  // Backend annotate calls: the pricing keys not already in the CostCache.
  size_t invocations = 0;
  // Regions priced without a call of their own: through a representative or
  // the CostCache's text level.
  size_t cacheHits = 0;
};

// Builds, simplifies and prices every region of `cut` on `setup`, setting
// each region's keys, latency, representative, multiplicity and classes.
// With `normalizeOffsets` regions share prices by the normalized key, the
// text key of the module the backend normalized for pricing
// (CostBackend::normalizeForPricing), else by the text key. Fails with the
// backend's or simplifier's diagnostic.
FailureOr<RegionPricingStats>
priceRegions(RegionCut &cut, const CostSetup &setup, bool normalizeOffsets);

// The heavy tier's reference: the roofline time, in nanoseconds, of every
// top-level compute op of `entry` on `device`, at whatever shapes it has. On a
// workload's unsharded program over the device count, it is the same for
// every partitioner and plan of the workload.
double rooflineNanoseconds(func::FuncOp entry, const DeviceCostParams &device);

// The heavy tier's threshold: `share` of `referenceNanoseconds`, the reference
// time per device. Every caller tiering against one workload computes it here,
// so they tier alike.
double heavyTierThreshold(double referenceNanoseconds, double share);

// Whether `region` is big-ticket at `threshold`: its latency times the number
// of regions sharing its price reaches it. Counting identical regions together
// keeps a program cut into many small repeated regions from leaving most of
// its time below the threshold.
bool isBigTicket(const ExportedRegion &region, double threshold);

// Scoring and scheduling an exported program both start by preparing it, so
// they read the same ops:
//  - makeScoringEntryPublic makes `entry` the one public function of
//    `module`;
//  - addScoringPreparationPasses adds the passes that inline every call into
//    it, unroll each stablehlo.while of a constant trip count other than a
//    checkpoint segment loop, and simplify the module as a kernel module is
//    simplified (CSE, then canonicalization with region simplification off).
// prepareForScoring does both on `copy`, a module no pass is running on.
// A pass that prepares a module adds addScoringPreparationDialects to its
// dependent dialects, as a nested pipeline can't load dialects while it runs.
void makeScoringEntryPublic(ModuleOp module, func::FuncOp entry);
void addScoringPreparationPasses(OpPassManager &pipeline);
void addScoringPreparationDialects(DialectRegistry &registry);
LogicalResult prepareForScoring(ModuleOp copy, func::FuncOp entry);

// Emits an error at each op of `entry`, a prepared entry, that scoring can't
// price (loops preparation left rolled, branches, calls left after inlining,
// non-static shapes), and fails if there is one. Collective kinds are left to
// the decoder. With `devices`, a stablehlo.case on partition_id that takes a
// known branch on each of that many devices is priced per device class
// (ExportedDeviceClasses.h); without it, every branch is an error.
LogicalResult diagnoseUnpriceable(func::FuncOp entry,
                                  std::optional<unsigned> devices);

// The function of `module` that scoring reads: `name` when given, else
// @main_per_device when the module has one (our export), else @main. Emits an
// error and fails when it is missing.
FailureOr<func::FuncOp> findScoringEntry(ModuleOp module, StringRef name);

// Per result of `entry`, the argument donated to it: the one whose
// tf.aliasing_output names it (getDonatedArguments), when the two have one
// type. XLA aliases only buffers of one shape, so a pair whose types differ
// is two buffers. Fails, with an error emitted, on a malformed attribute,
// which comes from the partitioner.
FailureOr<SmallVector<std::optional<unsigned>>>
declaredDonations(func::FuncOp entry);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDREGIONS_H
