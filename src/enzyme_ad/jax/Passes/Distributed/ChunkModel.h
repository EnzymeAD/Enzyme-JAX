#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKMODEL_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKMODEL_H

// A plan's time with chunk runs, estimated without simulating them: the
// rollout simulates the plan as it is, ChunkRuns.h proposes runs at its
// stalls, and the critical-path model (LnsRollout.h) of the plan with and
// without the runs gives their gain:
//
//   T_est = T_sim - (M(no runs) - M(runs)).
//
// The difference keeps the simulation's time for everything the runs don't
// change, so the estimate errs only by what the model misses and the runs
// change: memory contention outside a run's floor, chiefly, which the memory
// passes take up on machines whose links can fill the memory channel.

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::enzyme::distributed::lns {

// What chunk runs cost a search, for its info log. A search keeps one and
// passes it to every chunkedRollout and ChunkPriceCache (ChunkPricing.h).
struct ChunkCounters {
  // CPU seconds of chunkedRollout beyond its simulation: the stalls, the
  // planning (queries included) and the models.
  double cpuSeconds = 0;
  // Chunk price queries run, failed ones included, and their CPU seconds.
  uint64_t queries = 0;
  double querySeconds = 0;
  // Chunk prices read from the cache by part key, at most once a rollout per
  // event and digit.
  uint64_t cacheHits = 0;
  // Kernel items, once a rollout per event and digit, that carried nothing
  // for want of a price: the query was refused or failed, now or in an
  // earlier rollout, or the budget had run out.
  uint64_t refusedUnpriced = 0;
};

// rho: the largest eventMemoryFactor * bandwidth / memory bandwidth over the
// machine's links, the share of the memory channel one link's transfer takes.
double memoryRho(const Machine &machine);

struct ChunkModelOptions {
  // The most times the model is taken when the memory passes run.
  unsigned memoryPasses = 5;
  // The least rho at which they run.
  double memoryRho = 0.15;
  // The fraction of a pass's own memory shares mixed with the shares of the
  // pass before it. At 1 the shares can alternate between two values from
  // pass to pass without settling.
  double memoryDamping = 0.75;
  // The passes stop once one moves the model's time by less than this
  // fraction of the time before it.
  double memorySettled = 0.001;
};

// One chunkedModel.
struct ChunkModel {
  // `events` with the runs' items replaced by their chunks (expand); none
  // when there are no runs, so the model timed `events` themselves.
  std::optional<ExpandedList> expanded;
  // The last pass's record, over the list timed.
  ModelRecord record;
  // Each pass's time, the first the model with the floor alone.
  llvm::SmallVector<double> passTimes;
};

// M: criticalPathModel of `events` with each run's items replaced by their
// chunks, each kernel chunk of a run held to the memory floor while the runs'
// chunk transfers move (ModelPace::floorBytes: B / k of its kernel's bytes,
// at most what memory carries in the chunk's price).
//
// When memoryRho(machine) reaches `options.memoryRho`, the model is taken up
// to `options.memoryPasses` times, stopping once a pass moves its time by less
// than `options.memorySettled`. Each pass after the first is paced by the
// memory shares of the one before: on each span of constant activity there,
// the running kernel and the moving transfers share memory as the rollout
// shares it (shareRates, water-filling), and each event's time is stretched
// by the inverse of its share, its mean share over its spans damped toward
// the share the pass before used (`memoryDamping`). Those passes replace the
// floor.
ChunkModel chunkedModel(const EventList &events, llvm::ArrayRef<ChunkRun> runs,
                        ChunkPrices &prices, const Machine &machine,
                        const ChunkModelOptions &options);

struct ChunkRolloutOptions {
  ChunkRunOptions runs;
  ChunkModelOptions model;
  // Per event, its section (planRuns); empty puts every event in one.
  llvm::ArrayRef<unsigned> sections;
  // The bytes held at each event's point, for the memory-held check.
  HeldMemory memory;
  unsigned momentsPerActivity = kDefaultMomentsPerActivity;
};

// One chunkedRollout, with what led to its record.
struct ChunkedRollout {
  // As rollout's, with `runs` the runs kept, `time` T_est with them and
  // `plainTime` T_sim. With no run kept, `time` is T_sim.
  CostRecord record;
  // The runs proposed, and what happened at each stall.
  RunPlan plan;
  // Per run of `plan`: dropped as unrealized, or kept in the record.
  llvm::SmallVector<bool> dropped, kept;
  // The models without runs and with the runs not dropped; none when no run
  // was proposed.
  std::optional<ChunkModel> without, with;
};

// Simulates `events`, proposes runs at the stalls (findStalls, planRuns) and
// estimates the plan's time with them:
// - a run is dropped as unrealized when, in M(runs), its stalled operator
//   starts earlier by less than the stall's L (chainLatency) plus the run's
//   device overhead at the chord price ((k - 1) beta per kernel item, and its
//   splits and joins), beyond how much earlier the run's first item starts.
//   A merged run stays when one of its stalls passes. With any dropped,
//   M(runs) is taken again without them;
// - T_est = T_sim - (M(no runs) - M(runs)), and T_est >= T_sim keeps none.
// Fails, with an error from `emitError`, where rollout does. Adds its CPU
// past the simulation to `counters`, when given.
FailureOr<ChunkedRollout>
chunkedRollout(const EventList &events, const Machine &machine,
               ChunkPrices &prices, const ChunkRolloutOptions &options,
               function_ref<InFlightDiagnostic()> emitError,
               ChunkCounters *counters = nullptr);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKMODEL_H
