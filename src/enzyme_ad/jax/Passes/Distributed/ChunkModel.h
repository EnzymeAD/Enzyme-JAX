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
#include <map>
#include <optional>

namespace mlir::enzyme::distributed::lns {

// What chunk runs cost a search, for its info log. A search keeps one and
// passes it to every estimate and ChunkPriceCache (ChunkPricing.h).
struct ChunkCounters {
  // CPU seconds of chunking beyond the simulation, in disjoint parts.
  struct Cpu {
    // Each event's carries and the bytes of its tile: the placement, the
    // carry lookups and the whole parts a miss reads.
    double carries = 0;
    // Reading and screening the stalls.
    double stalls = 0;
    // Planning runs, less its queries.
    double choice = 0;
    // Chunk price queries, units laid out again for them, and the whole
    // parts their pricer reads.
    double queries = 0;
    // The models with and without runs, their memory passes, and dropping
    // unrealized runs.
    double model = 0;
    // Judging finalists; 0 while no finalists are judged.
    double judge = 0;

    double total() const {
      return carries + stalls + choice + queries + model + judge;
    }
  } cpu;
  // Chunk price queries run, failed ones included; their CPU seconds are
  // cpu.queries.
  uint64_t queries = 0;
  // Chunk prices read from the cache by part key, at most once a rollout per
  // event and digit.
  uint64_t cacheHits = 0;
  // Kernel items, once a rollout per event and digit, that carried nothing
  // for want of a price: the query was refused or failed, now or in an
  // earlier rollout.
  uint64_t refusedUnpriced = 0;
  // Units whose plan was laid out again for their terms' chunk queries, and
  // the CPU seconds that took (also in cpu.queries).
  uint64_t unitLayouts = 0;
  double layoutSeconds = 0;
};

// The chunk-price study's counters, which check that chords taken as exact
// and chunk prices read on one rung hold up. A search keeps them only under
// its logging root, whose info log reports them (SearchChunks), so a search
// that doesn't log pays nothing for them.
struct ChunkStudy {
  // U: the distinct (kernel, chunk digit) pairs queried.
  uint64_t pairs = 0;
  // Pairs by how many chunk counts their digit allows.
  std::map<unsigned, uint64_t> legalCounts;
  // Queries whose chunk module the cost cache already held. A term kernel
  // cut at its collectives is priced piece by piece and counts as held only
  // when the cut as a whole is, so this undercounts them.
  uint64_t cachedModules = 0;
  // Each priced pair's chord width (chordWidth) where its whole has a
  // positive price, and how many are negative.
  llvm::SmallVector<double> widths;
  uint64_t negativeWidths = 0;
  // Unit terms' chunks the kind's base case refused at the largest count,
  // though it admitted the whole digit: those carries are dropped.
  uint64_t refusedAtCount = 0;
  // chunkedRollouts by the memory passes their models took.
  std::map<unsigned, uint64_t> memoryPasses;

  // Records one queried pair whose digit allows `counts` chunk counts, with
  // its width when it was priced.
  void addPair(unsigned counts, bool cached, bool refused,
               std::optional<double> width);
};

// rho: the largest eventMemoryFactor * bandwidth / memory bandwidth over the
// machine's links, the share of the memory channel one link's transfer takes.
double memoryRho(const Machine &machine);

struct ChunkModelOptions {
  // The most times the model is taken when the memory passes run.
  unsigned memoryPasses = 12;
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
// When memoryRho(machine) reaches `options.memoryRho`, the model is taken
// again in memory passes, up to `options.memoryPasses` takes in all. Each pass
// is paced by the memory shares of the one before: on each span of constant
// activity there, the running kernel and the moving transfers share memory as
// the rollout shares it (shareRates, water-filling), and each event's time is
// stretched by the inverse of its share, its mean share over its spans damped
// toward the share the pass before used (`memoryDamping`). The first take is
// paced by the floor alone; each later take by the shares.
//
// The passes are taken one at a time, so that two models can be stepped
// together (settleTogether).
class MemoryPasses {
public:
  MemoryPasses(const EventList &events, llvm::ArrayRef<ChunkRun> runs,
               ChunkPrices &prices, const Machine &machine,
               const ChunkModelOptions &options);

  // Whether another pass may be taken: the passes run on this machine and
  // fewer than `memoryPasses` takes were made.
  bool canAdvance() const;
  // Takes the next pass.
  void advance();
  // The takes made so far, the first the model with the floor alone.
  unsigned taken() const { return current.passTimes.size(); }
  // Whether take `pass` moved the time by less than `memorySettled` of the
  // take before it. Never at the first two takes, which are paced
  // differently.
  bool settledAt(unsigned pass) const;

  const ChunkModel &model() const { return current; }
  ChunkModel take() { return std::move(current); }

private:
  const EventList &list() const;

  const EventList *original;
  const Machine &machine;
  const ChunkModelOptions &options;
  ChunkModel current;
  bool running = false;
  llvm::SmallVector<double> floorBytes;
  llvm::SmallVector<bool> draws;
  Timeline timeline;
  llvm::SmallVector<double> share;
  llvm::SmallVector<ModelSpan> spans;
};

// One model alone (MemoryPasses), its passes stopping at the first that
// settles or at the limit.
ChunkModel chunkedModel(const EventList &events, llvm::ArrayRef<ChunkRun> runs,
                        ChunkPrices &prices, const Machine &machine,
                        const ChunkModelOptions &options);

// Steps `first` and `second` through their passes together, reusing the takes
// either already made, until the first pass past the second at which both
// settled, or until either may take no more. Returns the takes T_est reads
// both at. A difference of two models read at different passes would carry
// their unequal residues into the estimate.
unsigned settleTogether(MemoryPasses &first, MemoryPasses &second);

struct ChunkRolloutOptions {
  ChunkRunOptions runs;
  ChunkModelOptions model;
  // The stall screen's share of the simulated time (screenStalls); none
  // serves every stall found.
  std::optional<double> stallCoverage;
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
  // The stalls found, in event order, and what the screen made of them when
  // there was one.
  llvm::SmallVector<Stall> stalls;
  std::optional<ScreenedStalls> screen;
  // The runs proposed, and what happened at each stall served.
  RunPlan plan;
  // Per run of `plan`: dropped as unrealized, or kept in the record.
  llvm::SmallVector<bool> dropped, kept;
  // The models without runs and with the runs not dropped; none when no run
  // was proposed.
  std::optional<ChunkModel> without, with;
  // The takes both models are read at (settleTogether); `without` may hold
  // more.
  unsigned memoryPasses = 0;

  double withoutTime() const { return without->passTimes[memoryPasses - 1]; }
  double withTime() const { return with->passTimes[memoryPasses - 1]; }
};

// Proposes runs at the stalls of `simulated`, the feasible rollout of
// `events` (findStalls, then screenStalls under `options.stallCoverage`, then
// planRuns), and estimates the plan's time with them:
// - a run is dropped as unrealized when, in M(runs), its stalled operator
//   starts earlier by less than the stall's L (chainLatency) plus the run's
//   device overhead at the chord price ((k - 1) beta per kernel item, and its
//   splits and joins), beyond how much earlier the run's first item starts.
//   A merged run stays when one of its stalls passes. With any dropped,
//   M(runs) is taken again without them;
// - T_est = T_sim - (M(no runs) - M(runs)), and T_est >= T_sim keeps none.
// The two models' memory passes are taken in step (settleTogether). With no
// run proposed, neither model is taken. Adds its CPU to `counters`' parts, and
// its pass count to `study`, when given.
ChunkedRollout estimateChunks(const EventList &events,
                              const CostRecord &simulated,
                              const Machine &machine, ChunkPrices &prices,
                              const ChunkRolloutOptions &options,
                              ChunkCounters *counters = nullptr,
                              ChunkStudy *study = nullptr);

// Simulates `events` and estimates the plan with runs (estimateChunks); an
// infeasible list keeps its infeasible record. Fails, with an error from
// `emitError`, where rollout does.
FailureOr<ChunkedRollout>
chunkedRollout(const EventList &events, const Machine &machine,
               ChunkPrices &prices, const ChunkRolloutOptions &options,
               function_ref<InFlightDiagnostic()> emitError,
               ChunkCounters *counters = nullptr, ChunkStudy *study = nullptr);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKMODEL_H
