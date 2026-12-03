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
#include <functional>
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
    // Judging runs (judge): pruning, the expanded rollouts and the
    // proposals of later rounds.
    double judge = 0;
    // Crediting stalls (creditedRollout): the stalls, their credits and the
    // two models.
    double credit = 0;
    // The stall survey only the info log reports (ServedStalls), and the
    // credits' logged parts, kept out of the total so that it compares with
    // an unlogged search's.
    double logging = 0;
    // Under chunk-refine=check, the estimates of the plans credited mode
    // would skip, kept out of the total so that it compares with credited
    // mode's.
    double check = 0;

    double total() const {
      return carries + stalls + choice + queries + model + judge + credit;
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
  // Stalls not served because no run there could gain more than it costs
  // (screenStalls' Insignificant).
  uint64_t insignificantStalls = 0;
  // Under chunk-refine=credited or check: the plans credited, those whose
  // credited time would beat the best estimated plan's and so were
  // estimated, and the rest. Under credited, the served-stall survey,
  // chunk-estimate=check's gaps and the query counts cover the plans
  // estimated only; under check they cover every plan.
  struct Refine {
    uint64_t plans = 0;
    uint64_t triggered = 0;
    uint64_t skipped = 0;
  } refine;
  // What the credit logs report (lns.chunks.credit), kept only under
  // logging with chunk-refine=credited or check.
  struct CreditLog {
    // Declared so that std::optional can build it within ChunkCounters.
    CreditLog() {}
    // Per plan credited and estimated: T_opt, T_est, whether the reader cap
    // took part of a credit, and the memory-share variant of T_opt
    // (CreditedRollout::memoryTime).
    struct Plan {
      double creditedTime;
      double estimate;
      bool readerCapped;
      std::optional<double> memoryTime;
    };
    llvm::SmallVector<Plan, 0> plans;
    // Under chunk-refine=check, the skipped plans whose estimate beat the
    // best refined plan's at the same overflow when they were met, with the
    // largest and summed relative gaps by which they beat it, and the least
    // estimate of a skipped plan.
    uint64_t skippedBetter = 0;
    double largestSkippedGap = 0;
    double summedSkippedGap = 0;
    std::optional<double> bestSkippedEstimate;
    // Summed over the plans credited (CreditedRollout, CreditCounters).
    uint64_t heldChains = 0;
    double heldLoss = 0;
    uint64_t readerCapReaders = 0;
    double readerCapLoss = 0;
    uint64_t unlinkedStops = 0;
    double unlinkedWork = 0;
    uint64_t sharedPairs = 0;
    double sharedCredit = 0;
    double heldStallSeconds = 0;
    // The machine's memoryRho, and the least rho at which memory passes run
    // (ChunkModelOptions::memoryRho).
    double rho = 0;
    double memoryRho = 0;
  };
  std::optional<CreditLog> creditLog;
  // Runs left out of finalists' judging because they can't be written (an
  // op another call instance's run writes, or an item that names no digit
  // of its op's output).
  uint64_t unwritableRuns = 0;
  // Under chunk-estimate=check, per estimate judged: (T_est - T) / T with T
  // the first round's simulated time, when a round ran, and with T the
  // judged time.
  llvm::SmallVector<double> firstRoundGaps, judgedGaps;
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
  // serves every significant stall found.
  std::optional<double> stallCoverage;
  // Per event, its section (planRuns); empty puts every event in one.
  llvm::ArrayRef<unsigned> sections;
  // The bytes held at each event's point, for the memory-held check.
  HeldMemory memory;
  // Whether judge reads its fastest round's largest stall
  // (JudgedRuns::largestStall), which only logs report.
  bool largestStall = false;
  unsigned momentsPerActivity = kDefaultMomentsPerActivity;
};

// One chunkedRollout, with what led to its record.
struct ChunkedRollout {
  // As rollout's, with `runs` the runs kept, `time` T_est with them and
  // `plainTime` T_sim. With no run kept, `time` is T_sim.
  CostRecord record;
  // The stalls found, in event order, and what the screen made of them.
  llvm::SmallVector<Stall> stalls;
  ScreenedStalls screen;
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
// `events` (findStalls, then screenStalls, with `options.stallCoverage` when
// set, then planRuns), and estimates the plan's time with them:
// - a run is dropped as unrealized when, in M(runs), its stalled operator
//   starts earlier by less than the stall's L (chainLatency) plus the run's
//   device overhead at the chord price ((k - 1) beta per kernel item, and its
//   charged splits and joins), beyond how much earlier the run's first item
//   starts.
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

// T_opt, with the credits and the two models it was read from.
struct CreditedRollout {
  // T_opt: T_sim less what the credits save the plain model, never above
  // T_sim.
  double time = 0;
  // The credits of every stall of the rollout (stallCredits).
  StallCredits credits;
  // M_0 and M_credit, the plain model without and with the credits; none
  // when no chain has a credit, so no model was taken.
  std::optional<double> plainModel, creditedModel;

  // What only the logs read, taken under `detailed`:
  // - the credit the leads didn't save, in two parts. The held part, with
  //   the chains it touched: the reader started less than the credit before
  //   the chain's end, as the kernel before it, another input (fan-in) or
  //   M_0's timing differing from the rollout's held it. The reader cap's,
  //   with the readers it touched: a reader ends no earlier than its
  //   inputs, so its leads save at most its own time;
  // - T_opt with each credit scaled by max(0, 1 - rho) (memoryRho): a
  //   kernel overlapping a transfer that takes rho of the memory channel
  //   runs at most at 1 - rho of its pace where memory bounds it. Kept out
  //   of every ranking;
  // - the summed E of the stalls whose last input is a held chain, which
  //   no credit serves.
  unsigned heldChains = 0;
  double heldLoss = 0;
  unsigned readerCapReaders = 0;
  double readerCapLoss = 0;
  std::optional<double> memoryTime;
  double heldStallSeconds = 0;
};

// T_opt of `simulated`, the plain, feasible rollout of `events`: what the
// plan could take with chunk runs, from the stalls' credits (stallCredits)
// instead of planned runs.
//
// In M_credit, the plain critical-path model, each credited chain's reader
// (the stalled operator) may start up to the credit before the chain
// finishes, never before its other inputs or the kernel before it
// (ModelPace::leads); for fan-in, each chain leads its own input. The chain
// keeps its whole time on its links, as a run's chunks do. So the credits
// pass through the plan's dependences: a credit off the critical path saves
// nothing, two chains into one operator save only what the later allows, and
// collectives queued behind a credited chain on its links don't move.
//
// Where T_opt is optimistic:
// - a lead hiding the suffix's work assumes the reader can start on partial
//   data, as its chunks do;
// - a kernel on the sides of two credited chains hides work for both, by up
//   to the credits' sharedCredit;
// - the models take no memory passes (creditedRollout's body).
// Where it is pessimistic: a reader ends no earlier than its input, so a
// lead saves at most the reader's own time, and a prefix credit, which in a
// run moves the chain itself earlier, moves only its reader.
//
// T_opt = T_sim - (M_0 - M_credit), at most T_sim. With no credit, T_opt is
// T_sim and no model is taken. `events` is the list the rollout timed, a
// schedule's list with its issue points included, and both models time it
// in its order, so a credit never moves a kernel or a hold. Adds its CPU to
// `counters`' credit part, when given, and the `detailed` parts' to its
// logging part.
CreditedRollout creditedRollout(const EventList &events,
                                const CostRecord &simulated,
                                const Machine &machine, ChunkPrices &prices,
                                const ChunkRolloutOptions &options,
                                ChunkCounters *counters = nullptr,
                                bool detailed = false);

// Per run of `runs`, whether it is pruned. Runs are pruned one at a time:
// among the runs still kept, the one whose removal raises M(runs) least goes,
// as long as that rise is below its least gain (ChunkRun::leastGain); each
// pass judges every kept run against the others, the two models' memory
// passes taken in step (settleTogether). One at a time, so that of two runs
// that recover the same stall, one stays. M(runs) is whole-plan, so this
// catches a run whose gain other runs make redundant, or that a critical path
// elsewhere absorbs.
llvm::SmallVector<bool> pruneRuns(const EventList &events,
                                  llvm::ArrayRef<ChunkRun> runs,
                                  ChunkPrices &prices, const Machine &machine,
                                  const ChunkModelOptions &options);

// The most rounds judge simulates.
inline constexpr unsigned kJudgeRounds = 3;

// What judging a plan's runs found.
struct JudgedRuns {
  // The fastest round's simulated time, or T_sim when no round beat it.
  double time = 0;
  // That round's runs; none when T_sim stands.
  llvm::SmallVector<ChunkRun, 0> runs;
  // The largest stall E (Stall::seconds) found on `events` at that round's
  // collapsed times, as judge reads the stalls it plans at; 0 when none is
  // found. None when T_sim stands or the options didn't ask for it.
  std::optional<double> largestStall;
  // Per run proposed and kept writable, whether pruneRuns pruned it.
  llvm::SmallVector<bool> pruned;
  // Each round simulated, in order: its runs and their expanded rollout's
  // time.
  struct Round {
    llvm::SmallVector<ChunkRun, 0> runs;
    double time;
  };
  llvm::SmallVector<Round, 0> rounds;
};

// The runs of a list that can be kept, in order; empty when every run can.
using WritableRuns =
    std::function<llvm::SmallVector<ChunkRun, 0>(llvm::ArrayRef<ChunkRun>)>;

// Judges `proposed`, runs on `events` (from estimateChunks of `simulated`,
// their plain, feasible rollout), by simulating them:
// - runs are first pruned (pruneRuns);
// - each round expands the plan's own events with its runs (expand) and
//   simulates them. A round that isn't faster than the best so far, T_sim to
//   begin with, keeps that best and ends the judging;
// - the next round's runs are planned on `events` at the round's times read
//   back onto them (collapseTimes), at every significant stall found there
//   (screenStalls without a coverage), seeded with the round's runs
//   (planRuns). A stall a run hides is gone from those times, so seeding
//   keeps its run; and since `events` carry the digits and their chunks
//   don't, no proposal chunks a chunk. Judging ends when the runs don't
//   change, or after kJudgeRounds rounds. Under `options.largestStall`, the
//   fastest round's largest stall is read from those times too.
// With `writable`, only the runs it keeps are simulated, before pruning and
// after each round's planning, so the judged time is that of runs that can
// be written. Adds its CPU, less its chunk queries, to `counters`' judge
// part, and the stalls found insignificant to its count. Fails, with an error
// from `emitError`, when an expanded rollout's guard stops it, which is a fault
// of the simulation.
FailureOr<JudgedRuns>
judge(const EventList &events, const CostRecord &simulated,
      llvm::ArrayRef<ChunkRun> proposed, const Machine &machine,
      ChunkPrices &prices, const ChunkRolloutOptions &options,
      function_ref<InFlightDiagnostic()> emitError,
      ChunkCounters *counters = nullptr, WritableRuns writable = {});

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKMODEL_H
