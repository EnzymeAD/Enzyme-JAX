#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H

// Chunk runs in the plan search (ChunkRuns.h, ChunkModel.h): the options,
// what one search keeps to estimate and judge its plans with runs at their
// stalls, and the winner's runs as `distributed.chunk` items.
//
// The walk compares a plan's bindings by their simulated times alone; each
// plan's record binding is then estimated once with runs (SearchChunks), and
// the plan ranks by that estimate. At the end of the search the best plans
// are judged by simulating their runs, and the best judged plan is the
// answer. Carries and chunk prices are read by part key, so a rollout whose
// stalls touch parts met before reads nothing.

#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkPricing.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// The `chunks` option of distributed-search-strategies.
enum class ChunkMode {
  // No runs anywhere.
  Off,
  // Rollouts stay plain; only the finalists propose runs, and are judged.
  Winner,
  // Every plan's record binding is estimated with runs, and the finalists
  // are judged.
  Search,
};

// "off", "winner" or "search"; nullopt for any other text.
std::optional<ChunkMode> parseChunkMode(llvm::StringRef text);

// The `chunk-estimate` option.
enum class ChunkEstimate {
  // Plans rank by the model's estimate, after the stall screen.
  Model,
  // As Model, with no stall screen, and every estimate is judged as
  // finalists are, its gaps to the judged times logged. Plans still rank by
  // the estimate.
  Check,
};

// "model" or "check"; nullopt for any other text.
std::optional<ChunkEstimate> parseChunkEstimate(llvm::StringRef text);

// The `chunk-refine` option: which plans chunks=search estimates with runs.
enum class ChunkRefine {
  // Every plan's record binding, ranking by its estimate; no credit is read.
  Always,
  // A plan's record binding is credited first (creditedRollout), and
  // estimated only when its credited time would beat the best estimated
  // plan's; a plan not estimated ranks by its credited time.
  Credited,
  // As Credited for the search's path: a plan credited mode would skip
  // keeps its plain record and ranks by its credited time. But every plan is
  // estimated, so the credit logs (lns.chunks.credit) can say what skipping
  // missed.
  Check,
};

// "always", "credited" or "check"; nullopt for any other text.
std::optional<ChunkRefine> parseChunkRefine(llvm::StringRef text);
llvm::StringRef describeChunkRefine(ChunkRefine refine);

// The search's chunk options. The defaults are untuned.
struct ChunkSearchOptions {
  ChunkMode mode = ChunkMode::Search;
  // The best plans by record judged at the end of the search, besides the
  // best refined plan and the best by simulated time.
  unsigned finalists = 4;
  ChunkEstimate estimate = ChunkEstimate::Model;
  ChunkRefine refine = ChunkRefine::Always;
  ChunkRunOptions runs;
  ChunkModelOptions model;
  // The stall screen's share of the simulated time (screenStalls).
  double stallCoverage = 0.005;

  // The screen a rollout's estimate takes: none under check mode, which
  // examines every stall.
  std::optional<double> screenCoverage() const;
};

// T_est of one simulated rollout of `events` (estimateChunks), with chunk
// prices from `line` and tile bytes from `memory` (eventMemory; null for
// none, so splits and joins hold and copy nothing), and the stall screen at
// `coverage` (none screens for significance alone). A split or join copies
// its tile only when `options.runs.splitJoin` charges it, but the memory-held
// check, which runs only under the machine's capacity, counts it either way.
// `events` carry their digits (assignCarries). Shared by the search and
// distributed-print-plan-digits, so both estimate a plan alike.
// A run's items stay in one call instance of `order`, which `events` were
// built from.
ChunkedRollout
estimateRollout(const EventList &events, const ProgramOrder &order,
                const CostRecord &simulated, const Machine &machine,
                ChunkLine &line, const EventMemory *memory,
                const ChunkSearchOptions &options,
                std::optional<double> coverage,
                ChunkCounters *counters = nullptr, ChunkStudy *study = nullptr);

// `proposed`, runs on `events` from estimateRollout of `simulated`, judged
// (judge) with the same prices and options, and `writable` when given;
// `largestStall` reads the fastest round's largest stall. Fails, with an
// error from `emitError`, where judge does.
FailureOr<JudgedRuns>
judgeRollout(const EventList &events, const ProgramOrder &order,
             const CostRecord &simulated, llvm::ArrayRef<ChunkRun> proposed,
             const Machine &machine, ChunkLine &line, const EventMemory *memory,
             const ChunkSearchOptions &options,
             function_ref<InFlightDiagnostic()> emitError,
             ChunkCounters *counters = nullptr, WritableRuns writable = {},
             bool largestStall = false);

// The `distributed.chunk` items of `runs`, on `events`, the answer's events
// with their carries, read from `parts`, the answer's whole parts. Per item:
// - its op: an ordinary kernel's, the Await of an edge's collective (one
//   item for every step of its chain), or a derivation unit with its plan
//   term: the entry's index less the input ends a sparse plan lists first;
// - its place: the digit it uses on its op's first output;
// - its run, renumbered densely; its extents, the run's first `held`;
// - its stage: a kernel's in the run, a collective's that of the kernel
//   item supplying its chain, or the run's last stage when none does;
// - its position: a kernel's within its stage, and the collectives of a
//   stage after its kernels, in device order.
// Each identity edge between two items of a run takes an item too, at the
// digit's place on the result it reads (addIdentityEdgeItems). A callee's ops
// are shared by its call instances, so a run whose op an earlier run already
// wrote is left out whole, as is one with an item that can't name its digit
// or an identity edge between items reading a result that doesn't hold it;
// `writtenRuns`, when given, says per run whether it was written.
std::vector<ChunkWrite>
chunkWrites(const EventList &events, llvm::ArrayRef<ChunkRun> runs,
            const ProgramOrder &order, const DigitProgram &program,
            const LeafParts &parts, unsigned maxChunks,
            llvm::SmallVectorImpl<bool> *writtenRuns = nullptr);

// The waits on resources of a set of stalls, by their holder's kind: the
// stalls with a holder of that kind and the sum of their waits, and how many
// of their hold walks were capped. Times are the rollout's nanoseconds.
struct ResourceWaits {
  struct Bucket {
    uint64_t stalls = 0;
    double seconds = 0;
  };
  std::map<HolderKind, Bucket> byKind;
  uint64_t holdWalksCapped = 0;

  // Counts `stall` when it has a holder.
  void add(const Stall &stall);
};

// The stalls served in a search's estimates (SearchChunks::estimate), by
// where the stalled collective sits: in a sparse unit's end, in another event
// of a unit, or outside units, with their waits on resources. A search keeps
// it only under chunks=search and its logging root, whose info log reports
// it. Times are the rollout's nanoseconds.
struct ServedStalls {
  struct Bucket {
    // The stalls served and the sum of their E' (Stall::recoverable).
    uint64_t stalls = 0;
    double recoverable = 0;
    // Over the stalls a candidate was chosen at: the sum of its `g`, and how
    // many chose each chunk count.
    double gain = 0;
    std::map<unsigned, uint64_t> counts;
  };
  Bucket sparseEnd, insideUnit, outside;
  // Every stall whose collective is in a sparse unit's end, served or not,
  // and the sum of their E'. Under overlap=emit those ends carry nothing, so
  // none is served; these bound from below what chunking them could
  // recover, as with no carried digit no co-stall joins (E' is E_e).
  uint64_t sparseEndStalls = 0;
  double sparseEndRecoverable = 0;
  ResourceWaits waitOnResources;
};

// What one search keeps to estimate its plans with chunk runs: carries and
// chunk prices by part key, each unit's plan laid out again once, and the
// counters of what that cost.
//
// A part key here is the op's kind and index in the PreparedProgram, then its
// core key (PartCache::kernelCoreKey, edgeCoreKey): equal keys read equal
// cores, so they carry the same digits and price the same chunks. A unit's
// term is keyed by its kernel's key, the term and its step, since a unit's
// inner digits are named by the step.
class SearchChunks {
public:
  // The arguments must outlive this. `account` gives the tiles' bytes. Under
  // part-cache=check (`mode`) each carry read from the cache is compared with
  // a fresh read, and under part-cache=off, the reference, carries are always
  // read fresh. Under the debug-only PartKeyFault::Carries, carries are keyed
  // by the op alone. `logging` keeps the chunk-price study, the stalls served
  // (under chunks=search) and the finalists' largest stalls after their runs,
  // which the search's info log reports. Under chunks=search, unless
  // part-cache=off, `cache` keeps the edge parts its core lookups read
  // (PartCache::keepEdgeParts), since most carries read an edge's part.
  SearchChunks(const ChunkSearchOptions &options, const DigitProgram &program,
               const ProgramOrder &order, const PreparedProgram &prepared,
               KernelCostQuery &query, PartCache &cache, const Machine &machine,
               const MemoryAccount &account, PartCacheMode mode,
               PartKeyFault fault, bool logging);

  // The plan's whole parts at its binding, read only when a lookup needs
  // them (PartCache::detail), and kept by the caller at least until the
  // estimate returns. Fails, with an error emitted, where that does.
  using DetailGetter = function_ref<FailureOr<const LeafParts *>()>;

  // The legal `plan` at `binding` estimated with runs from `simulated`, the
  // rollout of `events`, which are boundEvents' of `cores` and get their
  // carries here. `decisions` are the binding's (leafBindingsOf). Fails, with
  // an error emitted, when a part's detail can't be read, a chunk query fails
  // with an error, or under part-cache=check a cached carry differs from a
  // fresh read.
  //
  // Under chunk-estimate=check, the estimate's runs are also judged, and its
  // gaps to the judged times kept in the counters.
  FailureOr<ChunkedRollout>
  estimate(const Plan &plan, llvm::ArrayRef<unsigned> binding,
           const AxisDecisions &decisions, const LeafPartsView &cores,
           EventList &events, const CostRecord &simulated, DetailGetter detail,
           function_ref<InFlightDiagnostic()> emitError);

  // Under chunk-refine=credited or check: the credited time of `simulated`,
  // the plain rollout of `events` (creditedRollout), whether it triggers a
  // refinement, beating `bestRefined` (overflow, then time; none when no
  // plan was refined), and the estimate as estimate's when it triggers, or
  // under check mode always. Counts the plan in the refine counters and,
  // under logging, the credit log. One read of `events`' carries serves
  // both. The other arguments are as estimate's, and it fails where estimate
  // does.
  struct Credited {
    double creditedTime;
    bool triggered;
    std::optional<ChunkedRollout> estimated;
  };
  FailureOr<Credited>
  creditThenEstimate(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                     const AxisDecisions &decisions, const LeafPartsView &cores,
                     EventList &events, const CostRecord &simulated,
                     DetailGetter detail,
                     function_ref<InFlightDiagnostic()> emitError,
                     std::optional<std::pair<uint64_t, double>> bestRefined);

  // A finalist judged: the runs proposed at every significant stall of
  // `simulated`, its plain rollout, with no screen, every one of them then
  // judged (those the model would drop too). Under overlap=emit only the
  // runs that can be written are judged (chunkWrites), so the judged time
  // is the written program's. The
  // arguments are as estimate's. Fails, with an error emitted, where
  // estimate or judge does.
  struct Judged {
    ChunkedRollout proposed;
    JudgedRuns judged;
  };
  FailureOr<Judged> judgeFinalist(const Plan &plan,
                                  llvm::ArrayRef<unsigned> binding,
                                  const AxisDecisions &decisions,
                                  const LeafPartsView &cores, EventList &events,
                                  const CostRecord &simulated,
                                  DetailGetter detail,
                                  function_ref<InFlightDiagnostic()> emitError);

  const ChunkCounters &getCounters() const { return counters; }
  // The chunk-price study; null unless the search logs.
  const ChunkStudy *getStudy() const { return study; }
  // The stalls its estimates served; none unless the search estimates with
  // runs and logs.
  const std::optional<ServedStalls> &getServedStalls() const { return served; }

private:
  // Adds a plan credited, `credited`, to the credit log's sums.
  void logCredit(const CreditedRollout &credited);
  // Adds the estimate in `result` of a plan credited, `credited`, to the
  // credit log: its gap and, when it was skipped, whether it beat
  // `bestRefined`; `overflow` is the plan's.
  void logEstimate(const CreditedRollout &credited, const Credited &result,
                   uint64_t overflow,
                   std::optional<std::pair<uint64_t, double>> bestRefined);
  // estimate's body, on the chunk line and tile bytes withPrices built:
  // the estimate into `estimated`, with its stall survey, and under
  // chunk-estimate=check its judging.
  LogicalResult estimateWith(ChunkLine &line, const EventMemory &memory,
                             const LeafPartsView &cores,
                             const EventList &events,
                             const CostRecord &simulated,
                             function_ref<InFlightDiagnostic()> emitError,
                             std::optional<ChunkedRollout> &estimated);
  // Reads `events`' carries and tile bytes and builds their chunk line (as
  // estimate's arguments), then runs `body` with them. Fails where `body`
  // does, or where a read or a chunk query fails with an error.
  LogicalResult withPrices(
      const Plan &plan, llvm::ArrayRef<unsigned> binding,
      const AxisDecisions &decisions, const LeafPartsView &cores,
      EventList &events, DetailGetter detail,
      function_ref<InFlightDiagnostic()> emitError,
      function_ref<LogicalResult(ChunkLine &, const EventMemory &)> body);
  // Fills each event's carries, from the cache or through `carries`, always
  // through `carries` under part-cache=off. An ordinary kernel's or an edge's
  // carries are read from its own part (PartCache::kernelDetail, edgeDetail)
  // at `placement`, whose bindings are `view`.
  LogicalResult assignCarries(EventList &events, const LeafPartsView &cores,
                              const Placement &placement,
                              const LeafBindings &view, PartCarries &carries,
                              DetailGetter detail,
                              function_ref<InFlightDiagnostic()> emitError);
  // The chunks `event`, neither `end` nor a piece, carries (chunksOf), an
  // ordinary kernel's or an edge's read from its own part. Fails where that
  // part's read does, after `detail` has reported the failure, naming the
  // leaf.
  FailureOr<SmallVector<CarriedChunk>>
  readChunks(const Event &event, const LeafPartsView &cores,
             const Placement &placement, const LeafBindings &view,
             PartCarries &carries, DetailGetter detail);
  // Adds the stalls `estimated` served, and every stall in a sparse unit's
  // end of its rollout `simulated`, to `served`.
  void surveyStalls(const EventList &events, const LeafPartsView &cores,
                    const CostRecord &simulated,
                    const ChunkedRollout &estimated);
  // The part key of the op of `step`'s kind and index, at `placement`; none
  // for `end`.
  std::optional<PartKey> partKeyOf(unsigned step,
                                   const Placement &placement) const;

  const ChunkSearchOptions &options;
  const DigitProgram &program;
  const ProgramOrder &order;
  const PreparedProgram &prepared;
  KernelCostQuery &query;
  PartCache &cache;
  const Machine &machine;
  const MemoryAccount &account;
  PartCacheMode mode;
  PartKeyFault fault;
  ChunkCounters counters;
  ChunkStudy ownedStudy;
  ChunkStudy *study;
  std::optional<ServedStalls> served;
  ChunkPriceCache prices;
  // Carried digits by part key, and for a unit's term by its kernel's part
  // key, the term and the step.
  std::map<std::tuple<PartKey, int64_t, unsigned>,
           llvm::SmallVector<CarriedDigit>>
      carried;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H
