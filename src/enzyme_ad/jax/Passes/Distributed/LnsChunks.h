#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H

// Chunk runs in the plan search (ChunkRuns.h, ChunkModel.h): the options, and
// what one search keeps to estimate its plans with runs at their stalls.
//
// The walk compares a plan's bindings by their simulated times alone; each
// plan's record binding is then estimated once with runs (SearchChunks), and
// the plan ranks by that estimate. Carries and chunk prices are read by part
// key, so a rollout whose stalls touch parts met before reads nothing.

#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkPricing.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// The `chunks` option of distributed-search-strategies.
enum class ChunkMode {
  // No runs anywhere.
  Off,
  // Only the finalists propose runs. No finalists are judged, so rollouts
  // stay plain and nothing is proposed.
  Winner,
  // Every plan's record binding is estimated with runs.
  Search,
};

// "off", "winner" or "search"; nullopt for any other text.
std::optional<ChunkMode> parseChunkMode(llvm::StringRef text);

// The `chunk-estimate` option.
enum class ChunkEstimate {
  // Plans rank by the model's estimate, after the stall screen.
  Model,
  // As Model, with no stall screen. Rollouts are not judged as finalists are;
  // this only drops the screen.
  Check,
};

// "model" or "check"; nullopt for any other text.
std::optional<ChunkEstimate> parseChunkEstimate(llvm::StringRef text);

// The search's chunk options. The defaults are untuned.
struct ChunkSearchOptions {
  ChunkMode mode = ChunkMode::Off;
  // The best plans judged at the end of the search. Read once finalists are
  // judged.
  unsigned finalists = 4;
  ChunkEstimate estimate = ChunkEstimate::Model;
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
// none, so splits and joins copy nothing). The memory-held check runs only
// under the machine's capacity. `events` carry their digits (assignCarries).
// Shared by the search and distributed-print-plan-digits, so both estimate a
// plan alike.
// A run's items stay in one call instance of `order`, which `events` were
// built from.
ChunkedRollout
estimateRollout(const EventList &events, const ProgramOrder &order,
                const CostRecord &simulated, const Machine &machine,
                ChunkLine &line, const EventMemory *memory,
                const ChunkSearchOptions &options,
                ChunkCounters *counters = nullptr, ChunkStudy *study = nullptr);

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
  // by the op alone. `logging` keeps the chunk-price study, which the
  // search's info log reports.
  SearchChunks(const ChunkSearchOptions &options, const DigitProgram &program,
               const ProgramOrder &order, const PreparedProgram &prepared,
               KernelCostQuery &query, const PartCache &cache,
               const Machine &machine, const MemoryAccount &account,
               PartCacheMode mode, PartKeyFault fault, bool logging);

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
  FailureOr<ChunkedRollout>
  estimate(const Plan &plan, llvm::ArrayRef<unsigned> binding,
           const AxisDecisions &decisions, const LeafPartsView &cores,
           EventList &events, const CostRecord &simulated, DetailGetter detail,
           function_ref<InFlightDiagnostic()> emitError);

  const ChunkCounters &getCounters() const { return counters; }
  // The chunk-price study; null unless the search logs.
  const ChunkStudy *getStudy() const { return study; }

private:
  // Fills each event's carries, from the cache or through `carries`, always
  // through `carries` under part-cache=off.
  // `needParts` gives `carries` the whole parts before an ordinary kernel's
  // or an edge's carries are read.
  LogicalResult assignCarries(EventList &events, const LeafPartsView &cores,
                              const Placement &placement, PartCarries &carries,
                              function_ref<LogicalResult()> needParts,
                              function_ref<InFlightDiagnostic()> emitError);
  // The part key of the op of `step`'s kind and index, at `placement`; none
  // for `end`.
  std::optional<PartKey> partKeyOf(unsigned step,
                                   const Placement &placement) const;

  const ChunkSearchOptions &options;
  const DigitProgram &program;
  const ProgramOrder &order;
  const PreparedProgram &prepared;
  KernelCostQuery &query;
  const PartCache &cache;
  const Machine &machine;
  const MemoryAccount &account;
  PartCacheMode mode;
  PartKeyFault fault;
  ChunkCounters counters;
  ChunkStudy ownedStudy;
  ChunkStudy *study;
  ChunkPriceCache prices;
  // Carried digits by part key, and for a unit's term by its kernel's part
  // key, the term and the step.
  std::map<std::tuple<PartKey, int64_t, unsigned>,
           llvm::SmallVector<CarriedDigit>>
      carried;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHUNKS_H
