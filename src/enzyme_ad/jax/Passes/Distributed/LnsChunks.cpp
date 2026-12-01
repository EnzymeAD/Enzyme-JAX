#include "src/enzyme_ad/jax/Passes/Distributed/LnsChunks.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"

#include <cassert>
#include <variant>

namespace mlir::enzyme::distributed::lns {

std::optional<ChunkMode> parseChunkMode(llvm::StringRef text) {
  if (text == "off")
    return ChunkMode::Off;
  if (text == "winner")
    return ChunkMode::Winner;
  if (text == "search")
    return ChunkMode::Search;
  return std::nullopt;
}

std::optional<ChunkEstimate> parseChunkEstimate(llvm::StringRef text) {
  if (text == "model")
    return ChunkEstimate::Model;
  if (text == "check")
    return ChunkEstimate::Check;
  return std::nullopt;
}

std::optional<double> ChunkSearchOptions::screenCoverage() const {
  if (estimate == ChunkEstimate::Check)
    return std::nullopt;
  return stallCoverage;
}

ChunkedRollout estimateRollout(const EventList &events,
                               const ProgramOrder &order,
                               const CostRecord &simulated,
                               const Machine &machine, ChunkLine &line,
                               const EventMemory *memory,
                               const ChunkSearchOptions &options,
                               ChunkCounters *counters, ChunkStudy *study) {
  // A run stays within one call instance: ProgramOrder unrolls calls into
  // device order, but a callee's body is shared by its calls.
  SmallVector<unsigned> sections =
      llvm::map_to_vector(events.events, [&](const Event &event) {
        return order.steps[event.step].call;
      });
  PricedChunkPrices prices(events, line,
                           memory ? ArrayRef<double>(memory->outputBytes)
                                  : ArrayRef<double>());
  ChunkRolloutOptions rolloutOptions;
  rolloutOptions.runs = options.runs;
  rolloutOptions.model = options.model;
  rolloutOptions.stallCoverage = options.screenCoverage();
  rolloutOptions.sections = sections;
  if (memory && machine.capacity)
    rolloutOptions.memory = HeldMemory{memory->held, double(*machine.capacity)};
  return estimateChunks(events, simulated, machine, prices, rolloutOptions,
                        counters, study);
}

SearchChunks::SearchChunks(const ChunkSearchOptions &options,
                           const DigitProgram &program,
                           const ProgramOrder &order,
                           const PreparedProgram &prepared,
                           KernelCostQuery &query, const PartCache &cache,
                           const Machine &machine, const MemoryAccount &account,
                           PartCacheMode mode, PartKeyFault fault, bool logging)
    : options(options), program(program), order(order), prepared(prepared),
      query(query), cache(cache), machine(machine), account(account),
      mode(mode), fault(fault), study(logging ? &ownedStudy : nullptr),
      prices(counters, study) {}

std::optional<PartKey>
SearchChunks::partKeyOf(unsigned step, const Placement &placement) const {
  const ProgramOrder::Step &at = order.steps[step];
  PartKey key;
  switch (at.kind) {
  case ProgramOrder::Step::Kind::Kernel:
    key = cache.kernelCoreKey(at.part, placement);
    key.insert(key.begin(), {0u, at.part});
    return key;
  case ProgramOrder::Step::Kind::Edge:
    key = cache.edgeCoreKey(at.part, placement);
    key.insert(key.begin(), {1u, at.part});
    return key;
  case ProgramOrder::Step::Kind::End:
    return std::nullopt;
  }
  llvm_unreachable("unknown step kind");
}

LogicalResult
SearchChunks::assignCarries(EventList &events, const LeafPartsView &cores,
                            const Placement &placement, PartCarries &carries,
                            function_ref<LogicalResult()> needParts,
                            function_ref<InFlightDiagnostic()> emitError) {
  for (Event &event : events.events) {
    std::optional<PartKey> part = partKeyOf(event.step, placement);
    // `end` and a piece of a communicating term carry nothing (chunksOf).
    if (!part || event.piece)
      continue;
    const ProgramOrder::Step &step = order.steps[event.step];
    // A unit's terms read their carries from the unit's cache entry; its
    // inner digits are named by the step, so they are keyed by it too. An
    // ordinary kernel's and an edge's are read from the whole parts.
    bool unit = step.kind == ProgramOrder::Step::Kind::Kernel &&
                cores.kernels()[step.part].core->cost.unit;
    // The op's kind and index, without its core key.
    if (fault == PartKeyFault::Carries)
      part->resize(2);
    auto key = std::make_tuple(std::move(*part),
                               event.term ? int64_t(*event.term) : -1,
                               unit ? event.step : 0u);
    auto read = [&]() -> FailureOr<SmallVector<CarriedDigit>> {
      if (!unit && failed(needParts()))
        return failure();
      return llvm::map_to_vector(
          chunksOf(event, order, cores, carries),
          [](const CarriedChunk &chunk) { return chunk.digit; });
    };
    if (mode == PartCacheMode::Off) {
      FailureOr<SmallVector<CarriedDigit>> fresh = read();
      if (failed(fresh))
        return failure();
      event.carries = std::move(*fresh);
      continue;
    }
    auto found = carried.find(key);
    if (found == carried.end()) {
      FailureOr<SmallVector<CarriedDigit>> fresh = read();
      if (failed(fresh))
        return failure();
      found = carried.emplace(std::move(key), std::move(*fresh)).first;
    } else if (mode == PartCacheMode::Check) {
      FailureOr<SmallVector<CarriedDigit>> fresh = read();
      if (failed(fresh))
        return failure();
      if (*fresh != found->second)
        return emitError()
               << "distributed-search-strategies: part-cache=check: the "
                  "cached carries of the op at "
               << step.op->getLoc() << " differ from a fresh read";
    }
    event.carries = found->second;
  }
  return success();
}

FailureOr<ChunkedRollout>
SearchChunks::estimate(const Plan &plan, ArrayRef<unsigned> binding,
                       const AxisDecisions &decisions,
                       const LeafPartsView &cores, EventList &events,
                       const CostRecord &simulated, DetailGetter detail,
                       function_ref<InFlightDiagnostic()> emitError) {
  assert(!simulated.infeasible && "only a feasible rollout is estimated");
  ChunkCounters::Cpu &cpu = counters.cpu;
  // The whole parts, read on the first lookup the caches can't answer. A
  // read that failed has emitted why, once.
  const LeafParts *parts = nullptr;
  bool partsFailed = false;
  auto wholeParts = [&]() -> LogicalResult {
    if (parts || partsFailed)
      return success(!partsFailed);
    FailureOr<const LeafParts *> read = detail();
    if (failed(read)) {
      partsFailed = true;
      return failure();
    }
    parts = *read;
    // The parts' kernels are the prepared program's ops, which live as long
    // as the search, so the unit layouts the price cache keeps for the whole
    // search (ChunkPriceCache::layout) point at live ops.
    assert(llvm::all_of(llvm::zip_equal(parts->kernels, prepared.kernels),
                        [](auto pair) {
                          return std::get<0>(pair).kernel ==
                                 std::get<1>(pair).op;
                        }) &&
           "the search's parts read the prepared program's kernels");
    return success();
  };

  // Carries, and the bytes of each event's tile and those held at its point.
  PartCarries carries(program, options.runs.maxChunks);
  EventMemory memory;
  Placement placement;
  {
    CpuTimer timer(cpu.carries);
    placement = placementOf(program, plan, binding);
    bool carriesHaveParts = false;
    auto needParts = [&]() -> LogicalResult {
      if (carriesHaveParts)
        return success();
      if (failed(wholeParts()))
        return failure();
      carries.setParts(*parts);
      carriesHaveParts = true;
      return success();
    };
    if (failed(assignCarries(events, cores, placement, carries, needParts,
                             emitError)))
      return failure();
    memory = eventMemory(account, plan, events);
  }

  // The pricer reads the whole parts; it is built only for a query the cache
  // can't answer, and its build counts as the query's.
  LeafBindings view = leafBindingsView(decisions);
  std::optional<ChunkPricer> pricer;
  auto pricerOf = [&]() -> ChunkPricer * {
    if (!pricer) {
      CpuTimer timer(cpu.queries);
      if (failed(wholeParts()))
        return nullptr;
      pricer.emplace(query, order, *parts, program, leafResolver(view),
                     prepared.meshParams, options.runs.maxChunks);
    }
    return &*pricer;
  };
  auto partKey = [&](unsigned event) {
    return *partKeyOf(events.events[event].step, placement);
  };
  SingleRungLine queried(events, prices, pricerOf, partKey);
  WholeShareLine share(events);
  ChunkLine &line = machine.overlap == Overlap::Backend
                        ? static_cast<ChunkLine &>(share)
                        : queried;
  ChunkedRollout estimated =
      estimateRollout(events, order, simulated, machine, line, &memory, options,
                      &counters, study);
  if (queried.queryFailedWithError())
    return failure();
  return estimated;
}

} // namespace mlir::enzyme::distributed::lns
