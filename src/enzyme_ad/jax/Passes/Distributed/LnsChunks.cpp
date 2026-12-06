#include "src/enzyme_ad/jax/Passes/Distributed/LnsChunks.h"

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkExpansion.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <set>
#include <variant>

#define DEBUG_TYPE "lns-chunks"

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

std::optional<ChunkRefine> parseChunkRefine(llvm::StringRef text) {
  if (text == "always")
    return ChunkRefine::Always;
  if (text == "credited")
    return ChunkRefine::Credited;
  if (text == "check")
    return ChunkRefine::Check;
  return std::nullopt;
}

llvm::StringRef describeChunkRefine(ChunkRefine refine) {
  switch (refine) {
  case ChunkRefine::Always:
    return "always";
  case ChunkRefine::Credited:
    return "credited";
  case ChunkRefine::Check:
    return "check";
  }
  llvm_unreachable("unknown chunk-refine mode");
}

std::optional<double> ChunkSearchOptions::screenCoverage() const {
  if (estimate == ChunkEstimate::Check)
    return std::nullopt;
  return stallCoverage;
}

namespace {

// What estimating or judging one rollout of `events` reads: its prices and
// the rollout options, from the search's.
struct RolloutChunks {
  RolloutChunks(const EventList &events, const ProgramOrder &order,
                const Machine &machine, ChunkLine &line,
                const EventMemory *memory, const ChunkSearchOptions &search,
                std::optional<double> coverage)
      : prices(events, line,
               memory ? ArrayRef<double>(memory->outputBytes)
                      : ArrayRef<double>()) {
    // A run stays within one call instance: ProgramOrder unrolls calls into
    // device order, but a callee's body is shared by its calls.
    sections = llvm::map_to_vector(events.events, [&](const Event &event) {
      return order.steps[event.step].call;
    });
    options.runs = search.runs;
    options.model = search.model;
    options.stallCoverage = coverage;
    options.sections = sections;
    if (memory && machine.capacity)
      options.memory = HeldMemory{memory->held, double(*machine.capacity)};
  }

  SmallVector<unsigned> sections;
  PricedChunkPrices prices;
  ChunkRolloutOptions options;
};

// The number of plan ends a sparse unit's entry lists before its terms: each
// reads one of the unit's operands, which no term reads directly.
unsigned inputEnds(const CostCache::UnitEntry &entry) {
  if (entry.source != CostCache::UnitEntry::Source::Sparse)
    return 0;
  using Read = CostCache::UnitEntry::Read;
  unsigned count = 0;
  for (const CostCache::UnitEntry::Term &term : entry.terms) {
    if (!term.reads || term.reads->size() != 1 ||
        term.reads->front().kind != Read::Kind::Operand)
      break;
    ++count;
  }
  return count;
}

// Whether entry term `term` of a sparse unit is one of its plan's ends: an
// input end, or an output end, which no other term reads.
bool isSparseEnd(const CostCache::UnitEntry &entry, unsigned term) {
  if (entry.source != CostCache::UnitEntry::Source::Sparse)
    return false;
  if (term < inputEnds(entry))
    return true;
  using Read = CostCache::UnitEntry::Read;
  return llvm::none_of(
      entry.terms, [&](const CostCache::UnitEntry::Term &other) {
        return other.reads &&
               llvm::is_contained(*other.reads, Read{Read::Kind::Term, term});
      });
}

// The Await of `collective`, among its handle's users.
Operation *awaitOf(Operation *collective) {
  for (Operation *user :
       cast<DistributedCollectiveOp>(collective).getAsyncHandle().getUsers())
    if (isa<DistributedAwait>(user))
      return user;
  llvm_unreachable("an edge collective is awaited");
}

// The ops reading `value`, through the anchors that restate its layout.
SmallVector<Operation *> readersThroughAnchors(Value value) {
  SmallVector<Operation *> readers;
  for (Operation *user : value.getUsers()) {
    if (auto anchor = dyn_cast<AnchorPartitioningOp>(user))
      llvm::append_range(readers, readersThroughAnchors(anchor.getResult()));
    else
      readers.push_back(user);
  }
  return readers;
}

// The entry index of the term of `entry`, a unit's plan, whose events write
// the unit's result, or none when no term's do. That is the plan's last term
// (a fixed plan's last, a sparse plan's one output end); when it moves
// nothing, so emits no event, the term it reads through such relayouts.
std::optional<unsigned> resultTerm(const CostCache::UnitEntry &entry) {
  using Read = CostCache::UnitEntry::Read;
  // The term `term` reads: in a chain the one before it, in a sparse plan
  // the term among its reads; none for one reading the unit's operand.
  auto producerOf = [&](unsigned term) -> std::optional<unsigned> {
    const std::optional<std::vector<Read>> &reads = entry.terms[term].reads;
    if (!reads)
      return term == 0 ? std::nullopt : std::optional<unsigned>(term - 1);
    for (const Read &read : *reads)
      if (read.kind == Read::Kind::Term)
        return read.index;
    return std::nullopt;
  };
  std::optional<unsigned> term;
  if (entry.source == CostCache::UnitEntry::Source::Fixed) {
    if (!entry.terms.empty())
      term = entry.terms.size() - 1;
  } else {
    for (unsigned index = inputEnds(entry); index < entry.terms.size();
         ++index) {
      if (!isSparseEnd(entry, index))
        continue;
      // With several output ends, which result each writes isn't followed.
      if (term)
        return std::nullopt;
      term = index;
    }
  }
  while (term && movesNothing(entry.terms[*term]))
    term = producerOf(*term);
  return term;
}

// A run's item as chunkWrites builds it, with its digit's place on each
// result of its op, as an identity edge reading that result takes it (none on
// a result that doesn't hold the digit).
struct RunWrite {
  ChunkWrite write;
  SmallVector<std::optional<DigitPlace>> resultPlaces;
};

// Adds to `writes`, a run's items, one for each of the program's identity
// edges (`identityOps`, their collectives) between two of its items. An
// identity edge moves nothing, so it has no event and the run's events read
// across it; per-device lowering expands the IR, where the edge still sits
// between them, and needs it in the run to pass the chunks on.
//
// - An edge reading an item, or an identity edge given one, takes that
//   item, with a position of its own and the digit's place on the result it
//   reads: its layouts are that result's on both sides, so the place is the
//   same there. A unit's item is the one of the term that writes its result
//   (`unitResults`, the unit and that term's manifested index), when the run
//   holds it.
// - Edges are added while one reads an item, then dropped while one has no
//   reader in the run (an item, or the collective of an item's Await), so a
//   chain of identity edges is kept only where it leads back into the run.
//
// Fails when an edge kept reads a result that doesn't hold the digit, or the
// result of a unit whose result term isn't known (`unknownResults`), so no
// item can pass the chunks across it.
LogicalResult
addIdentityEdgeItems(std::vector<RunWrite> &writes,
                     ArrayRef<Operation *> identityOps,
                     SmallVectorImpl<int64_t> &nextPosition,
                     ArrayRef<std::pair<Operation *, int64_t>> unitResults,
                     ArrayRef<Operation *> unknownResults) {
  // The item of `op`: its write, or for a unit the write of its last term.
  auto itemOf = [&](Operation *op) -> const RunWrite * {
    const RunWrite *found = nullptr;
    for (const RunWrite &item : writes)
      if (item.write.target == op &&
          (!found || item.write.term > found->write.term))
        found = &item;
    return found;
  };
  // The item an edge reading `op`'s result takes: `op`'s own, or for a unit
  // the item of the term that writes its result, none when that term isn't
  // in the run.
  auto resultItemOf = [&](Operation *op) -> const RunWrite * {
    const RunWrite *item = itemOf(op);
    if (!item || !item->write.term)
      return item;
    return llvm::is_contained(unitResults,
                              std::make_pair(op, *item->write.term))
               ? item
               : nullptr;
  };
  // An item standing for the unit `op`'s result with no place on it, when
  // which term writes that result isn't known (`unknownResults`): an edge
  // taking it fails the run if it leads back into the run.
  auto unplacedItemOf = [&](Operation *op) -> const RunWrite * {
    return llvm::is_contained(unknownResults, op) ? itemOf(op) : nullptr;
  };
  auto readsInRun = [&](Operation *reader) {
    if (itemOf(reader))
      return true;
    return isa<DistributedCollectiveOp>(reader) && itemOf(awaitOf(reader));
  };
  size_t itemWrites = writes.size();
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *identity : identityOps) {
      Operation *await = awaitOf(identity);
      if (itemOf(await))
        continue;
      auto input = dyn_cast<OpResult>(throughAnchors(
          cast<DistributedCollectiveOp>(identity).getInputObject()));
      if (!input)
        continue;
      const RunWrite *producer = resultItemOf(input.getOwner());
      if (!producer) {
        if (const RunWrite *unit = unplacedItemOf(input.getOwner())) {
          writes.push_back(
              {{await, std::nullopt, unit->write.item}, {std::nullopt}});
          changed = true;
        }
        continue;
      }
      unsigned result = input.getResultNumber();
      assert(result < producer->resultPlaces.size() &&
             "an item's places cover its op's results");
      std::optional<DigitPlace> place = producer->resultPlaces[result];
      ChunkItem item = producer->write.item;
      if (place)
        item.place = *place;
      writes.push_back({{await, std::nullopt, std::move(item)}, {place}});
      changed = true;
    }
  }
  changed = true;
  while (changed) {
    changed = false;
    for (size_t index = itemWrites; index < writes.size(); ++index) {
      if (llvm::any_of(
              readersThroughAnchors(writes[index].write.target->getResult(0)),
              readsInRun))
        continue;
      writes.erase(writes.begin() + index);
      changed = true;
      break;
    }
  }
  for (RunWrite &item : llvm::drop_begin(writes, itemWrites)) {
    if (!item.resultPlaces.front())
      return failure();
    item.write.item.position = nextPosition[item.write.item.stage]++;
  }
  return success();
}

} // namespace

ChunkedRollout estimateRollout(const EventList &events,
                               const ProgramOrder &order,
                               const CostRecord &simulated,
                               const Machine &machine, ChunkLine &line,
                               const EventMemory *memory,
                               const ChunkSearchOptions &options,
                               std::optional<double> coverage,
                               ChunkCounters *counters, ChunkStudy *study) {
  RolloutChunks chunks(events, order, machine, line, memory, options, coverage);
  return estimateChunks(events, simulated, machine, chunks.prices,
                        chunks.options, counters, study);
}

FailureOr<JudgedRuns>
judgeRollout(const EventList &events, const ProgramOrder &order,
             const CostRecord &simulated, ArrayRef<ChunkRun> proposed,
             const Machine &machine, ChunkLine &line, const EventMemory *memory,
             const ChunkSearchOptions &options,
             function_ref<InFlightDiagnostic()> emitError,
             ChunkCounters *counters, WritableRuns writable,
             bool largestStall) {
  RolloutChunks chunks(events, order, machine, line, memory, options,
                       std::nullopt);
  chunks.options.largestStall = largestStall;
  return judge(events, simulated, proposed, machine, chunks.prices,
               chunks.options, emitError, counters, writable);
}

std::vector<ChunkWrite> chunkWrites(const EventList &events,
                                    ArrayRef<ChunkRun> runs,
                                    const ProgramOrder &order,
                                    const DigitProgram &program,
                                    const LeafParts &parts, unsigned maxChunks,
                                    SmallVectorImpl<bool> *writtenRuns) {
  if (writtenRuns)
    writtenRuns->assign(runs.size(), false);
  LeafPartsView view(parts);
  PartCarries carries(parts, program, maxChunks);
  SmallVector<Operation *> identityOps;
  for (const ProgramOrder::Step &step : order.steps)
    if (step.kind == ProgramOrder::Step::Kind::Edge &&
        llvm::is_contained(parts.identityEdges, step.part) &&
        !llvm::is_contained(identityOps, step.op))
      identityOps.push_back(step.op);
  std::vector<ChunkWrite> writes;
  // The ops written, with a unit's term.
  std::set<std::pair<Operation *, int64_t>> written;
  int64_t runIndex = 0;
  for (auto [proposedIndex, run] : llvm::enumerate(runs)) {
    llvm::DenseMap<unsigned, int64_t> stageOf;
    for (auto [stage, kernels] : llvm::enumerate(run.stages))
      for (unsigned kernel : kernels)
        stageOf[kernel] = stage;
    // The stage of a collective step: its chain's supplying kernel's.
    auto collectiveStage = [&](unsigned step) {
      std::optional<unsigned> supplier = step;
      while (supplier &&
             std::holds_alternative<CommEvent>(events.events[*supplier].body))
        supplier = std::get<CommEvent>(events.events[*supplier].body).supplier;
      if (supplier && stageOf.count(*supplier))
        return stageOf.lookup(*supplier);
      return int64_t(run.stages.size()) - 1;
    };
    SmallVector<int64_t> nextPosition =
        llvm::map_to_vector(run.stages, [](const auto &kernels) {
          return int64_t(kernels.size());
        });

    std::vector<RunWrite> runWrites;
    std::set<std::pair<Operation *, int64_t>> runTargets;
    SmallVector<std::pair<Operation *, int64_t>> unitResults;
    SmallVector<Operation *> unknownResults;
    bool writable = true;
    for (const ChunkRun::Item &item : run.items) {
      const Event &event = events.events[item.event];
      const ProgramOrder::Step &step = order.steps[event.step];
      Operation *target = step.kind == ProgramOrder::Step::Kind::Edge
                              ? awaitOf(step.op)
                              : step.op;
      std::optional<int64_t> term;
      const CostCache::UnitEntry *entry = nullptr;
      if (event.term) {
        entry = &*view.kernels()[step.part].core->cost.unit;
        term = int64_t(*event.term) - int64_t(inputEnds(*entry));
        assert(*term >= 0 && "an input end carries nothing to write");
      }
      std::pair<Operation *, int64_t> key{target, term ? *term : -1};
      if (written.count(key)) {
        writable = false;
        break;
      }
      // Every step of a collective's chain is an item; the op's item is
      // written once.
      if (!runTargets.insert(key).second) {
        assert(llvm::any_of(runWrites,
                            [&](const RunWrite &other) {
                              const ChunkWrite &write = other.write;
                              return write.target == target &&
                                     write.term == term &&
                                     write.item.count() == run.count(item);
                            }) &&
               "every step of a chain holds one count");
        continue;
      }
      const CarriedChunk *chunk = nullptr;
      SmallVector<CarriedChunk> chunks = chunksOf(event, order, view, carries);
      for (const CarriedChunk &candidate : chunks)
        if (candidate.digit == item.digit)
          chunk = &candidate;
      assert(chunk && "an item uses a digit its event carries");
      SmallVector<std::optional<DigitPlace>> outputPlaces =
          carries.outputPlaces(step.op, *chunk);
      std::optional<DigitPlace> place = outputPlaces.front();
      if (!place) {
        writable = false;
        break;
      }
      ChunkItem chunkItem{runIndex, *place,
                          SmallVector<int64_t>(run.extents.begin(),
                                               run.extents.begin() + item.held),
                          0, 0};
      if (auto found = stageOf.find(item.event); found != stageOf.end()) {
        chunkItem.stage = found->second;
        chunkItem.position = llvm::find(run.stages[found->second], item.event) -
                             run.stages[found->second].begin();
      } else {
        chunkItem.stage = collectiveStage(item.event);
        chunkItem.position = nextPosition[chunkItem.stage]++;
      }
      // The digit's place on each result of the item's op, as an identity
      // edge reading that result takes it. Of a unit's terms only the one
      // writing its result has places there, on the unit's boundary tensor
      // rather than the term's own view.
      SmallVector<std::optional<DigitPlace>> resultPlaces;
      if (!entry) {
        resultPlaces = std::move(outputPlaces);
      } else if (std::optional<unsigned> written = resultTerm(*entry);
                 !written) {
        if (!llvm::is_contained(unknownResults, target))
          unknownResults.push_back(target);
      } else if (*written == *event.term) {
        unitResults.push_back({target, *term});
        resultPlaces =
            carries.unitResultPlaces(step.op, *entry, *event.term, *chunk);
      }
      runWrites.push_back(
          {{target, term, std::move(chunkItem)}, std::move(resultPlaces)});
    }
    if (writable) {
      size_t itemWrites = runWrites.size();
      writable = succeeded(addIdentityEdgeItems(
          runWrites, identityOps, nextPosition, unitResults, unknownResults));
      for (const RunWrite &item : llvm::drop_begin(runWrites, itemWrites)) {
        writable &= !written.count({item.write.target, -1});
        runTargets.insert({item.write.target, -1});
      }
    }
    if (!writable) {
      LLVM_DEBUG(llvm::dbgs()
                 << "chunk writes: run of " << describeCarriedDigit(run.digit)
                 << " left out: an op is written already, an item names no "
                    "digit of its output, or an identity edge between items "
                    "reads a result without it\n");
      continue;
    }
    written.insert(runTargets.begin(), runTargets.end());
    for (RunWrite &item : runWrites)
      writes.push_back(std::move(item.write));
    ++runIndex;
    if (writtenRuns)
      (*writtenRuns)[proposedIndex] = true;
  }
  return writes;
}

SearchChunks::SearchChunks(const ChunkSearchOptions &options,
                           const DigitProgram &program,
                           const ProgramOrder &order,
                           const PreparedProgram &prepared,
                           KernelCostQuery &query, PartCache &cache,
                           const Machine &machine, const MemoryAccount &account,
                           PartCacheMode mode, PartKeyFault fault, bool logging)
    : options(options), program(program), order(order), prepared(prepared),
      query(query), cache(cache), machine(machine), account(account),
      mode(mode), fault(fault), study(logging ? &ownedStudy : nullptr),
      prices(counters, study) {
  if (logging && options.mode == ChunkMode::Search)
    served.emplace();
  if (logging && options.mode == ChunkMode::Search &&
      options.refine != ChunkRefine::Always) {
    counters.creditLog.emplace();
    counters.creditLog->rho = lns::memoryRho(machine);
    counters.creditLog->memoryRho = options.model.memoryRho;
  }
  if (options.mode == ChunkMode::Search && mode != PartCacheMode::Off)
    cache.keepEdgeParts();
}

void ResourceWaits::add(const Stall &stall) {
  if (!stall.holder)
    return;
  Bucket &bucket = byKind[stall.holder->kind];
  ++bucket.stalls;
  bucket.seconds += stall.waitOnResources;
  holdWalksCapped += stall.holder->walkCapped;
}

void SearchChunks::surveyStalls(const EventList &events,
                                const LeafPartsView &cores,
                                const CostRecord &simulated,
                                const ChunkedRollout &estimated) {
  CpuTimer timer(counters.cpu.logging);
  // The unit entry of an event of a unit's term, else null.
  auto unitOf = [&](const Event &event) -> const CostCache::UnitEntry * {
    if (!event.term)
      return nullptr;
    const ProgramOrder::Step &step = order.steps[event.step];
    assert(step.kind == ProgramOrder::Step::Kind::Kernel &&
           cores.kernels()[step.part].core->cost.unit &&
           "a term's event is of a unit's kernel");
    return &*cores.kernels()[step.part].core->cost.unit;
  };
  auto atSparseEnd = [&](unsigned collective) {
    const Event &event = events.events[collective];
    const CostCache::UnitEntry *unit = unitOf(event);
    return unit && isSparseEnd(*unit, *event.term);
  };
  for (const StallPlan &plan : estimated.plan.stalls) {
    unsigned input = plan.stall.input;
    ServedStalls::Bucket &bucket = atSparseEnd(input) ? served->sparseEnd
                                   : unitOf(events.events[input])
                                       ? served->insideUnit
                                       : served->outside;
    ++bucket.stalls;
    bucket.recoverable += plan.stall.recoverable;
    served->waitOnResources.add(plan.stall);
    if (!plan.chosen)
      continue;
    const RunCandidate &chosen = plan.candidates[*plan.chosen];
    assert(chosen.g && "a chosen candidate has a gain");
    bucket.gain += *chosen.g;
    ++bucket.counts[chosen.k];
  }
  // Under overlap=emit a sparse end carries nothing, so only a search for
  // stalls that need no carried digit finds them.
  FrozenTimes times = frozenTimes(simulated, events.events.size());
  for (const Stall &stall :
       findStalls(events, times, machine, /*carriedOnly=*/false)) {
    if (!atSparseEnd(stall.input))
      continue;
    ++served->sparseEndStalls;
    served->sparseEndRecoverable += stall.recoverable;
  }
}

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

FailureOr<SmallVector<CarriedChunk>>
SearchChunks::readChunks(const Event &event, const LeafPartsView &cores,
                         const Placement &placement, const LeafBindings &view,
                         PartCarries &carries, DetailGetter detail) {
  const ProgramOrder::Step &step = order.steps[event.step];
  auto getView = [&]() -> const LeafBindings & { return view; };
  auto failRead = [&]() -> FailureOr<SmallVector<CarriedChunk>> {
    // A failed part read is not stored, so the whole parts' read meets it
    // again.
    [[maybe_unused]] bool wholeFailed = failed(detail());
    assert(wholeFailed && "the whole parts' read fails where one part's does");
    return failure();
  };
  if (step.kind == ProgramOrder::Step::Kind::Edge) {
    FailureOr<const std::optional<CollectivePart> *> part = cache.edgeDetail(
        step.part, placement, getView, cores.edges()[step.part].core);
    if (failed(part))
      return failRead();
    assert(**part && "an identity edge has no event");
    return carries.edgeChunks(***part);
  }
  const KernelCore &core = *cores.kernels()[step.part].core;
  if (core.cost.unit)
    return chunksOf(event, order, cores, carries);
  FailureOr<const KernelPart *> part =
      cache.kernelDetail(step.part, placement, getView, core);
  if (failed(part))
    return failRead();
  return carries.kernelChunks(**part);
}

LogicalResult SearchChunks::assignCarries(
    EventList &events, const LeafPartsView &cores, const Placement &placement,
    const LeafBindings &view, PartCarries &carries, DetailGetter detail,
    function_ref<InFlightDiagnostic()> emitError) {
  for (Event &event : events.events) {
    std::optional<PartKey> part = partKeyOf(event.step, placement);
    // `end` and a piece of a communicating term carry nothing (chunksOf).
    if (!part || event.piece)
      continue;
    const ProgramOrder::Step &step = order.steps[event.step];
    // A unit's terms read their carries from the unit's cache entry; its
    // inner digits are named by the step, so they are keyed by it too. An
    // ordinary kernel's and an edge's are read from its own part.
    const std::optional<CostCache::UnitEntry> *entry =
        step.kind == ProgramOrder::Step::Kind::Kernel
            ? &cores.kernels()[step.part].core->cost.unit
            : nullptr;
    bool unit = entry && entry->has_value();
    // The manifest can't pass an item to the edges a sparse unit's ends
    // lower to, so under overlap=emit they carry nothing. Under
    // overlap=backend nothing is written, so they may still be estimated.
    if (unit && event.term && machine.overlap == Overlap::Emit &&
        isSparseEnd(**entry, *event.term)) {
      event.carries.clear();
      continue;
    }
    // The op's kind and index, without its core key.
    if (fault == PartKeyFault::Carries)
      part->resize(2);
    auto key = std::make_tuple(std::move(*part),
                               event.term ? int64_t(*event.term) : -1,
                               unit ? event.step : 0u);
    auto read = [&]() -> FailureOr<SmallVector<CarriedDigit>> {
      FailureOr<SmallVector<CarriedChunk>> chunks =
          readChunks(event, cores, placement, view, carries, detail);
      if (failed(chunks))
        return failure();
      return llvm::map_to_vector(
          *chunks, [](const CarriedChunk &chunk) { return chunk.digit; });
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

LogicalResult SearchChunks::withPrices(
    const Plan &plan, ArrayRef<unsigned> binding,
    const AxisDecisions &decisions, const LeafPartsView &cores,
    EventList &events, DetailGetter detail,
    function_ref<InFlightDiagnostic()> emitError,
    function_ref<LogicalResult(ChunkLine &, const EventMemory &)> body) {
  ChunkCounters::Cpu &cpu = counters.cpu;
  // The whole parts the pricer reads, read when it is first built. A read
  // that failed has emitted why, once.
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

  // The leaf's bindings, which the carries' and the pricer's reads resolve
  // slots through.
  LeafBindings view = leafBindingsView(decisions);

  // Carries, and the bytes of each event's tile and those held at its point.
  PartCarries carries(program, options.runs.maxChunks);
  EventMemory memory;
  Placement placement;
  {
    CpuTimer timer(cpu.carries);
    placement = placementOf(program, plan, binding);
    if (failed(assignCarries(events, cores, placement, view, carries, detail,
                             emitError)))
      return failure();
    memory = eventMemory(account, plan, events);
  }

  // The pricer reads the whole parts; it is built only for a query the cache
  // can't answer, and its build counts as the query's.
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
  LogicalResult result = body(line, memory);
  if (queried.queryFailedWithError())
    return failure();
  return result;
}

LogicalResult
SearchChunks::estimateWith(ChunkLine &line, const EventMemory &memory,
                           const LeafPartsView &cores, const EventList &events,
                           const CostRecord &simulated,
                           function_ref<InFlightDiagnostic()> emitError,
                           std::optional<ChunkedRollout> &estimated) {
  estimated =
      estimateRollout(events, order, simulated, machine, line, &memory, options,
                      options.screenCoverage(), &counters, study);
  if (served)
    surveyStalls(events, cores, simulated, *estimated);
  if (options.estimate != ChunkEstimate::Check)
    return success();
  FailureOr<JudgedRuns> judged =
      judgeRollout(events, order, simulated, estimated->record.runs, machine,
                   line, &memory, options, emitError, &counters);
  if (failed(judged))
    return failure();
  double estimate = estimated->record.time;
  if (!judged->rounds.empty()) {
    double first = judged->rounds.front().time;
    counters.firstRoundGaps.push_back((estimate - first) / first);
  }
  counters.judgedGaps.push_back((estimate - judged->time) / judged->time);
  LLVM_DEBUG(llvm::dbgs() << "chunk-estimate=check: T_est " << estimate
                          << " judged " << judged->time << " in "
                          << judged->rounds.size() << " rounds\n");
  return success();
}

FailureOr<ChunkedRollout>
SearchChunks::estimate(const Plan &plan, ArrayRef<unsigned> binding,
                       const AxisDecisions &decisions,
                       const LeafPartsView &cores, EventList &events,
                       const CostRecord &simulated, DetailGetter detail,
                       function_ref<InFlightDiagnostic()> emitError) {
  assert(!simulated.infeasible && "only a feasible rollout is estimated");
  std::optional<ChunkedRollout> estimated;
  auto body = [&](ChunkLine &line, const EventMemory &memory) {
    return estimateWith(line, memory, cores, events, simulated, emitError,
                        estimated);
  };
  if (failed(withPrices(plan, binding, decisions, cores, events, detail,
                        emitError, body)))
    return failure();
  return std::move(*estimated);
}

FailureOr<SearchChunks::Credited> SearchChunks::creditThenEstimate(
    const Plan &plan, ArrayRef<unsigned> binding,
    const AxisDecisions &decisions, const LeafPartsView &cores,
    EventList &events, const CostRecord &simulated, DetailGetter detail,
    function_ref<InFlightDiagnostic()> emitError,
    std::optional<std::pair<uint64_t, double>> bestRefined) {
  assert(!simulated.infeasible && simulated.runs.empty() &&
         "a plain, feasible rollout is credited");
  bool check = options.refine == ChunkRefine::Check;
  Credited result;
  auto body = [&](ChunkLine &line, const EventMemory &memory) -> LogicalResult {
    RolloutChunks chunks(events, order, machine, line, &memory, options,
                         std::nullopt);
    CreditedRollout credited = creditedRollout(
        events, simulated, machine, chunks.prices, chunks.options, &counters,
        counters.creditLog.has_value());
    result.creditedTime = credited.time;
    result.triggered =
        !bestRefined ||
        std::make_pair(simulated.overflow, credited.time) < *bestRefined;
    ++counters.refine.plans;
    ++(result.triggered ? counters.refine.triggered : counters.refine.skipped);
    if (counters.creditLog)
      logCredit(credited);
    if (!result.triggered && !check)
      return success();
    // Check mode's estimates of the plans credited mode skips are its own
    // cost: their CPU leaves the parts the total sums for the check part.
    // Their other counts stay, and the chunk prices they cache serve later
    // plans, so check mode's total compares with credited mode's only
    // roughly. A query error in such an estimate fails the search, as it
    // would under always.
    ChunkCounters::Cpu before = counters.cpu;
    if (failed(estimateWith(line, memory, cores, events, simulated, emitError,
                            result.estimated)))
      return failure();
    if (!result.triggered) {
      double logging = counters.cpu.logging;
      double spent = counters.cpu.total() - before.total();
      counters.cpu = before;
      counters.cpu.logging = logging;
      counters.cpu.check += spent;
    }
    if (counters.creditLog)
      logEstimate(credited, result, simulated.overflow, bestRefined);
    return success();
  };
  if (failed(withPrices(plan, binding, decisions, cores, events, detail,
                        emitError, body)))
    return failure();
  return result;
}

void SearchChunks::logCredit(const CreditedRollout &credited) {
  ChunkCounters::CreditLog &log = *counters.creditLog;
  const CreditCounters &walks = credited.credits.counters;
  log.heldChains += credited.heldChains;
  log.heldLoss += credited.heldLoss;
  log.readerCapReaders += credited.readerCapReaders;
  log.readerCapLoss += credited.readerCapLoss;
  log.unlinkedStops += walks.unlinkedStops;
  log.unlinkedWork += walks.unlinkedWork;
  log.sharedPairs += walks.sharedPairs;
  log.sharedCredit += walks.sharedCredit;
  log.heldStallSeconds += credited.heldStallSeconds;
}

void SearchChunks::logEstimate(
    const CreditedRollout &credited, const Credited &result, uint64_t overflow,
    std::optional<std::pair<uint64_t, double>> bestRefined) {
  ChunkCounters::CreditLog &log = *counters.creditLog;
  double estimate = result.estimated->record.time;
  log.plans.push_back({result.creditedTime, estimate,
                       credited.readerCapReaders > 0, credited.memoryTime});
  if (result.triggered)
    return;
  if (!log.bestSkippedEstimate || estimate < *log.bestSkippedEstimate)
    log.bestSkippedEstimate = estimate;
  // A skipped plan beat the best refined one when, at its overflow, its
  // estimate is the less.
  if (overflow == bestRefined->first && estimate < bestRefined->second) {
    double gap = (bestRefined->second - estimate) / bestRefined->second;
    ++log.skippedBetter;
    log.largestSkippedGap = std::max(log.largestSkippedGap, gap);
    log.summedSkippedGap += gap;
  }
}

FailureOr<SearchChunks::Judged>
SearchChunks::judgeFinalist(const Plan &plan, ArrayRef<unsigned> binding,
                            const AxisDecisions &decisions,
                            const LeafPartsView &cores, EventList &events,
                            const CostRecord &simulated, DetailGetter detail,
                            function_ref<InFlightDiagnostic()> emitError) {
  assert(!simulated.infeasible && simulated.runs.empty() &&
         "a finalist is judged from its plain, feasible rollout");
  std::optional<Judged> result;
  auto body = [&](ChunkLine &line, const EventMemory &memory) -> LogicalResult {
    ChunkedRollout proposed =
        estimateRollout(events, order, simulated, machine, line, &memory,
                        options, std::nullopt, &counters, study);
    // Under overlap=emit only the runs that can be written are judged, so
    // the judged time is that of the program written.
    FailureOr<const LeafParts *> parts = failure();
    if (machine.overlap == Overlap::Emit) {
      parts = detail();
      if (failed(parts))
        return failure();
    }
    // The proposals' unwritable runs are counted; later rounds' are not, as
    // they repeat them.
    bool proposals = true;
    auto writable = [&](ArrayRef<ChunkRun> runs) {
      SmallVector<bool> written;
      chunkWrites(events, runs, order, program, **parts, options.runs.maxChunks,
                  &written);
      SmallVector<ChunkRun, 0> kept;
      for (auto [run, isWritten] : llvm::zip_equal(runs, written)) {
        if (isWritten)
          kept.push_back(run);
        else if (proposals)
          ++counters.unwritableRuns;
      }
      proposals = false;
      return kept;
    };
    // Every run proposed is judged, those the model dropped included: the
    // simulation, not the model, decides.
    FailureOr<JudgedRuns> judged =
        judgeRollout(events, order, simulated, proposed.plan.runs, machine,
                     line, &memory, options, emitError, &counters,
                     machine.overlap == Overlap::Emit ? WritableRuns(writable)
                                                      : WritableRuns(),
                     /*largestStall=*/study != nullptr);
    if (failed(judged))
      return failure();
    result = Judged{std::move(proposed), std::move(*judged)};
    return success();
  };
  if (failed(withPrices(plan, binding, decisions, cores, events, detail,
                        emitError, body)))
    return failure();
  return std::move(*result);
}

} // namespace mlir::enzyme::distributed::lns
