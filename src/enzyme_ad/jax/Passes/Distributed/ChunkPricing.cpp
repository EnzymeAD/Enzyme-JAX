#include "src/enzyme_ad/jax/Passes/Distributed/ChunkPricing.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cassert>
#include <variant>

#define DEBUG_TYPE "distributed-chunk-pricing"

namespace mlir::enzyme::distributed::lns {

ChunkPriceCache::ChunkPriceCache(ChunkCounters &counters, ChunkStudy *study)
    : counters(counters), study(study) {}

ChunkPriceCache::Key ChunkPriceCache::keyOf(PartKey part, const Event &event,
                                            const CarriedDigit &digit,
                                            unsigned count) {
  return {std::move(part), event.term ? int64_t(*event.term) : -1, digit.key(),
          count};
}

const ChunkPriceCache::Answer *ChunkPriceCache::find(const Key &key) const {
  auto found = answers.find(key);
  return found == answers.end() ? nullptr : &found->second;
}

void ChunkPriceCache::store(Key key, Answer answer, double seconds) {
  ++counters.queries;
  counters.cpu.queries += seconds;
  answers.emplace(std::move(key), answer);
}

const UnitLayout &
ChunkPriceCache::layout(const PartKey &part,
                        function_ref<std::unique_ptr<UnitLayout>()> build) {
  std::unique_ptr<UnitLayout> &layout = layouts[part];
  if (!layout) {
    double start = processSeconds();
    layout = build();
    double seconds = processSeconds() - start;
    LLVM_DEBUG(llvm::dbgs()
               << "unit layout: laid out again in " << seconds << " s\n");
    ++counters.unitLayouts;
    counters.layoutSeconds += seconds;
    counters.cpu.queries += seconds;
  }
  return *layout;
}

SingleRungLine::SingleRungLine(const EventList &events, ChunkPriceCache &cache,
                               std::function<ChunkPricer *()> pricer,
                               std::function<PartKey(unsigned event)> partKey)
    : events(events), cache(cache), pricer(std::move(pricer)),
      partKey(std::move(partKey)) {}

std::optional<ChunkLine::Ends> SingleRungLine::ends(unsigned event,
                                                    const CarriedDigit &digit,
                                                    unsigned largest) {
  std::optional<double> chunk = queried(event, digit, largest).price;
  if (!chunk)
    return std::nullopt;
  return Ends{std::get<KernelEvent>(events.events[event].body).seconds, *chunk};
}

bool SingleRungLine::carriesAt(unsigned event, const CarriedDigit &digit,
                               unsigned largest) {
  return !queried(event, digit, largest).refusedAtCount;
}

ChunkPriceCache::Answer SingleRungLine::queried(unsigned event,
                                                const CarriedDigit &digit,
                                                unsigned largest) {
  auto pair = std::make_pair(event, digit.key());
  if (auto found = seen.find(pair); found != seen.end())
    return found->second;
  ChunkCounters &counters = cache.getCounters();
  // A chunk refused at its count drops the item's carry; it is not an item
  // without a price.
  auto remember = [&](ChunkPriceCache::Answer answer) {
    if (!answer.price && !answer.refusedAtCount)
      ++counters.refusedUnpriced;
    seen.emplace(pair, answer);
    return answer;
  };

  const Event &whole = events.events[event];
  PartKey part = partKey(event);
  ChunkPriceCache::Key key =
      ChunkPriceCache::keyOf(part, whole, digit, largest);
  if (const ChunkPriceCache::Answer *stored = cache.find(key)) {
    ++counters.cacheHits;
    return remember(*stored);
  }

  // A pricer that can't be built has emitted why. No query ran, so the
  // answer is neither kept in the cache nor counted as unpriced.
  ChunkPricer *chunkPricer = pricer();
  if (!chunkPricer) {
    queryFailed = true;
    return seen.emplace(pair, ChunkPriceCache::Answer{}).first->second;
  }
  const UnitLayout *layout = nullptr;
  if (chunkPricer->readsUnitLayout(whole))
    layout =
        &cache.layout(part, [&] { return chunkPricer->layOutUnit(whole); });
  double start = processSeconds();
  FailureOr<ChunkPrice> price =
      chunkPricer->perChunk(whole, digit, largest, layout);
  double seconds = processSeconds() - start;
  if (failed(price)) {
    queryFailed = true;
    cache.store(std::move(key), {}, seconds);
    return remember({});
  }
  const KernelChunkPrice &chunk = std::get<KernelChunkPrice>(*price);
  const std::optional<double> &latency = chunk.queried.latency;
  ChunkPriceCache::Answer answer{latency, chunk.refusedAtCount};
  cache.store(std::move(key), answer, seconds);
  if (ChunkStudy *study = cache.getStudy()) {
    double c1 = std::get<KernelEvent>(whole.body).seconds;
    study->addPair(allowedChunkCounts(digit, largest).size(),
                   chunk.queried.cached, chunk.refusedAtCount,
                   latency && c1 > 0 ? std::optional<double>(
                                           chordWidth(c1, *latency, largest))
                                     : std::nullopt);
  }
  return remember(answer);
}

std::optional<ChunkLine::Ends> WholeShareLine::ends(unsigned event,
                                                    const CarriedDigit &digit,
                                                    unsigned largest) {
  double whole = std::get<KernelEvent>(events.events[event].body).seconds;
  return Ends{whole, whole / largest};
}

PricedChunkPrices::PricedChunkPrices(const EventList &events, ChunkLine &line,
                                     ArrayRef<double> outputBytes)
    : events(events), line(line), output(outputBytes) {}

bool PricedChunkPrices::carriesAt(unsigned event, const CarriedDigit &digit,
                                  unsigned largest) {
  return line.carriesAt(event, digit, largest);
}

double PricedChunkPrices::whole(unsigned event) {
  return std::get<KernelEvent>(events.events[event].body).seconds;
}

double PricedChunkPrices::memoryBytes(unsigned event) {
  return std::get<KernelEvent>(events.events[event].body).touchedBytes;
}

double PricedChunkPrices::outputBytes(unsigned event) {
  return output.empty() ? 0 : output[event];
}

std::optional<double> PricedChunkPrices::largestChunk(unsigned event,
                                                      const CarriedDigit &digit,
                                                      unsigned largest) {
  assert(digit.extent % largest == 0 &&
         "the largest count is a prefix of the digit");
  std::optional<ChunkLine::Ends> ends = line.ends(event, digit, largest);
  if (!ends)
    return std::nullopt;
  // The chunk-to-whole ratio on the line's rung, applied to the whole's own
  // price; the chunk itself when the line's whole is that price.
  double own = whole(event);
  if (ends->whole == own)
    return ends->largestChunk;
  return ends->largestChunk * (own / ends->whole);
}

EventMemory eventMemory(const MemoryAccount &account, const Plan &plan,
                        const EventList &events) {
  llvm::DenseMap<unsigned, double> tileOfStep;
  ArrayRef<MemoryAccount::Tensor> tensors = account.getTensors();
  for (const MemoryAccount::KernelReads &reads : account.getKernelReads()) {
    double bytes = 0;
    for (auto [source, passedThrough] :
         llvm::zip_equal(reads.results, reads.passedThrough)) {
      if (passedThrough)
        continue;
      const MemoryAccount::Tensor &tensor = tensors[source.index];
      bytes += account.tile(plan, tensor.bytes, tensor.axes);
    }
    tileOfStep[reads.step] = bytes;
  }
  for (const MemoryAccount::Copy &copy : account.getCopies())
    tileOfStep[copy.step] =
        copy.returned == MemoryAccount::Copy::Returned::Donated
            ? 0
            : account.tile(plan, copy.bytes, copy.axes);

  SmallVector<double> held = account.held(plan, /*withBuffers=*/false);
  ArrayRef<unsigned> points = account.getPointSteps();
  assert(llvm::is_sorted(points) && "points are in program order");
  EventMemory memory;
  for (const Event &event : events.events) {
    memory.outputBytes.push_back(tileOfStep.lookup(event.step));
    unsigned point = llvm::lower_bound(points, event.step) - points.begin();
    assert(point < points.size() && "`end`, the last step, is a point");
    memory.held.push_back(held[point]);
  }
  return memory;
}

} // namespace mlir::enzyme::distributed::lns
