#include "src/enzyme_ad/jax/Passes/Distributed/ChunkPricing.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cassert>
#include <variant>

namespace mlir::enzyme::distributed::lns {

ChunkPriceCache::ChunkPriceCache(ChunkCounters &counters, double queryShare,
                                 double leastSeconds)
    : counters(counters), queryShare(queryShare), leastSeconds(leastSeconds) {}

bool ChunkPriceCache::mayQuery(double cpuSoFar) const {
  return counters.querySeconds < std::max(leastSeconds, queryShare * cpuSoFar);
}

ChunkPriceCache::Key ChunkPriceCache::keyOf(PartKey part, const Event &event,
                                            const CarriedDigit &digit) {
  return {std::move(part),
          event.term ? int64_t(*event.term) : -1,
          unsigned(digit.cls.kind),
          digit.cls.index,
          digit.cls.step,
          digit.stride,
          digit.extent};
}

const std::optional<double> *ChunkPriceCache::find(const Key &key) const {
  auto found = answers.find(key);
  return found == answers.end() ? nullptr : &found->second;
}

void ChunkPriceCache::store(Key key, std::optional<double> price,
                            double seconds) {
  ++counters.queries;
  counters.querySeconds += seconds;
  answers.emplace(std::move(key), price);
}

PricedChunkPrices::PricedChunkPrices(
    const EventList &events, ChunkPriceCache &cache,
    std::function<ChunkPricer &()> pricer,
    std::function<PartKey(unsigned event)> partKey,
    ArrayRef<double> outputBytes, double cpuSoFar)
    : events(events), cache(cache), pricer(std::move(pricer)),
      partKey(std::move(partKey)), output(outputBytes), cpuSoFar(cpuSoFar) {}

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
  std::optional<double> atExtent = queried(event, digit);
  if (!atExtent)
    return std::nullopt;
  if (digit.extent == largest)
    return *atExtent;
  return chordPrice(whole(event), *atExtent, digit.extent, largest);
}

std::optional<double> PricedChunkPrices::queried(unsigned event,
                                                 const CarriedDigit &digit) {
  auto pair = std::make_tuple(event, unsigned(digit.cls.kind), digit.cls.index,
                              digit.cls.step, digit.stride, digit.extent);
  if (auto found = seen.find(pair); found != seen.end())
    return found->second;
  ChunkCounters &counters = cache.getCounters();
  auto remember = [&](std::optional<double> price) {
    if (!price)
      ++counters.refusedUnpriced;
    seen.emplace(pair, price);
    return price;
  };

  const Event &whole = events.events[event];
  ChunkPriceCache::Key key =
      ChunkPriceCache::keyOf(partKey(event), whole, digit);
  if (const std::optional<double> *stored = cache.find(key)) {
    ++counters.cacheHits;
    return remember(*stored);
  }
  if (!cache.mayQuery(cpuSoFar))
    return remember(std::nullopt);

  double start = processSeconds();
  FailureOr<ChunkPrice> price = pricer().perChunk(whole, digit, true);
  double seconds = processSeconds() - start;
  if (failed(price)) {
    queryFailed = true;
    cache.store(std::move(key), std::nullopt, seconds);
    return remember(std::nullopt);
  }
  const std::optional<KernelCost> &cost =
      std::get<KernelChunkPrice>(*price).queried;
  assert(cost && "a kernel chunk priced with the query holds it");
  cache.store(std::move(key), cost->latency, seconds);
  return remember(cost->latency);
}

EventMemory eventMemory(const MemoryAccount &account, const Plan &plan,
                        const EventList &events) {
  llvm::DenseMap<unsigned, double> tileOfStep;
  ArrayRef<MemoryAccount::Tensor> tensors = account.getTensors();
  for (const MemoryAccount::KernelReads &reads : account.getKernelReads()) {
    double bytes = 0;
    for (unsigned result : reads.results)
      bytes += account.tile(plan, tensors[result].bytes, tensors[result].axes);
    tileOfStep[reads.step] = bytes;
  }
  for (const MemoryAccount::Copy &copy : account.getCopies())
    tileOfStep[copy.step] = account.tile(plan, copy.bytes, copy.axes);

  SmallVector<double> held = account.held(plan);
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
