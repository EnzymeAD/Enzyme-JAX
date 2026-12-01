#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H

// Chunk prices for planning runs (ChunkRuns.h) read from the cost backend
// through ChunkPricer (ChunkClasses.h), and the bytes a run's splits and joins
// copy and hold, read from the memory account (LnsMemory.h).
//
// A kernel chunk's price is a chord in 1/k through the kernel's whole price
// c1 and one query at the largest count K its digit allows (chordPrice), so a
// part needs one query per class digit, whatever the counts candidates try.
// Queries are cached for the life of a search by part key: equal keys price
// equal chunks, across rollouts and plans. Queries can be expensive (a
// backend that compiles), so new ones stop once their CPU passes a share of
// the search's; an item without a price then carries nothing, which refuses
// its runs rather than guessing a price that would steer the search toward
// stalls.

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <tuple>

namespace mlir::enzyme::distributed::lns {

// A search's chunk queries: each answer by part key, term and digit, and the
// budget for new ones. Counts its queries, their CPU seconds and its hits in
// `counters`.
class ChunkPriceCache {
public:
  // New queries stop once their CPU seconds pass `queryShare` of the
  // search's CPU so far, and at least `leastSeconds`.
  explicit ChunkPriceCache(ChunkCounters &counters, double queryShare = 0.10,
                           double leastSeconds = 10.0);

  // Whether a new query may start once the search has used `cpuSoFar` CPU
  // seconds.
  bool mayQuery(double cpuSoFar) const;

  // A part key with the event's term (-1 for none), and the digit's class
  // kind, index and step, stride and extent.
  using Key = std::tuple<PartKey, int64_t, unsigned, unsigned, unsigned,
                         uint64_t, uint64_t>;
  static Key keyOf(PartKey part, const Event &event, const CarriedDigit &digit);

  // The answer stored at `key`: one chunk's queried price at the digit's
  // extent, none when the backend refused it or the query failed with an
  // error, so that no later rollout runs it again. Null when nothing is
  // stored.
  const std::optional<double> *find(const Key &key) const;
  void store(Key key, std::optional<double> price, double seconds);

  ChunkCounters &getCounters() { return counters; }

private:
  ChunkCounters &counters;
  double queryShare;
  double leastSeconds;
  std::map<Key, std::optional<double>> answers;
};

// The ChunkPrices of one rollout, priced through the cost backend.
// - c1 is a kernel event's seconds, and B its touched bytes.
// - c_K is read from the query at the digit's own extent E, through the
//   cache: when E is above the largest count K, the chord through c1 and the
//   query gives c_K at K. ChunkPricer queries at the digit's extent, and a
//   digit of an extent above max-chunks is chunked by a prefix of it.
// - A tile's bytes are given per event (eventMemory).
// The pricer and part keys are read on first need: the pricer only for a
// query the cache can't answer.
class PricedChunkPrices : public ChunkPrices {
public:
  // `pricer` gives a ChunkPricer of the parts `events` were built from, and
  // `partKey` each kernel event's part key, which names the part's op as well
  // as what its price reads, since the cache holds every op's answers.
  // `outputBytes` is per event. `cpuSoFar` is the search's CPU seconds when
  // the rollout began.
  PricedChunkPrices(const EventList &events, ChunkPriceCache &cache,
                    std::function<ChunkPricer &()> pricer,
                    std::function<PartKey(unsigned event)> partKey,
                    llvm::ArrayRef<double> outputBytes, double cpuSoFar);

  double whole(unsigned event) override;
  std::optional<double> largestChunk(unsigned event, const CarriedDigit &digit,
                                     unsigned largest) override;
  double memoryBytes(unsigned event) override;
  double outputBytes(unsigned event) override;

  // Whether a query failed with an error emitted. A refusal by the backend
  // is not a failure.
  bool queryFailedWithError() const { return queryFailed; }

private:
  // One chunk's queried price at `digit`'s extent through the cache; none
  // when it is refused or the budget has run out.
  std::optional<double> queried(unsigned event, const CarriedDigit &digit);

  const EventList &events;
  ChunkPriceCache &cache;
  std::function<ChunkPricer &()> pricer;
  std::function<PartKey(unsigned event)> partKey;
  llvm::ArrayRef<double> output;
  double cpuSoFar;
  bool queryFailed = false;
  // This rollout's answers by event and digit (class kind, index and step,
  // stride, extent), so a lookup and the counters see each pair once.
  std::map<
      std::tuple<unsigned, unsigned, unsigned, unsigned, uint64_t, uint64_t>,
      std::optional<double>>
      seen;
};

// The bytes of each event's tile and those held at its point, under the legal
// `plan`, from the memory account `account` of the program order `events`
// were built in:
// - a kernel event's tile is its step's results' tiles together, and a
//   communication event's its edge's output tile; a unit's terms and pieces
//   each take their step's whole result, an upper bound;
// - an event is at the first point at or after its step, as an edge's copy is
//   first held at the point after it.
struct EventMemory {
  llvm::SmallVector<double> outputBytes, held;
};
EventMemory eventMemory(const MemoryAccount &account, const Plan &plan,
                        const EventList &events);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H
