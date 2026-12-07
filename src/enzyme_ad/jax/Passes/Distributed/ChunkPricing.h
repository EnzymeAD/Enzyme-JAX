#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H

// Chunk prices for planning runs (ChunkRuns.h) read from the cost backend
// through ChunkPricer (ChunkClasses.h), and the bytes a run's splits and joins
// copy and hold, read from the memory account (LnsMemory.h).
//
// A kernel chunk's price is the chord in 1/k (chordPrice) along the kernel's
// chunk line: the whole kernel c1 and its chunk at the largest count K its
// digit allows within max-chunks, c_K. Both ends are read on one rung of the
// cost ladder (ChunkLine), so a chunk is never judged against a whole priced
// by another model, and the chord is taken as exact. c_K is used as queried:
// a backend may price a chunk below c1 / K, and that price is kept.
//
// A part needs one query per carried digit, whatever counts candidates try.
// Queries are cached for the life of a search by part key: equal keys price
// equal chunks, across rollouts and plans.

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkModel.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <tuple>

namespace mlir::enzyme::distributed::lns {

// A search's chunk queries: each answer by part key, term, digit and count,
// and each unit's plan laid out again by the unit's part key. Counts its
// queries, their CPU seconds and its hits in `counters`, and the study's
// figures in `study` when there is one.
class ChunkPriceCache {
public:
  explicit ChunkPriceCache(ChunkCounters &counters,
                           ChunkStudy *study = nullptr);

  // A part key with the event's term (-1 for none), the digit and the count.
  using Key = std::tuple<PartKey, int64_t, CarriedDigit::Key, unsigned>;
  static Key keyOf(PartKey part, const Event &event, const CarriedDigit &digit,
                   unsigned count);

  // One query's answer: the chunk's price, none when the backend refused it,
  // the kind's base case refused the chunk at its count (`refusedAtCount`),
  // or the query failed with an error. Every answer is kept, so that no later
  // rollout runs the query again.
  struct Answer {
    std::optional<double> price;
    bool refusedAtCount = false;
  };
  // The answer stored at `key`; null when nothing is stored.
  const Answer *find(const Key &key) const;
  void store(Key key, Answer answer, double seconds);

  // The plan of the unit whose part key is `part` laid out again, by `build`
  // on first need. Its seconds count as query seconds.
  //
  // A layout points at its unit's body op (DerivationUnit::op,
  // PlacedSegmentPlan::op), so the ops of the program the layouts were built
  // from must outlive the cache. The search's parts read the ops of its
  // prepared program, which live as long as the search (SearchChunks).
  const UnitLayout &layout(const PartKey &part,
                           function_ref<std::unique_ptr<UnitLayout>()> build);

  ChunkCounters &getCounters() { return counters; }
  ChunkStudy *getStudy() { return study; }

private:
  ChunkCounters &counters;
  ChunkStudy *study;
  std::map<Key, Answer> answers;
  std::map<PartKey, std::unique_ptr<UnitLayout>> layouts;
};

// Where a chunk line's two ends come from: one rung of the cost ladder, or a
// model of a backend that streams.
class ChunkLine {
public:
  // The whole kernel and its chunk at the largest count, both on one rung.
  struct Ends {
    double whole;
    double largestChunk;
  };
  virtual ~ChunkLine() = default;
  // The ends of kernel event `event`'s line along `digit` at `largest`
  // chunks; none when the chunk has no price, so the event carries nothing
  // for planning.
  virtual std::optional<Ends> ends(unsigned event, const CarriedDigit &digit,
                                   unsigned largest) = 0;
  // Whether the line exists: false when the kernel's base case refuses the
  // chunk at `largest` (ChunkPrices::carriesAt).
  virtual bool carriesAt(unsigned event, const CarriedDigit &digit,
                         unsigned largest) {
    return true;
  }
};

// Both ends on the mesh's own cost backend, the one rung there is. A tiered
// backend with cheaper rungs would take this line's place, pricing both ends
// of a chunk line on its cheapest rung. The whole is the event's own price,
// which that backend gave, so the ratio applied to it is 1. The chunk is one
// query at the largest count, through the cache.
//
// The pricer and part keys are read on first need: the pricer only for a
// query the cache can't answer.
class SingleRungLine : public ChunkLine {
public:
  // `pricer` gives a ChunkPricer of the parts `events` were built from, or
  // null, with an error emitted, when those parts can't be read; `partKey`
  // gives each kernel event's part key, which names the part's op as well as
  // what its price reads, since the cache holds every op's answers.
  SingleRungLine(const EventList &events, ChunkPriceCache &cache,
                 std::function<ChunkPricer *()> pricer,
                 std::function<PartKey(unsigned event)> partKey);

  std::optional<Ends> ends(unsigned event, const CarriedDigit &digit,
                           unsigned largest) override;
  bool carriesAt(unsigned event, const CarriedDigit &digit,
                 unsigned largest) override;

  // Whether a query, or reading the parts for one, failed with an error
  // emitted. A refusal by the backend is not a failure.
  bool queryFailedWithError() const { return queryFailed; }

private:
  // The chunk's query in `largest` through the cache.
  ChunkPriceCache::Answer queried(unsigned event, const CarriedDigit &digit,
                                  unsigned largest);

  const EventList &events;
  ChunkPriceCache &cache;
  std::function<ChunkPricer *()> pricer;
  std::function<PartKey(unsigned event)> partKey;
  bool queryFailed = false;
  // This rollout's answers by event and digit, so a lookup and the counters
  // see each pair once.
  std::map<std::pair<unsigned, CarriedDigit::Key>, ChunkPriceCache::Answer>
      seen;
};

// The line of a backend that streams a kernel by itself (overlap=backend,
// Neuron): the program emits no chunk, so nothing is queried, and a chunk's
// kernel time is the whole's share, c1 / K at the far end, which the chord
// carries to c1 / k at every count. This models the backend's own streaming
// until multi-chip Neuron calibration can price its chunks; until then it
// can't show a kernel that subdividing harms.
class WholeShareLine : public ChunkLine {
public:
  explicit WholeShareLine(const EventList &events) : events(events) {}

  std::optional<Ends> ends(unsigned event, const CarriedDigit &digit,
                           unsigned largest) override;

private:
  const EventList &events;
};

// The ChunkPrices of one rollout:
// - c1 is a kernel event's seconds, and B its touched bytes;
// - c_K is c1 times the ratio of `line`'s two ends, the chunk to the whole on
//   one rung;
// - a tile's bytes are given per event (eventMemory).
class PricedChunkPrices : public ChunkPrices {
public:
  // `outputBytes` is per event.
  PricedChunkPrices(const EventList &events, ChunkLine &line,
                    llvm::ArrayRef<double> outputBytes);

  double whole(unsigned event) override;
  std::optional<double> largestChunk(unsigned event, const CarriedDigit &digit,
                                     unsigned largest) override;
  bool carriesAt(unsigned event, const CarriedDigit &digit,
                 unsigned largest) override;
  double memoryBytes(unsigned event) override;
  double outputBytes(unsigned event) override;

private:
  const EventList &events;
  ChunkLine &line;
  llvm::ArrayRef<double> output;
};

// The bytes of each event's tile and those held at its point, under the legal
// `plan`, from the memory account `account` of the program order `events`
// were built in:
// - a kernel event's tile is its step's results' tiles together, and a
//   communication event's its edge's output tile, none where it is written
//   into a donated argument's buffer; a unit's terms and pieces each take
//   their step's whole result, an upper bound;
// - an event is at the first point at or after its step, as an edge's copy is
//   first held at the point after it;
// - the held bytes leave out kernel buffers, which exist only while their
//   kernel runs and shrink when it is cut into chunks.
struct EventMemory {
  llvm::SmallVector<double> outputBytes, held;
};
EventMemory eventMemory(const MemoryAccount &account, const Plan &plan,
                        const EventList &events);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKPRICING_H
