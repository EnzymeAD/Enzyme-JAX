#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKRUNS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKRUNS_H

// Chunk runs proposed at the stalls of a rollout: where the device waits on a
// collective, the work beside it is split into chunks along a digit every item
// carries (CarriedDigit), so the collective's chunks overlap the work's.
//
// - Stalls are read from a simulation's start and finish times (findStalls).
// - At each stall, largest first, candidates of three shapes are grown by
//   work to a budget: the producer side (the collective's supplier and the
//   kernels before it), the consumer side (the stalled operator and the
//   kernels after it), and both. Each is scored by `g`, how much earlier the
//   device is free after the run in a local model against the simulation's
//   frozen times (planRuns).
// - The best candidate becomes a run, or merges into a run that uses the same
//   carried digit of an item they share; no item is ever chunked more than
//   `maxChunks` times.
// - `expand` turns runs into the sub-events of their chunks, in the order the
//   IR's chunk expansion emits them (ChunkExpansion.h).
//
// Plain C++ over the rollout's event lists, so it is tested on synthetic lists
// through `distributed-test-chunk-runs`. Times are nanoseconds.

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace mlir::enzyme::distributed::lns {

struct CostRecord;

// The start and finish of every event in one simulation, by event index,
// whether it is on the simulation's critical path, and the event it last
// waited behind for a link (see SimResult::heldBehind).
struct FrozenTimes {
  llvm::SmallVector<double> start, finish;
  llvm::SmallVector<bool> critical;
  llvm::SmallVector<std::optional<unsigned>> heldBehind;
};

// The times of `record`, a rollout of a list of `eventCount` events.
FrozenTimes frozenTimes(const CostRecord &record, unsigned eventCount);

struct ExpandedList;

// The times of the `originalCount` events `expanded` was expanded from, read
// from `record`, its rollout: an event in chunks starts with its first chunk
// and finishes with its last, or with its join when its tile is joined. An
// event is critical when it, one of its chunks or its join is. It waited
// behind the original of the first holder outside it on the chain of hold
// edges from its last chunk to finish (chunks queued behind sibling chunks).
// Stalls read from these times are on the list's own events, so runs proposed
// at them chunk no sub-event.
FrozenTimes collapseTimes(const ExpandedList &expanded,
                          const CostRecord &record, unsigned originalCount);

// The chain a stalled collective queued behind for a link, by what could
// move it. Reported only; no run is planned from it.
//
// A holder takes the first kind that applies in the order AtTimeZero,
// HeldBySchedule, ReadJoins or ReadApart, LeftToSchedule; else it is Unread.
enum class HolderKind {
  // The stalled operator reads the holder's chain, as a co-stall that can
  // join a run (coStallCanJoin).
  ReadJoins,
  // The stalled operator reads the holder's chain, which can't join a run
  // there.
  ReadApart,
  // No other kind applies: a chain the stalled operator doesn't read, with
  // too little slack for the schedule to hold it.
  Unread,
  // The chain's head has neither a supplier nor an issue point: it is
  // released when the program starts.
  AtTimeZero,
  // The chain's head has an issue point: a schedule held it.
  HeldBySchedule,
  // The chain's first kernel reader starts at least the schedule's hold
  // margin of the chain's own time after the chain finishes, or nothing reads
  // it: it had the slack at which R3 starts a hold (ScheduleOptions::
  // holdMargin), so the schedule's order is what would free its link.
  LeftToSchedule,
};

// "read, joins", "read, apart", "unread", "at time zero", "held by schedule"
// or "left to schedule", as the debug passes print it.
llvm::StringRef describeHolderKind(HolderKind kind);

// An operator that waited on a collective after the operator before it
// finished at t0.
//
// Its wait has two parts:
// - the wait on dependencies, while the collective's own chain is under way;
// - the wait on resources, while that chain was queued for a link behind
//   another collective, the holder.
// The two sum to at most W = finish(input) - max(t0, finish(y)), with y the
// operator's latest input outside the input's chain and every chain the hold
// walk went through to the holder.
struct Stall {
  // The kernel event that waited.
  unsigned op;
  // Its input event that finished last: the last step of a collective's
  // chain.
  unsigned input;
  // Its input that finished second last, when that finished at least the
  // threshold after t0.
  std::optional<unsigned> coStall;
  // E: the operator's start less t0, the whole wait however it arose.
  double seconds;
  // E_e, the wait on dependencies: what hiding `input` alone can recover,
  // since the operator still waits for the co-stall whole:
  // finish(input) - max(t0, finish(coStall)), at most the chain's own time
  // (each step's aloneSeconds).
  double waitOnDependencies;
  // E', what a run at the stall can recover: E when the co-stall can join a
  // run (its chain carries a digit continuing into the operator's), else E_e.
  // Only E_e is capped at the chain's own time, so a fan-in E' still counts
  // any time the chains queued behind other collectives.
  double recoverable;
  // Whether `input`, or a co-stall that can join a run, is on the
  // simulation's critical path.
  bool critical;

  // The chain the wait on resources comes down to (findStalls' hold walk).
  struct Holder {
    // The communication event the walk stopped at.
    unsigned event;
    HolderKind kind;
    // The hold edges walked, and whether the walk reached its limit while
    // the holder's chain still waited for a link.
    unsigned holdEdges;
    bool walkCapped;
  };
  // None when no step of the input's chain waited for a link.
  std::optional<Holder> holder;
  // W less the chain's own time, at least 0, when there is a holder; else 0.
  double waitOnResources = 0;
};

// How a run's splits and joins are priced. Either way a split or join counts
// its tile's bytes in the memory-held check.
enum class SplitJoinCharge {
  // No device time or memory traffic: assumes the split or join fuses away,
  // which the scorer does not model. Shows how much of a plan's chunking the
  // copies' cost decides.
  Free,
  // One memory pass each, 2 bytes / M: the emitted program's slices and
  // concatenates are copies to the scorer.
  Pass,
};

// "free" or "pass"; nullopt for any other text.
std::optional<SplitJoinCharge> parseSplitJoinCharge(llvm::StringRef text);

struct ChunkRunOptions {
  // The most chunks any event is emitted in.
  unsigned maxChunks = 8;
  // The most kernel items a candidate takes on one side of its collective.
  unsigned runReach = 8;
  // The most hold edges findStalls walks to a stall's holder. Untuned.
  unsigned holdEdges = 4;
  // The most list events a candidate's window may span for planning to score
  // it (planRuns). Untuned.
  unsigned windowEvents = 256;
  // How splits and joins are priced.
  SplitJoinCharge splitJoin = SplitJoinCharge::Pass;
};

// The stalls of `events` as `times` ran them, in event order. The threshold is
// the machine's launch latency. An operator counts when it waited at least
// the threshold and its last input
// - is a collective whose every step carries a digit, and
// - has a wait on dependencies of at least the threshold, or a co-stall
//   whose chain carries a digit continuing into a digit of the operator that
//   the input's chain continues into too (CarriedDigit's names).
// An input finishing within the threshold of t0 is not a co-stall, so it
// changes nothing. Without `carriedOnly`, the input's chain need carry no
// digit, which only a survey of stalls no run can serve wants.
//
// A chain a schedule held (an issue point on its first step) had slack, so it
// is never a co-stall, and under `carriedOnly` an operator whose last input is
// held has no stall. Without `carriedOnly` the survey still sees held inputs.
//
// The holder is found by walking hold edges (FrozenTimes::heldBehind): from
// the latest step of the input's chain that waited for a link to what it
// waited behind, then from each holder the same way along its chain up to
// it, until a chain none of whose steps waited, an edge back into a chain the
// walk has been through (the input's own included), or `holdEdges` (at
// least 1) edges.
llvm::SmallVector<Stall>
findStalls(const EventList &events, const FrozenTimes &times,
           const Machine &machine, bool carriedOnly = true,
           unsigned holdEdges = ChunkRunOptions().holdEdges);

// "resources <wait> behind <holder> (<kind>)", then " hold edges <n>" when
// the walk took more than one and " capped" when it was capped: a stall's
// wait on resources as the debug passes print it, for a stall with a holder.
std::string
describeWaitOnResources(const Stall &stall,
                        llvm::function_ref<std::string(unsigned)> eventName);

// Which stalls are served. Every stall must be significant: its E' must
// exceed `leastCost` of it (leastRunCost), what the cheapest run there could
// cost, since no run recovers more than its E'. With a `coverage`, as in a
// search, two cuts come first, cheapest first:
// - a stall whose collective, and co-stall that can join a run, are off the
//   simulation's critical path is skipped: a later operator waits on something
//   a run there doesn't move, and absorbs the gain;
// - the rest are taken largest E' first, until the stalls left sum to less
//   than `coverage` of `plainTime`, the simulated time, so the estimate loses
//   at most that share of the time. Significance is tested only on the
//   stalls taken, which planning would price anyway.
// No count caps the stalls served: one large stall is served however many
// small ones follow it, and many large ones are all served.
struct ScreenedStalls {
  enum class Outcome { Served, Insignificant, OffCritical, BelowCoverage };
  // The stalls served, largest E' first, ties in event order.
  llvm::SmallVector<Stall> served;
  // Per stall screened, in its order.
  llvm::SmallVector<Outcome> outcomes;

  unsigned count(Outcome outcome) const;
};
ScreenedStalls
screenStalls(llvm::ArrayRef<Stall> stalls, double plainTime,
             std::optional<double> coverage,
             llvm::function_ref<double(const Stall &)> leastCost);

// "served", "insignificant", "off critical" or "below coverage", as the debug
// passes print it.
llvm::StringRef describeOutcome(ScreenedStalls::Outcome outcome);

// The summed E (Stall::seconds) of the stalls of `events` as `times` ran
// them whose last input is a chain a schedule held: those findStalls leaves
// out, as the chain had slack.
double heldStallSeconds(const EventList &events, const FrozenTimes &times,
                        const Machine &machine);

// L: the summed latencies of the collective chain ending at the
// communication event `last`.
double chainLatency(const EventList &events, unsigned last);

// The least gain that counts as positive on a program that takes `time`:
// anything smaller is rounding noise from summing event times. A run's gain,
// the model's credit beyond its overhead and the rise its removal causes
// are all held to it.
inline double leastPositiveGain(double time) { return 1e-9 * time; }

// What planning reads per event: kernel prices whole and in chunks, and the
// bytes of the tile a split or join covers. Events are indices into the list
// being planned.
class ChunkPrices {
public:
  virtual ~ChunkPrices() = default;
  // c1: the kernel's whole price, the work a budget counts.
  virtual double whole(unsigned event) = 0;
  // c_K: one chunk of the kernel along `digit` in `largest` chunks, the
  // largest count the digit allows; none when it has no price, in which case
  // the event carries nothing for planning.
  virtual std::optional<double>
  largestChunk(unsigned event, const CarriedDigit &digit, unsigned largest) = 0;
  // Whether the kernel event `event` carries `digit` in `largest` chunks. A
  // unit's term is recorded as carrying a digit its kind's base case admits
  // whole; one whose base case refuses the digit's major part at `largest`
  // doesn't carry it, so a run's walk stops before it.
  virtual bool carriesAt(unsigned event, const CarriedDigit &digit,
                         unsigned largest) = 0;
  // B: the kernel's memory traffic.
  virtual double memoryBytes(unsigned event) = 0;
  // The bytes of the tile the event writes: what a split or join of it holds,
  // and copies when charged.
  virtual double outputBytes(unsigned event) = 0;
};

// The least any run at `stall` could cost, which the stall's E' must exceed
// for a run there to gain: the device overhead of the smallest run of each
// shape there, at its digit's smallest count, the least over the shapes and the
// chain's digits:
// - producer only: the supplier's chunks beyond its whole price, and the join
//   of the collective's output, which the operator reads whole;
// - consumer only: the operator's chunks beyond its whole price, and the
//   split of the supplier's output, which the collective reads in chunks;
// - two-sided: both kernels' chunks beyond their whole prices, with no split
//   or join forced.
// A forced split or join counts only as `options.splitJoin` charges it.
// A shape counts only where planning could start it (the kernel carries the
// digit at its largest count, has a price and is in the operator's section).
// The overhead is taken as 0 when it is negative or no shape counts. Items
// deeper in a run add their own overhead, so a longer run costs more, as long
// as no chord there has a negative width. Claims by other runs are ignored,
// which only lowers the bound. Reads chunk prices for the two kernels, as
// planning does for every candidate.
double leastRunCost(const EventList &events, const Stall &stall,
                    ChunkPrices &prices, const Machine &machine,
                    const ChunkRunOptions &options,
                    llvm::ArrayRef<unsigned> sections = {});

// The chunk counts a run of `digit` may take (chunkCounts of its extent); the
// last is the largest count, at which c_K is read.
llvm::SmallVector<unsigned> allowedChunkCounts(const CarriedDigit &digit,
                                               unsigned maxChunks);

// The chunk digits of a run of `digit` (chunkDigits of its extent), whose
// prefix products are allowedChunkCounts.
llvm::SmallVector<unsigned> allowedChunkDigits(const CarriedDigit &digit,
                                               unsigned maxChunks);

// The price of one chunk in `k`, on the chord in 1/k through the whole price
// `whole` (k = 1) and `largestChunk`, one chunk's price in `largest`. The
// chord is taken as exact, and `largestChunk` as queried: a backend may price
// a chunk below whole / largest (a smaller kernel can run more efficiently
// than its share of the larger), and that price is kept.
double chordPrice(double whole, double largestChunk, unsigned largest,
                  unsigned k);

// The chord's width, largest * largestChunk / whole - 1: the device time
// running `largest` chunks adds, as a fraction of the whole. `whole` must be
// positive. The width may be negative, when the chunks together cost less
// than the whole. Logged, never decided on.
double chordWidth(double whole, double largestChunk, unsigned largest);

// Prices fixed per event, for tests: c1 is a kernel event's own seconds, B its
// touched bytes, and c_K and the output bytes are set by hand. c_K defaults to
// c1 / K, the price of a kernel linear in its tile. A pair set as refused at
// its largest count is not carried and has no price. Counts the distinct
// (event, digit) pairs asked for c_K.
class FixedChunkPrices : public ChunkPrices {
public:
  explicit FixedChunkPrices(const EventList &events);
  void setLargestChunk(unsigned event, double seconds);
  void setOutputBytes(unsigned event, double bytes);
  void setRefusedAtCount(unsigned event, const CarriedDigit &digit);

  double whole(unsigned event) override;
  std::optional<double> largestChunk(unsigned event, const CarriedDigit &digit,
                                     unsigned largest) override;
  bool carriesAt(unsigned event, const CarriedDigit &digit,
                 unsigned largest) override;
  double memoryBytes(unsigned event) override;
  double outputBytes(unsigned event) override;

  unsigned queries() const { return asked.size(); }

private:
  const EventList &events;
  llvm::SmallVector<std::optional<double>> largest;
  llvm::SmallVector<double> output;
  std::set<std::pair<unsigned, CarriedDigit::Key>> asked;
  std::set<std::pair<unsigned, CarriedDigit::Key>> refused;
};

// Where a candidate takes its work.
enum class RunShape { Producer, TwoSided, Consumer };

// One way to hide a stall: a digit, a chunk count and the items around the
// stalled collective.
struct RunCandidate {
  // The stalled collective's digit.
  CarriedDigit digit;
  unsigned k;
  RunShape shape;
  // Whether the co-stall's collective is in the run, read chunk by chunk by
  // the stalled operator.
  bool fanIn = false;
  // Kernel items in device order.
  llvm::SmallVector<unsigned> producer, consumer;
  // Every step of the stalled collective's chain, and of the co-stall's for
  // fan-in, rising.
  llvm::SmallVector<unsigned> collectives;
  // Every step of the collectives outside the stall that read an item and
  // carry a digit continuing the item's, joined because that raised `g`,
  // rising.
  llvm::SmallVector<unsigned> readersJoined;
  // Per item, the digit of it the run uses: each continues the digit of the
  // item it reads, on the tensor between them.
  std::map<unsigned, CarriedDigit> itemDigits;
  // P1(k) or P2(k), in whole kernel price.
  double budget;
  // `g` at the chord price, when every kernel item has a price.
  std::optional<double> g;
  // The device time the run adds: its kernel chunks beyond their whole
  // prices, and its charged splits and joins.
  double overhead = 0;
  // Whether a walk stopped at `runReach` items.
  bool reachStopped = false;
  // Whether a kernel item had no c_K.
  bool unpriced = false;
  // Whether a split or join would raise the bytes held at its point above
  // the machine's capacity.
  bool refusedByMemory = false;
  // Whether its window spans more than `windowEvents` list events, so it has
  // no `g`.
  bool windowCapped = false;

  unsigned itemCount() const;
};

// A run of chunked events: one digit followed through a connected set of
// kernel items and collectives, as chunk-lowering's `distributed.chunk`
// attribute names it (ChunkAttribute.h), but by event. Each item uses one of
// its carried digits, continuing the digit of each item it reads; all have
// one extent.
//
// Invariant: a collective that one item of a run releases (as its chain's
// supplier or a held chain's issue point) and another item of the same group
// reads is itself an item. A group is a run's kernel items adjacent in device
// order, which `expand` emits together; it defers a collective released by
// its kernels that is not an item to after the group, so a group kernel
// reading it would read it before it is laid out.
struct ChunkRun {
  // The stalled collective's digit.
  CarriedDigit digit;
  // The chunk digits, major first, as the attribute lists them: the digit's
  // list (allowedChunkDigits) up to the longest prefix an item holds.
  llvm::SmallVector<unsigned> extents;
  // The largest count the digit allows, at which c_K is read.
  unsigned largest;
  struct Item {
    unsigned event;
    // The carried digit of the event the run uses.
    CarriedDigit digit;
    // How many of `extents` the item holds.
    unsigned held;
  };
  // Rising by event; a collective's every chain step is an item.
  llvm::SmallVector<Item> items;
  // The kernel items by stage, the compute between the run's collectives, in
  // device order.
  llvm::SmallVector<llvm::SmallVector<unsigned>> stages;
  // A tile from outside the run that an item reads chunk by chunk: `source`
  // wrote it, and `reader` is the first item to read it. `bytes` is the
  // tile's, which the memory-held check counts; the split takes device time
  // only when `charged` (ChunkRunOptions::splitJoin).
  struct Split {
    unsigned reader;
    unsigned source;
    double bytes;
    bool charged;
  };
  // An item's tile that something outside the run reads whole, with `bytes`
  // and `charged` as a split's.
  struct Join {
    unsigned item;
    double bytes;
    bool charged;
  };
  llvm::SmallVector<Split> splits;
  llvm::SmallVector<Join> joins;

  const Item *find(unsigned event) const;
  // The chunks `item` is in: the product of the first `held` of `extents`.
  unsigned count(const Item &item) const;
  // Whether `other` has the same items, each using the same digit and
  // holding as many chunk digits.
  bool sameItems(const ChunkRun &other) const;
};

// What happened at one stall.
struct StallPlan {
  Stall stall;
  llvm::SmallVector<RunCandidate, 0> candidates;
  enum class Outcome { NoRun, Kept, Merged };
  Outcome outcome = Outcome::NoRun;
  // The chosen candidate.
  std::optional<unsigned> chosen;
  // With Kept or Merged, the run in RunPlan::runs it ended in.
  std::optional<unsigned> run;
};

// `candidate` as the debug passes print it:
//   <shape>[ fan-in] <digit> k <k> budget <b> items [<event> ...][ g <g>]
//       [ unpriced][ refused by memory][ reach][ window capped]
// with its items rising, each named by `eventName`, and the digit by
// `digitName`.
std::string describeCandidate(
    const RunCandidate &candidate,
    llvm::function_ref<std::string(unsigned)> eventName,
    llvm::function_ref<std::string(const CarriedDigit &)> digitName);

struct RunPlan {
  llvm::SmallVector<ChunkRun, 0> runs;
  // In the order the stalls were served: largest recoverable stall first.
  llvm::SmallVector<StallPlan, 0> stalls;
};

// The bytes held at each event's point, and the capacity they must stay
// within, for the memory-held check; empty `held` checks nothing.
struct HeldMemory {
  llvm::ArrayRef<double> held;
  double capacity = 0;
};

// Runs for `stalls` (findStalls' of `events` as `times` ran them).
//
// Per stall, largest E' first (Stall::recoverable): for each digit every step
// of the input's chain carries and each k of its allowedChunkCounts,
// candidates of each shape, and for a shape with a consumer side, one with the
// co-stall's chain too when it carries a digit continuing into the operator's
// (fan-in, recovering up to E). The producer side starts at the chain's
// supplier with its digit the chain continues, the consumer side at the
// operator with its digit continuing the chain's.
//
// Growth. Work is c1. With a the chain's transfer alone and L its latency:
// - one-sided, the budget is P1(k) = min(a, E' k/(k-1)): a side hides at most
//   (1 - 1/k) min(P, a) of its work P;
// - two-sided, P2(k) = min(L + a, E') k/(k-1), starting from an item on each
//   side and taking the next item on the side with less work so far: the
//   producer side covers the first chunk's transfer and the consumer side the
//   last's, so together they can hide the whole collective;
// - when the chunks are collectives of their own (overlap=emit), each pays L,
//   so a budget above 0 grows by k L, the work that hides the (k - 1) L the
//   chunks add.
// Every item of a candidate is in the stalled operator's section
// (`sections`, per event; empty puts every event in one): the stalled chain,
// the supplier, the co-stall's chain, the walks and the readers joined, so a
// run never crosses a call boundary.
// A walk takes kernels adjacent in device order that read or are read by an
// item, and carry one digit that continues every item they are
// connected to by name on the tensor between them (`continues`), and that no
// run of the kernel uses another of its digits. It stops at the item whose
// work crosses the budget, or at runReach, or at a kernel without such a
// digit, or at a kernel that would break ChunkRun's invariant, even when the
// collective in question could join the run. Collectives outside the stall
// that read an item and carry a digit continuing the item's are added when
// that raises `g`; by the invariant, no kernel of the item's group reads
// them.
//
// Score. `g` is how much earlier the device is free after the run's last
// kernel item (at the stalled operator's start for a producer-only run), from
// a recurrence over the run's chunks in emission order against `times`:
// - kernel chunks run on the device one after another at the chord price,
//   stretched by the memory floor: max(c(k), (B/k + f V)/M), with V the
//   bytes the run's chunk transfers move while it runs;
// - each collective's chunks pass the in-flight rule on their links, at most
//   the link's count in flight, admitted in release order and served in
//   admission order, each the whole's step at its latency and bytes / k;
//   chunks that are collectives of their own go one after another, as in
//   `expand`;
// - the collectives outside the run that use one of those links and
//   were in flight, by the frozen times, between the earliest release of the
//   run's chunks (0 with a program input's collective, else the device's free
//   time before the window's first item) and the frozen finish of its last
//   kernel pass the same rule, ties in release going in the window's layout
//   order. Each moves whole, released as the window times its
//   supplier and issue point (at their frozen finishes where the window
//   doesn't place them), but never admitted before its frozen admission, nor
//   finished before its frozen finish plus the delay of what released it: the
//   streams lack what slowed it elsewhere, so it can only be delayed;
// - other inputs outside the run arrive at their frozen finishes, delayed
//   when they read a join;
// - a charged split or join is device time, two passes of its bytes over
//   memory; a free one takes none;
// - a chain of collectives outside the run that a join releases later, or
//   whose steps in the streams finish later than they ran, takes the part of
//   its largest such delay beyond its slack off `g` once, when no kernel of
//   the window reads it: the slack runs from the chain's last finishing step
//   to its first kernel reader's start in the frozen rollout, or to the
//   program's end when nothing reads it.
// A candidate whose window spans more than `windowEvents` list events is not
// scored (RunCandidate::windowCapped).
//
// Choice. The largest positive `g`; among those within L of it, the
// fewest items, then the smallest k, then the fewer items on its longer side,
// then the producer side. A candidate whose split or join would hold more than
// `memory.capacity` at its point is skipped.
//
// Merging. A chosen candidate sharing an item with runs that use the same
// digit of that item merges with them, a shared item taking the larger count,
// so no merge exceeds maxChunks. Every item of a run uses a digit of the
// stalled collective's extent, so runs that share an item hold prefixes of one
// list of chunk digits, and the merged run takes the longer. A merge that
// would break ChunkRun's invariant is skipped, and the stall keeps no run.
// Asserts that every event is an item of at most one run and every count is
// at most maxChunks.
//
// Seeding. The runs of `seed` (on `events`, as an earlier planning left
// them) are there before the first stall: they claim their items, and a
// candidate sharing an item with one merges into it as above. Every seeded
// item stays in the result, so planning only adds to the seed.
RunPlan planRuns(const EventList &events, const FrozenTimes &times,
                 llvm::ArrayRef<Stall> stalls, ChunkPrices &prices,
                 const Machine &machine, const ChunkRunOptions &options,
                 llvm::ArrayRef<unsigned> sections = {}, HeldMemory memory = {},
                 llvm::ArrayRef<ChunkRun> seed = {});

// What a run at one stalled chain could hide, read from list order without
// planning or chunk prices: the credit a search can take off a plain
// rollout's time.
struct StallCredit {
  Stall stall;
  // The last step of the credited chain: the stall's input, or its co-stall.
  unsigned chainEnd;
  // The chain's digit and count credited: K, the largest count the digit
  // allows, unless the chunks are collectives of their own, when every
  // allowed count is tried.
  CarriedDigit digit;
  unsigned k;
  // The kernels of each side in list order, and their summed whole prices.
  llvm::SmallVector<unsigned> prefix;
  double prefixWork;
  llvm::SmallVector<unsigned> suffix;
  double suffixWork;
  // E', the chain's exposure, and L, its latency.
  double exposure;
  double latency;
  // max(0, min(E', (1 - 1/k) (prefixWork + suffixWork) - A) - L), with A
  // the latency the chunks add: (k - 1) L when they are collectives of their
  // own, else 0.
  double credit;
};

// What crediting found beyond the credits.
struct CreditCounters {
  // Over every stalled chain with a digit, credited or not, on its chosen
  // digit: side walks stopped at an adjacent kernel with no dataflow link to
  // the sides' items that carries a digit of the walk's extent, and those
  // kernels' summed whole prices.
  uint64_t unlinkedStops = 0;
  double unlinkedWork = 0;
  // Pairs of credited chains whose sides share a kernel, which then counts
  // in both, and the smaller credit of each pair summed: a pairwise bound on
  // what the shared kernels count twice.
  uint64_t sharedPairs = 0;
  double sharedCredit = 0;
};

struct StallCredits {
  // In stall order, a stall's input before its co-stall; only credits above
  // 0.
  llvm::SmallVector<StallCredit, 0> credits;
  CreditCounters counters;
};

// The credits of `stalls` (findStalls' of `events` as `times` ran them, with
// `carriedOnly`).
//
// Chains. Each stall's input chain is credited at its exposure E_e
// (Stall::waitOnDependencies), capped after a co-stall even when that
// co-stall was held.
// A co-stall that can join a run (a chain no schedule held, carrying a digit
// continuing into the operator's) is credited as a chain of its own, at
// min(its own time, its finish - t0). A stall whose input was held has none
// (findStalls).
//
// Sides. For each digit every step of a chain carries, with K the largest
// count it allows, the side walks of planRuns run from the chain's supplier
// back (prefix) and from the operator forward (suffix), growing as a
// two-sided candidate does, each until its work reaches E' K/(K-1) or
// runReach. The chain is the only item they start from, and no claims or
// refusals at K stop them, so a credit is optimistic past a refused kernel.
// Adjacency is in the list's order, so kernels between the supplier and the
// operator, which already overlap the collective, are on neither side, and a
// kernel placed before the supplier with no link to it ends the prefix. The
// digit of most credit is taken, then of most work.
//
// When the chunks are collectives of their own, each count k the digit
// allows is credited in place of K, each walk reaching (E' + (k - 1) L)
// k/(k-1), and the count of most credit is taken with its digit.
StallCredits stallCredits(const EventList &events, const FrozenTimes &times,
                          llvm::ArrayRef<Stall> stalls, ChunkPrices &prices,
                          const Machine &machine,
                          const ChunkRunOptions &options,
                          llvm::ArrayRef<unsigned> sections = {});

// `events` with each run's items replaced by their chunks:
// - a kernel item by `count` kernel events at the chord price and touched
//   bytes / count, emitted where its group of adjacent items ends: stage by
//   stage, chunk-major within a stage, an item of fewer chunks taking its
//   turn every few steps (ChunkExpansion.h);
// - a collective's step by `count` steps at its latency and volume / count,
//   each released by the supplier's chunk it reads, or for a collective read
//   from outside the run, by the split chunk at the collective's own place.
//   When the chunks are collectives of their own (overlap=emit), a chain's
//   chunk is also released only once the chain's chunk before it has
//   finished, its head waiting on the last step (CommEvent::previousChunk):
//   k chunks then take k latencies and the chain's bytes, however the
//   in-flight rule would overlap them. A backend that streams a collective
//   runs them as pieces of one, under that rule;
// - a split by `count` kernel events, each just before its first reader's
//   chunk, and a join by one kernel event reading every chunk, after a
//   kernel item's last chunk or before a collective's first reader outside
//   the run. A charged one passes its bytes over memory twice; a free one
//   takes no time and touches no bytes, but keeps its place in the order.
// Readers of differently chunked items read the chunks covering theirs,
// with no event for the regrouping. Sub-events carry no digits. A held
// chain's head keeps its issue point (CommEvent::issueAfter), its kernel's
// last chunk standing for a chunked kernel; a held chain is never chunked
// (findStalls).
struct ExpandedList {
  EventList events;
  // Per event of `events`, what it is of the list expanded.
  struct Origin {
    enum class Kind { Original, Chunk, Split, Join };
    Kind kind;
    // An Original's or Chunk's event, a Split's source, a Join's item.
    unsigned event;
    // A Chunk's or Split's chunk of `count`.
    unsigned chunk;
    unsigned count;
  };
  llvm::SmallVector<Origin> origins;
};
ExpandedList expand(const EventList &events, llvm::ArrayRef<ChunkRun> runs,
                    ChunkPrices &prices, const Machine &machine);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNKRUNS_H
