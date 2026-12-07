#include "src/enzyme_ad/jax/Passes/Distributed/ChunkRuns.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>
#include <tuple>
#include <variant>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

bool carries(const Event &event, const CarriedDigit &digit) {
  return llvm::is_contained(event.carries, digit);
}

// The one digit `event` carries that satisfies `matches`; none when no digit
// does, or when several do: two digits of an event named alike on one tensor
// (a boundary digit and another the binding names alike, or digits of two
// inputs) can't tell which the run follows.
std::optional<CarriedDigit>
uniqueDigit(const Event &event,
            function_ref<bool(const CarriedDigit &)> matches) {
  std::optional<CarriedDigit> found;
  for (const CarriedDigit &digit : event.carries) {
    if (!matches(digit))
      continue;
    if (found)
      return std::nullopt;
    found = digit;
  }
  return found;
}

// The digit of `event`, which reads the tensor a digit `before` is written
// on, that continues it.
std::optional<CarriedDigit> digitAfter(const Event &event,
                                       const CarriedDigit &before) {
  return uniqueDigit(event, [&](const CarriedDigit &digit) {
    return continues(before, digit);
  });
}

// The digit of `event`, which writes the tensor a digit `after` is read on,
// that `after` continues.
std::optional<CarriedDigit> digitBefore(const Event &event,
                                        const CarriedDigit &after) {
  return uniqueDigit(event, [&](const CarriedDigit &digit) {
    return continues(digit, after);
  });
}

bool isKernel(const Event &event) {
  return std::holds_alternative<KernelEvent>(event.body);
}

// The events that read each event: kernels through their inputs and
// communication events through their supplier, rising.
SmallVector<SmallVector<unsigned>> readersOf(const EventList &events) {
  SmallVector<SmallVector<unsigned>> readers(events.events.size());
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      for (unsigned input : kernel->inputs)
        if (!llvm::is_contained(readers[input], index))
          readers[input].push_back(index);
    } else if (std::optional<unsigned> supplier =
                   std::get<CommEvent>(event.body).supplier) {
      readers[*supplier].push_back(index);
    }
  }
  return readers;
}

// The steps of the collective chain ending at `last`, first step first: the
// communication events reached through suppliers.
SmallVector<unsigned> chainEndingAt(const EventList &events, unsigned last) {
  SmallVector<unsigned> chain{last};
  while (true) {
    std::optional<unsigned> supplier =
        std::get<CommEvent>(events.events[chain.back()].body).supplier;
    if (!supplier || isKernel(events.events[*supplier]))
      break;
    chain.push_back(*supplier);
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
}

// Whether the collective chain ending at `last` was held by a schedule: its
// first step has an issue point. A held chain had slack, so no run serves it.
bool isHeldChain(const EventList &events, unsigned last) {
  return std::get<CommEvent>(
             events.events[chainEndingAt(events, last).front()].body)
      .issueAfter.has_value();
}

// The own time of the collective chain ending at `last`: each step's
// aloneSeconds, as if nothing else used its links.
double chainSeconds(const EventList &events, const Machine &machine,
                    unsigned last) {
  double seconds = 0;
  for (unsigned step : chainEndingAt(events, last))
    seconds += aloneSeconds(machine, events.events[step]);
  return seconds;
}

// The steps of the collective chain starting at `first`: it and every
// communication event it supplies, transitively, rising.
SmallVector<unsigned> chainStartingAt(const EventList &events,
                                      ArrayRef<SmallVector<unsigned>> readers,
                                      unsigned first) {
  SmallVector<unsigned> chain{first};
  for (size_t next = 0; next < chain.size(); ++next)
    for (unsigned reader : readers[chain[next]])
      if (!isKernel(events.events[reader]))
        chain.push_back(reader);
  llvm::sort(chain);
  return chain;
}

// The kernel event supplying a chain's first step, if any.
std::optional<unsigned> chainSupplier(const EventList &events, unsigned first) {
  return std::get<CommEvent>(events.events[first].body).supplier;
}

// The digits every step of `chain` carries, in the first step's order.
SmallVector<CarriedDigit> commonDigits(const EventList &events,
                                       ArrayRef<unsigned> chain) {
  SmallVector<CarriedDigit> digits;
  for (const CarriedDigit &digit : events.events[chain.front()].carries)
    if (llvm::all_of(chain, [&](unsigned step) {
          return carries(events.events[step], digit);
        }))
      digits.push_back(digit);
  return digits;
}

// The digit of the co-stall's chain, ending at `coStall`, that continues into
// the stalled operator `op`'s digit continuing the input's chain digit
// `digit`: what lets the co-stall join a run of that digit (fan-in).
std::optional<CarriedDigit> fanInDigit(const EventList &events, unsigned op,
                                       const CarriedDigit &digit,
                                       unsigned coStall) {
  if (isKernel(events.events[coStall]))
    return std::nullopt;
  std::optional<CarriedDigit> read = digitAfter(events.events[op], digit);
  if (!read)
    return std::nullopt;
  // As uniqueDigit: two digits continuing into the operator's can't tell
  // which the run follows.
  std::optional<CarriedDigit> found;
  for (const CarriedDigit &other :
       commonDigits(events, chainEndingAt(events, coStall))) {
    if (!continues(other, *read))
      continue;
    if (found)
      return std::nullopt;
    found = other;
  }
  return found;
}

// Whether the co-stall can join a run of some digit of the input's chain.
bool coStallJoins(const EventList &events, unsigned op, unsigned input,
                  unsigned coStall) {
  return llvm::any_of(
      commonDigits(events, chainEndingAt(events, input)),
      [&](const CarriedDigit &digit) {
        return fanInDigit(events, op, digit, coStall).has_value();
      });
}

// Whether the co-stall of the operator `op`, whose last input is `input`, can
// join a run there: a collective chain no schedule held that carries a digit
// continuing into the operator's (coStallJoins).
bool coStallCanJoin(const EventList &events, unsigned op, unsigned input,
                    unsigned coStall) {
  return !isKernel(events.events[coStall]) && !isHeldChain(events, coStall) &&
         coStallJoins(events, op, input, coStall);
}

// The first step of the collective chain through the communication event
// `step`.
unsigned chainHead(const EventList &events, unsigned step) {
  return chainEndingAt(events, step).front();
}

// What the latest step of the collective chain ending at `last` that waited
// for a link waited behind, if a step did.
std::optional<unsigned> chainHeldBehind(const EventList &events,
                                        const FrozenTimes &times,
                                        unsigned last) {
  for (unsigned step : llvm::reverse(chainEndingAt(events, last)))
    if (std::optional<unsigned> holder = times.heldBehind[step])
      return holder;
  return std::nullopt;
}

// The holder of the chain ending at `last` (findStalls' hold walk), with its
// kind left to the caller; none when no step of the chain waited.
//
// The walk keeps the heads of the chains it has been through in
// `walkedHeads`, starting with `last`'s own, and stops at a hold edge into one
// of them, keeping the holder it has. Such edges occur: a plain rollout's
// holder can have waited behind an earlier step of the stalled chain, and times
// collapsed from chunks (collapseTimes) can hold two chains each behind the
// other. An edge from `last`'s chain straight back into it leaves no holder.
std::optional<Stall::Holder>
walkHoldEdges(const EventList &events, const FrozenTimes &times, unsigned last,
              unsigned maxEdges, SmallVectorImpl<unsigned> &walkedHeads) {
  walkedHeads.assign({chainHead(events, last)});
  std::optional<Stall::Holder> holder;
  for (std::optional<unsigned> next = chainHeldBehind(events, times, last);
       next; next = chainHeldBehind(events, times, holder->event)) {
    unsigned head = chainHead(events, *next);
    if (llvm::is_contained(walkedHeads, head))
      break;
    if (holder && holder->holdEdges == maxEdges) {
      holder->walkCapped = true;
      break;
    }
    walkedHeads.push_back(head);
    if (!holder) {
      holder = Stall::Holder{*next, HolderKind::Unread, 1, false};
    } else {
      holder->event = *next;
      ++holder->holdEdges;
    }
  }
  return holder;
}

// The slack of a collective chain (its steps, from chainStartingAt) by the
// frozen times: how much later its step that finished last, `last`, could
// have finished before its first kernel reader starts. Infinite when nothing
// reads the chain.
struct ChainSlack {
  unsigned last;
  double seconds;
};

ChainSlack chainSlack(const EventList &events, const FrozenTimes &times,
                      ArrayRef<SmallVector<unsigned>> readers,
                      ArrayRef<unsigned> chain) {
  unsigned last = *llvm::max_element(chain, [&](unsigned one, unsigned other) {
    return times.finish[one] < times.finish[other];
  });
  double firstRead = kInfinity;
  for (unsigned step : chain)
    for (unsigned reader : readers[step])
      if (isKernel(events.events[reader]))
        firstRead = std::min(firstRead, times.start[reader]);
  return {last, firstRead - times.finish[last]};
}

// The kind of `holder`, the holder of the stall of `op` on `input` with
// co-stall `coStall`: the first that applies in HolderKind's order.
HolderKind holderKindOf(const EventList &events, const FrozenTimes &times,
                        const Machine &machine,
                        function_ref<ArrayRef<SmallVector<unsigned>>()> readers,
                        unsigned op, unsigned input,
                        std::optional<unsigned> coStall, unsigned holder) {
  unsigned head = chainHead(events, holder);
  const CommEvent &first = std::get<CommEvent>(events.events[head].body);
  if (!first.supplier && !first.issueAfter)
    return HolderKind::AtTimeZero;
  if (first.issueAfter)
    return HolderKind::HeldBySchedule;
  auto inHolderChain = [&](unsigned event) {
    return !isKernel(events.events[event]) && chainHead(events, event) == head;
  };
  if (llvm::any_of(std::get<KernelEvent>(events.events[op].body).inputs,
                   inHolderChain))
    return coStall && inHolderChain(*coStall) &&
                   coStallCanJoin(events, op, input, *coStall)
               ? HolderKind::ReadJoins
               : HolderKind::ReadApart;
  // Left to the schedule when the chain had the slack the schedule needs to
  // hold it: the bar at which R3 starts a hold (isHoldable in
  // LnsSchedule.cpp), read after the fact.
  ArrayRef<SmallVector<unsigned>> uses = readers();
  ChainSlack slack =
      chainSlack(events, times, uses, chainStartingAt(events, uses, head));
  if (slack.seconds >=
      ScheduleOptions().holdMargin * chainSeconds(events, machine, slack.last))
    return HolderKind::LeftToSchedule;
  return HolderKind::Unread;
}

// Whether a chunked chain's chunks are collectives of their own, as the
// program emits them under overlap=emit: each then pays the chain's whole
// latency, and the chunks go one after another (CommEvent::previousChunks),
// so k chunks take k latencies and the chain's bytes. A backend that streams
// a collective by itself runs its chunks as pieces of one, whose latencies
// overlap under the in-flight rule.
bool chunksAreCollectives(const Machine &machine) {
  return machine.overlap == Overlap::Emit;
}

// The latency cutting a chain of latency `latency` into `count` chunks adds:
// (count - 1) latencies when the chunks are collectives of their own, none
// otherwise.
double addedLatency(const Machine &machine, double latency, unsigned count) {
  return chunksAreCollectives(machine) ? (count - 1) * latency : 0;
}

// One chunk of a communication step: the step at its latency, moving
// 1 / count of its volume.
CommEvent chunkOf(const CommEvent &comm, unsigned count) {
  CommEvent chunk = comm;
  for (double &volume : chunk.volume)
    volume /= count;
  return chunk;
}

// The links a communication step moves bytes on, one per axis it uses.
SmallVector<unsigned> linksOf(const Machine &machine, const CommEvent &comm) {
  SmallVector<unsigned> links;
  for (auto [axis, volume] : llvm::enumerate(comm.volume))
    if (volume != 0)
      links.push_back(machine.axisLink[axis]);
  return links;
}

// The chunks of a producer of `producerCount` chunks that chunk `chunk` of a
// reader of `readerCount` chunks reads: the finer chunks covering it, or the
// coarser chunk containing it. The counts are prefix products of one list of
// chunk digits, major first, so one divides the other and a coarser chunk is
// a range of finer ones.
std::pair<unsigned, unsigned>
coveringChunks(unsigned producerCount, unsigned readerCount, unsigned chunk) {
  assert(
      (producerCount % readerCount == 0 || readerCount % producerCount == 0) &&
      "the counts of one run divide one another");
  if (producerCount >= readerCount) {
    unsigned ratio = producerCount / readerCount;
    return {chunk * ratio, (chunk + 1) * ratio - 1};
  }
  unsigned ratio = readerCount / producerCount;
  return {chunk / ratio, chunk / ratio};
}

//===----------------------------------------------------------------------===//
// Run layout: the device order of a range of events with runs expanded.
//===----------------------------------------------------------------------===//

// The group of `first`, a kernel item of a run: the run's kernel items
// adjacent to it in device order, up to the first kernel before `end` that
// is not an item (`inRun`). Expansion emits a group's chunks together.
SmallVector<unsigned> groupFrom(const EventList &events, unsigned first,
                                unsigned end,
                                function_ref<bool(unsigned)> inRun) {
  SmallVector<unsigned> group;
  for (unsigned index = first; index < end; ++index) {
    if (!isKernel(events.events[index]))
      continue;
    if (!inRun(index))
      break;
    group.push_back(index);
  }
  return group;
}

// Whether a kernel of `group` releases the collective chain through the
// communication event `step`: as the supplier of its first step, or as a
// held chain's issue point.
bool releasedByGroup(const EventList &events, unsigned step,
                     ArrayRef<unsigned> group) {
  const auto &head =
      std::get<CommEvent>(events.events[chainHead(events, step)].body);
  return (head.supplier && llvm::is_contained(group, *head.supplier)) ||
         (head.issueAfter && llvm::is_contained(group, *head.issueAfter));
}

// The communication events between the kernels of `group` that expansion
// defers past the group: those that are not items (`isItem`) and whose chain
// a group kernel releases. Each reads a group kernel's join or follows its
// last chunk, so it can't go before the group's chunks; a group kernel that
// read one would read it before it is laid out.
SmallVector<unsigned> deferredByGroup(const EventList &events,
                                      ArrayRef<unsigned> group,
                                      function_ref<bool(unsigned)> isItem) {
  SmallVector<unsigned> deferred;
  for (unsigned index = group.front() + 1; index < group.back(); ++index)
    if (!isKernel(events.events[index]) && !isItem(index) &&
        releasedByGroup(events, index, group))
      deferred.push_back(index);
  return deferred;
}

// What an entry of a layout reads: an earlier entry, or an event outside the
// range, read whole at its own time.
struct Ref {
  bool placed;
  unsigned index;
};

struct Placed {
  using Kind = ExpandedList::Origin::Kind;
  Kind kind;
  // Original, Chunk: the event. Split: the event whose tile it slices. Join:
  // the item whose chunks it joins.
  unsigned event;
  unsigned chunk = 0;
  unsigned count = 1;
  // Whether it is a communication event (an Original or a Chunk).
  bool communication = false;
  // A kernel's inputs; a communication event's supplier and issue point, if
  // any.
  SmallVector<Ref> inputs;
  std::optional<Ref> supplier, issueAfter;
  // A chain head's chunk after the first: the chain's last steps in the
  // chunk before it.
  SmallVector<Ref, 1> previousChunks;
  // The bytes a split or join copies: its whole tile when charged, else 0.
  double bytes = 0;
};

// A collective outside a window's run that uses one of the run's links, with
// what releases it as the window times it.
struct OutsideCollective {
  unsigned event;
  // Its Original, when the window places it; else whether it lies past the
  // window rather than before it.
  std::optional<unsigned> placedAt;
  bool pastWindow = false;
  std::optional<Ref> supplier, issueAfter;
};

// Lays out events with runs expanded, as `expand` emits them (see the
// header), over a range of the list. `expand` lays out the whole list; the
// local score lays out a candidate's window, where what precedes the range
// is read whole.
class RunLayout {
public:
  RunLayout(const EventList &events, ArrayRef<ChunkRun> runs,
            ArrayRef<SmallVector<unsigned>> readers)
      : events(events), runs(runs), readers(readers) {
    unsigned count = events.events.size();
    runOf.assign(count, std::nullopt);
    countOf.assign(count, 1);
    stageOf.assign(count, 0);
    chunks.resize(count);
    chainEnds.resize(count);
    joinOf.assign(count, std::nullopt);
    originalOf.assign(count, std::nullopt);
    emitted.assign(count, false);
    for (auto [index, run] : llvm::enumerate(runs)) {
      for (const ChunkRun::Item &item : run.items) {
        assert((isKernel(events.events[item.event]) ||
                !isHeldChain(events, item.event)) &&
               "a held chain is not chunked");
        runOf[item.event] = index;
        countOf[item.event] = run.count(item);
        chunks[item.event].assign(run.count(item), std::nullopt);
        chainEnds[item.event].assign(run.count(item), {});
      }
      for (auto [stage, kernels] : llvm::enumerate(run.stages))
        for (unsigned kernel : kernels)
          stageOf[kernel] = stage;
    }
  }

  void build(unsigned begin, unsigned end) {
    for (unsigned index = begin; index < end; ++index) {
      if (emitted[index])
        continue;
      if (!runOf[index]) {
        placeOriginal(index);
      } else if (isKernel(events.events[index])) {
        emitGroup(index, end);
      } else {
        // A collective read from outside its run, emitted at its own place:
        // per chunk, the split chunk it reads, then the chunk.
        for (unsigned chunk = 0; chunk < countOf[index]; ++chunk)
          emitCommChunk(index, chunk);
      }
    }
    for (const ChunkRun &run : runs)
      for (const ChunkRun::Join &join : run.joins)
        if (!joinOf[join.item] && emitted[join.item])
          unplacedJoins.push_back(join);
  }

  SmallVector<Placed> placed;
  // Joins of collectives whose readers outside the run all lie past the
  // range.
  SmallVector<ChunkRun::Join> unplacedJoins;
  // Per event, its placed Original, its join and its chunks.
  SmallVector<std::optional<unsigned>> originalOf, joinOf;
  SmallVector<SmallVector<std::optional<unsigned>>> chunks;
  // Per chain head, per chunk, the last step placed for that chunk of the
  // chain.
  SmallVector<SmallVector<SmallVector<unsigned, 1>>> chainEnds;
  SmallVector<std::optional<unsigned>> runOf;

  // The collective `event` outside the run, with its releasers: a placed
  // Original's own; else its supplier's placed join or Original, and its
  // issue point as lastRef gives it. A releaser the window doesn't place is
  // read at its frozen finish.
  OutsideCollective outside(unsigned event) const {
    OutsideCollective collective{event};
    if (originalOf[event]) {
      const Placed &entry = placed[*originalOf[event]];
      collective.placedAt = originalOf[event];
      collective.supplier = entry.supplier;
      collective.issueAfter = entry.issueAfter;
      return collective;
    }
    const auto &comm = std::get<CommEvent>(events.events[event].body);
    if (comm.supplier) {
      std::optional<unsigned> whole = joinOf[*comm.supplier]
                                          ? joinOf[*comm.supplier]
                                          : originalOf[*comm.supplier];
      collective.supplier =
          whole ? Ref{true, *whole} : Ref{false, *comm.supplier};
    }
    if (comm.issueAfter)
      collective.issueAfter = lastRef(*comm.issueAfter);
    return collective;
  }

private:
  bool inRun(unsigned event, unsigned run) const { return runOf[event] == run; }

  unsigned place(Placed entry) {
    placed.push_back(std::move(entry));
    return placed.size() - 1;
  }

  const ChunkRun::Join *joinFor(unsigned item) const {
    for (const ChunkRun::Join &join : runs[*runOf[item]].joins)
      if (join.item == item)
        return &join;
    return nullptr;
  }

  // `event` read whole: its join when it is an item of a run, its placed
  // Original, or itself outside the range.
  Ref wholeRef(unsigned event) {
    if (runOf[event]) {
      if (!joinOf[event])
        placeJoin(event);
      return {true, *joinOf[event]};
    }
    if (originalOf[event])
      return {true, *originalOf[event]};
    return {false, event};
  }

  // `kernel` as an issue point: its placed Original, or the last of its
  // chunks when it is an item of a run, emitted before what it releases.
  Ref lastRef(unsigned kernel) const {
    if (originalOf[kernel])
      return {true, *originalOf[kernel]};
    if (runOf[kernel] && chunks[kernel].back())
      return {true, *chunks[kernel].back()};
    return {false, kernel};
  }

  void placeJoin(unsigned item) {
    const ChunkRun::Join *join = joinFor(item);
    assert(join && "an item read whole outside its run has a join");
    Placed entry{Placed::Kind::Join, item};
    entry.bytes = join->charged ? join->bytes : 0;
    for (std::optional<unsigned> chunk : chunks[item]) {
      assert(chunk && "a join follows every chunk it joins");
      entry.inputs.push_back({true, *chunk});
    }
    joinOf[item] = place(std::move(entry));
  }

  void placeOriginal(unsigned index) {
    emitted[index] = true;
    const Event &event = events.events[index];
    Placed entry{Placed::Kind::Original, index};
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      for (unsigned input : kernel->inputs)
        entry.inputs.push_back(wholeRef(input));
    } else {
      entry.communication = true;
      const CommEvent &comm = std::get<CommEvent>(event.body);
      if (comm.supplier)
        entry.supplier = wholeRef(*comm.supplier);
      if (comm.issueAfter)
        entry.issueAfter = lastRef(*comm.issueAfter);
    }
    originalOf[index] = place(std::move(entry));
  }

  // Chunk `chunk` of `count` of the tile `source` writes, sliced for run
  // `run`, placed at its first reader.
  Ref splitChunk(unsigned source, unsigned run, unsigned count,
                 unsigned chunk) {
    auto key = std::make_tuple(source, run, count);
    auto &slices = splits[key];
    if (slices.empty())
      slices.assign(count, std::nullopt);
    if (!slices[chunk]) {
      const ChunkRun::Split *split =
          llvm::find_if(runs[run].splits, [&](const ChunkRun::Split &one) {
            return one.source == source;
          });
      assert(split != runs[run].splits.end() &&
             "a tile read by split is one of its run's splits");
      Placed entry{Placed::Kind::Split, source, chunk, count};
      entry.bytes = split->charged ? split->bytes : 0;
      entry.inputs.push_back(wholeRef(source));
      slices[chunk] = place(std::move(entry));
    }
    return {true, *slices[chunk]};
  }

  // Whether item `reader` of run `run` reads the tile of `input`, from
  // outside the run, chunk by chunk through a split: a collective always
  // does; a kernel does when `input` carries a digit the reader's continues,
  // so that its tile has it.
  bool readsBySplit(unsigned reader, unsigned input, unsigned run) const {
    if (!isKernel(events.events[reader]))
      return true;
    return digitBefore(events.events[input], runs[run].find(reader)->digit)
        .has_value();
  }

  bool chunksEmitted(unsigned producer, unsigned readerCount,
                     unsigned chunk) const {
    auto [first, last] = coveringChunks(countOf[producer], readerCount, chunk);
    for (unsigned index = first; index <= last; ++index)
      if (!chunks[producer][index])
        return false;
    return true;
  }

  bool isReady(unsigned item, unsigned chunk) const {
    const auto &kernel = std::get<KernelEvent>(events.events[item].body);
    return llvm::all_of(kernel.inputs, [&](unsigned input) {
      return !inRun(input, *runOf[item]) ||
             chunksEmitted(input, countOf[item], chunk);
    });
  }

  void emitKernelChunk(unsigned item, unsigned chunk) {
    unsigned run = *runOf[item];
    unsigned count = countOf[item];
    Placed entry{Placed::Kind::Chunk, item, chunk, count};
    for (unsigned input :
         std::get<KernelEvent>(events.events[item].body).inputs) {
      if (inRun(input, run)) {
        auto [first, last] = coveringChunks(countOf[input], count, chunk);
        for (unsigned index = first; index <= last; ++index)
          entry.inputs.push_back({true, *chunks[input][index]});
      } else if (readsBySplit(item, input, run)) {
        entry.inputs.push_back(splitChunk(input, run, count, chunk));
      } else {
        entry.inputs.push_back(wholeRef(input));
      }
    }
    chunks[item][chunk] = place(std::move(entry));
  }

  // Chunk `chunk` of the communication item `step`, then the same chunk of
  // the steps it supplies, adding to `ends` the chain's last steps placed.
  // A chain's head (a step no step of the run supplies) goes after the
  // chain's last steps in the chunk before.
  void emitCommChunk(unsigned step, unsigned chunk) {
    SmallVector<unsigned, 1> ends;
    emitCommChunk(step, chunk, ends);
  }
  void emitCommChunk(unsigned step, unsigned chunk,
                     SmallVectorImpl<unsigned> &ends) {
    unsigned run = *runOf[step];
    unsigned count = countOf[step];
    emitted[step] = true;
    Placed entry{Placed::Kind::Chunk, step, chunk, count};
    entry.communication = true;
    bool head = true;
    if (std::optional<unsigned> supplier =
            std::get<CommEvent>(events.events[step].body).supplier) {
      if (inRun(*supplier, run)) {
        unsigned last = coveringChunks(countOf[*supplier], count, chunk).second;
        entry.supplier = Ref{true, *chunks[*supplier][last]};
        head = isKernel(events.events[*supplier]);
      } else {
        entry.supplier = splitChunk(*supplier, run, count, chunk);
      }
    }
    if (head && chunk > 0) {
      assert(!chainEnds[step][chunk - 1].empty() &&
             "a chain's chunks go in order");
      for (unsigned end : chainEnds[step][chunk - 1])
        entry.previousChunks.push_back(Ref{true, end});
    }
    unsigned placedAt = place(std::move(entry));
    chunks[step][chunk] = placedAt;
    SmallVectorImpl<unsigned> &chainEnd = head ? chainEnds[step][chunk] : ends;
    size_t before = chainEnd.size();
    for (unsigned reader : readers[step]) {
      if (isKernel(events.events[reader]) || !inRun(reader, run))
        continue;
      assert(countOf[reader] == count &&
             "the steps of a chain are chunked alike");
      emitCommChunk(reader, chunk, chainEnd);
    }
    if (chainEnd.size() == before)
      chainEnd.push_back(placedAt);
  }

  // The run's kernel items adjacent to `first` in device order, emitted
  // together: stage by stage, chunk-major within a stage, with the
  // collectives their chunks release as soon as they can go and each join
  // after the last chunk it joins (ChunkExpansion.h's order).
  void emitGroup(unsigned first, unsigned end) {
    unsigned run = *runOf[first];
    SmallVector<unsigned> group = groupFrom(
        events, first, end, [&](unsigned index) { return inRun(index, run); });

    // Communication between the group's kernels goes at its place unless a
    // group kernel releases it: then a collective outside every run follows
    // the group (deferredByGroup), and one of this run's follows the chunks
    // it reads.
    //
    // An item of another run that the group releases is neither deferred nor
    // emitted here; `build` reaches it after the group. The planner lays out
    // one run at a time, so its check (WalkContext::readsDeferredChain)
    // counts such a collective as deferred, which matches where it ends up:
    // a group kernel reading it is refused there too.
    SmallVector<unsigned> after =
        deferredByGroup(events, group, [&](unsigned index) {
          return runOf[index].has_value();
        });
    for (unsigned index = first + 1; index < group.back(); ++index) {
      if (emitted[index] || isKernel(events.events[index]) ||
          llvm::is_contained(after, index))
        continue;
      if (!runOf[index])
        placeOriginal(index);
      else if (!releasedByGroup(events, index, group))
        for (unsigned chunk = 0; chunk < countOf[index]; ++chunk)
          emitCommChunk(index, chunk);
    }

    // The collectives the group releases.
    SmallVector<unsigned> collectives;
    for (unsigned item : group)
      for (unsigned reader : readers[item])
        if (!isKernel(events.events[reader]) && inRun(reader, run))
          collectives.push_back(reader);
    llvm::DenseMap<unsigned, unsigned> nextCopy;

    // The kernels' turns.
    SmallVector<unsigned> ordered(group);
    llvm::stable_sort(ordered, [&](unsigned one, unsigned other) {
      return std::make_pair(stageOf[one], one) <
             std::make_pair(stageOf[other], other);
    });
    SmallVector<std::pair<unsigned, unsigned>> turns;
    for (auto stage = ordered.begin(); stage != ordered.end();) {
      auto stageEnd = std::find_if(stage, ordered.end(), [&](unsigned item) {
        return stageOf[item] != stageOf[*stage];
      });
      unsigned steps = 1;
      for (unsigned item : llvm::make_range(stage, stageEnd))
        steps = std::max(steps, countOf[item]);
      assert(llvm::all_of(
                 llvm::make_range(stage, stageEnd),
                 [&](unsigned item) { return steps % countOf[item] == 0; }) &&
             "each count of a stage divides its largest");
      for (unsigned step = 0; step < steps; ++step)
        for (unsigned item : llvm::make_range(stage, stageEnd)) {
          unsigned period = steps / countOf[item];
          if (step % period == 0)
            turns.push_back({item, step / period});
        }
      stage = stageEnd;
    }

    SmallVector<std::pair<unsigned, unsigned>> waiting;
    SmallVector<unsigned> pendingJoins;
    auto settle = [&]() {
      for (bool progress = true; progress;) {
        progress = false;
        for (unsigned collective : collectives) {
          unsigned &copy = nextCopy[collective];
          if (copy == countOf[collective])
            continue;
          unsigned supplier =
              *std::get<CommEvent>(events.events[collective].body).supplier;
          if (!chunksEmitted(supplier, countOf[collective], copy))
            continue;
          emitCommChunk(collective, copy++);
          progress = true;
        }
        for (unsigned item : pendingJoins)
          placeJoin(item);
        progress |= !pendingJoins.empty();
        pendingJoins.clear();
        for (auto turn = waiting.begin(); turn != waiting.end();) {
          unsigned item = turn->first, chunk = turn->second;
          bool earlier = llvm::any_of(
              llvm::make_range(waiting.begin(), turn),
              [&](const auto &other) { return other.first == item; });
          if (earlier || !isReady(item, chunk)) {
            ++turn;
            continue;
          }
          emitKernelTurn(item, chunk, pendingJoins);
          turn = waiting.erase(turn);
          progress = true;
        }
      }
    };
    for (auto [item, chunk] : turns) {
      bool itemWaits = llvm::is_contained(make_first_range(waiting), item);
      if (itemWaits || !isReady(item, chunk)) {
        waiting.push_back({item, chunk});
        continue;
      }
      emitKernelTurn(item, chunk, pendingJoins);
      settle();
    }
    assert(waiting.empty() && "every turn's chunks exist once all are taken");
    for (unsigned item : group)
      emitted[item] = true;
    for (unsigned index : after)
      placeOriginal(index);
  }

  void emitKernelTurn(unsigned item, unsigned chunk,
                      SmallVectorImpl<unsigned> &pendingJoins) {
    emitKernelChunk(item, chunk);
    if (chunk + 1 == countOf[item] && joinFor(item))
      pendingJoins.push_back(item);
  }

  const EventList &events;
  ArrayRef<ChunkRun> runs;
  ArrayRef<SmallVector<unsigned>> readers;
  SmallVector<unsigned> countOf, stageOf;
  SmallVector<bool> emitted;
  std::map<std::tuple<unsigned, unsigned, unsigned>,
           SmallVector<std::optional<unsigned>>>
      splits;
};

//===----------------------------------------------------------------------===//
// The local score's timing.
//===----------------------------------------------------------------------===//

// Where a transfer stands in the window's layout, which breaks ties between
// transfers released at the same time: before the window, at a placed
// entry's index, or past the window, each then by index.
enum class Tier { Ahead, Placed, Past };
using LayoutOrder = std::pair<Tier, unsigned>;

// The run's chunk transfers, and the collectives outside the run on their
// links, under the in-flight rule: per link at most its count in flight,
// admitted in release order (ties in layout order), each waiting out its
// latency and then moving in admission order.
//
// A transfer depends only on those released before it, or at the same time
// and earlier in layout order. Callers add a transfer once what releases it
// is timed: the device's entries in turn, and the frozen-timed entries
// (outside collectives, and those the window places off the run's links) as
// soon as their releasers are, so a transfer is released no earlier than any
// time read before it was added. Transfers released at 0, at frozen times
// or by other transfers alone (a later chunk of a chain, which goes after the
// chain's earlier chunks when chunks are collectives of their own) are added
// first. Hence what has been read of the schedule stays final.
class ChunkStreams {
public:
  explicit ChunkStreams(const Machine &machine) : machine(machine) {}

  // A chunk of `comm`, released at `release`, or when transfer `after`
  // finishes, and not before the transfers `previous`, its chain's last
  // steps in the chunk before, finish. Returns its index.
  unsigned add(const CommEvent &comm, std::optional<double> release,
               std::optional<unsigned> after, LayoutOrder order,
               ArrayRef<unsigned> previous = {}) {
    Transfer transfer = makeTransfer(comm, release, after, order);
    transfer.previous.assign(previous.begin(), previous.end());
    transfers.push_back(transfer);
    scheduled = false;
    return transfers.size() - 1;
  }

  // A collective outside the run, whole, as it ran in the frozen times.
  struct Frozen {
    double admission, finish;
  };

  // The collective `comm` outside the run, whole, released at `release` or
  // when the outside transfer `after` finishes; `shift` is how far its
  // releasers finished past their frozen finishes. It is admitted no earlier
  // than its frozen admission, and finishes no earlier than its frozen finish
  // plus its releasers' shift (`after`'s included): the streams lack what
  // slowed it elsewhere (its other links, memory), so an earlier finish here
  // would be invented. Returns its index.
  unsigned addOutside(const CommEvent &comm, std::optional<double> release,
                      std::optional<unsigned> after, LayoutOrder order,
                      Frozen frozen, double shift) {
    assert((!after || transfers[*after].frozen) &&
           "an outside collective follows only outside collectives");
    Transfer transfer = makeTransfer(comm, release, after, order);
    transfer.frozen = frozen;
    transfer.shift = shift;
    transfers.push_back(transfer);
    scheduled = false;
    return transfers.size() - 1;
  }

  double finish(unsigned index) {
    schedule();
    return transfers[index].finish;
  }

  // Bytes the run's chunk transfers move between `from` and `to`, on the
  // largest volume of each: what they draw from memory, over
  // eventMemoryFactor.
  double bytesMoved(double from, double to) {
    schedule();
    double bytes = 0;
    for (const Transfer &transfer : transfers) {
      if (transfer.frozen)
        continue;
      double overlap = std::min(to, transfer.moved) -
                       std::max(from, transfer.moved - transfer.seconds);
      if (overlap > 0)
        bytes += overlap * transfer.rate;
    }
    return bytes;
  }

private:
  struct Transfer {
    double latency, seconds, rate;
    SmallVector<unsigned> links;
    std::optional<double> release;
    std::optional<unsigned> after;
    SmallVector<unsigned, 1> previous;
    LayoutOrder order;
    // An outside collective's frozen times, and its releasers' shift.
    std::optional<Frozen> frozen;
    double shift = 0;
    // When it stops moving, and when it finishes: later for an outside
    // collective held to its frozen finish.
    double moved = 0, finish = 0;
  };

  Transfer makeTransfer(const CommEvent &comm, std::optional<double> release,
                        std::optional<unsigned> after,
                        LayoutOrder order) const {
    Transfer transfer;
    transfer.latency = comm.latency;
    transfer.links = linksOf(machine, comm);
    double largest = 0;
    for (double volume : comm.volume)
      largest = std::max(largest, volume);
    Event event{0, std::nullopt, comm};
    transfer.seconds = aloneSeconds(machine, event) - comm.latency;
    transfer.rate = transfer.seconds > 0 ? largest / transfer.seconds : 0;
    transfer.release = release;
    transfer.after = after;
    transfer.order = order;
    return transfer;
  }

  std::optional<unsigned> limit(unsigned link) const {
    for (auto [axis, channel] : llvm::enumerate(machine.axisLink))
      if (channel == link)
        return machine.inFlight[axis];
    return std::nullopt;
  }

  void schedule() {
    if (scheduled)
      return;
    unsigned count = transfers.size();
    SmallVector<bool> done(count, false);
    llvm::DenseMap<unsigned, double> lastAdmitted, busyUntil;
    llvm::DenseMap<unsigned, SmallVector<double>> finishes;
    for (unsigned round = 0; round < count; ++round) {
      std::optional<unsigned> next;
      double nextRelease = kInfinity;
      for (unsigned index = 0; index < count; ++index) {
        if (done[index])
          continue;
        const Transfer &transfer = transfers[index];
        std::optional<double> release = transfer.release;
        if (transfer.after && done[*transfer.after])
          release = transfers[*transfer.after].finish;
        for (unsigned earlier : transfer.previous) {
          if (!release)
            break;
          release = done[earlier] ? std::optional<double>(std::max(
                                        *release, transfers[earlier].finish))
                                  : std::nullopt;
        }
        if (release && transfer.frozen)
          release = std::max(*release, transfer.frozen->admission);
        if (release && (*release < nextRelease ||
                        (next && *release == nextRelease &&
                         transfer.order < transfers[*next].order))) {
          next = index;
          nextRelease = *release;
        }
      }
      assert(next && "every transfer is released by an earlier one");
      Transfer &transfer = transfers[*next];
      double admitted = nextRelease;
      for (unsigned link : transfer.links)
        admitted = std::max(admitted, lastAdmitted.lookup(link));
      for (bool moved = true; moved;) {
        moved = false;
        for (unsigned link : transfer.links) {
          std::optional<unsigned> places = limit(link);
          if (!places)
            continue;
          SmallVector<double> flying;
          for (double finish : finishes[link])
            if (finish > admitted)
              flying.push_back(finish);
          if (flying.size() < *places)
            continue;
          llvm::sort(flying);
          admitted = flying[flying.size() - *places];
          moved = true;
        }
      }
      double moving = admitted + transfer.latency;
      if (transfer.seconds > 0)
        for (unsigned link : transfer.links)
          moving = std::max(moving, busyUntil.lookup(link));
      transfer.moved = moving + transfer.seconds;
      transfer.finish = transfer.moved;
      if (transfer.frozen) {
        double shift = transfer.shift;
        if (transfer.after) {
          const Transfer &releaser = transfers[*transfer.after];
          shift = std::max(shift, releaser.finish - releaser.frozen->finish);
        }
        transfer.finish =
            std::max(transfer.finish, transfer.frozen->finish + shift);
      }
      // A collective held to its frozen finish keeps its place until then,
      // but the link moves the next transfer once its own bytes are moved.
      for (unsigned link : transfer.links) {
        lastAdmitted[link] = admitted;
        finishes[link].push_back(transfer.finish);
        if (transfer.seconds > 0)
          busyUntil[link] = transfer.moved;
      }
      done[*next] = true;
    }
    scheduled = true;
  }

  const Machine &machine;
  SmallVector<Transfer> transfers;
  bool scheduled = true;
};

// Times a layout of a window against frozen times: entries on the device one
// after another, the run's chunk transfers and the `outside` collectives on
// their links in ChunkStreams, and what the window doesn't time at its frozen
// finish (see planRuns).
//
// An entry reads an event the layout doesn't place at its frozen finish,
// which is right only for an event before the window's first event `begin`:
// the run can't have moved it. An unplaced event inside the window is a
// collective deferred past the group that reads it, and its frozen finish
// presumes the run didn't happen. The planner keeps such runs out
// (WalkContext::readsDeferredChain), and the constructor asserts it.
class LocalTiming {
public:
  using ChunkSeconds = function_ref<double(unsigned event, unsigned count)>;

  LocalTiming(const EventList &events, ArrayRef<Placed> placed,
              ArrayRef<OutsideCollective> outside, const FrozenTimes &times,
              const Machine &machine, ChunkPrices &prices,
              ChunkSeconds chunkSeconds, unsigned begin, double deviceFree)
      : events(events), placed(placed), times(times), machine(machine),
        prices(prices), chunkSeconds(chunkSeconds), streams(machine),
        deviceFree(deviceFree) {
    assert(llvm::all_of(placed,
                        [&](const Placed &entry) {
                          auto beforeWindow = [&](std::optional<Ref> ref) {
                            return !ref || ref->placed || ref->index < begin;
                          };
                          return llvm::all_of(entry.inputs, beforeWindow) &&
                                 beforeWindow(entry.supplier) &&
                                 beforeWindow(entry.issueAfter) &&
                                 llvm::all_of(entry.previousChunks,
                                              [](Ref earlier) {
                                                return earlier.placed;
                                              });
                        }) &&
           "an entry reads an unplaced event only before the window");
    start.assign(placed.size(), 0);
    finish.assign(placed.size(), 0);
    transferOf.assign(placed.size(), std::nullopt);
    timed.assign(placed.size(), false);
    for (const OutsideCollective &collective : outside)
      outsideTransfer[collective.event] = std::nullopt;
    // Chunks of a program input's collective don't wait on the device, nor
    // do the chain's later steps, which only transfers release.
    for (auto [index, entry] : llvm::enumerate(placed)) {
      if (!entry.communication || entry.kind != Placed::Kind::Chunk)
        continue;
      std::optional<unsigned> after;
      if (entry.supplier) {
        if (!entry.supplier->placed ||
            placed[entry.supplier->index].kind != Placed::Kind::Chunk ||
            !transferOf[entry.supplier->index])
          continue;
        after = transferOf[entry.supplier->index];
      }
      transferOf[index] = streams.add(
          chunkOf(std::get<CommEvent>(events.events[entry.event].body),
                  entry.count),
          after ? std::nullopt : std::optional<double>(0), after,
          {Tier::Placed, index}, previousTransfers(entry));
    }
    SmallVector<OutsideCollective> pending(outside);
    SmallVector<unsigned> offLink;
    for (auto [index, entry] : llvm::enumerate(placed))
      if (entry.kind == Placed::Kind::Original && entry.communication &&
          !outsideTransfer.count(entry.event))
        offLink.push_back(index);
    timeReleased(pending, offLink);
    for (unsigned index = 0; index < placed.size(); ++index) {
      if (!timed[index])
        time(index);
      timeReleased(pending, offLink);
    }
    assert(pending.empty() && "every outside collective's releasers are timed");
  }

  double ready(Ref ref) {
    if (std::optional<unsigned> transfer = transferFor(ref))
      return streams.finish(*transfer);
    return ref.placed ? finish[ref.index] : times.finish[ref.index];
  }

  // The finish of the outside collective `event` in the streams.
  double outsideFinish(unsigned event) {
    return streams.finish(*outsideTransfer.lookup(event));
  }

  SmallVector<double> start, finish;
  // Where the device is free after the last entry.
  double deviceFree;
  // The device time of the run's kernel chunks, splits and joins.
  double runDeviceSeconds = 0;

private:
  double memoryBandwidth() const {
    return machine.channels[machine.memory].capacity;
  }

  void time(unsigned index) {
    const Placed &entry = placed[index];
    timed[index] = true;
    if (entry.communication) {
      timeCommunication(index);
      return;
    }
    double begin = deviceFree;
    for (Ref input : entry.inputs)
      begin = std::max(begin, ready(input));
    double seconds = 0;
    switch (entry.kind) {
    case Placed::Kind::Original:
      seconds = std::get<KernelEvent>(events.events[entry.event].body).seconds;
      break;
    case Placed::Kind::Split:
      seconds = 2 * entry.bytes / entry.count / memoryBandwidth();
      runDeviceSeconds += seconds;
      break;
    case Placed::Kind::Join:
      seconds = 2 * entry.bytes / memoryBandwidth();
      runDeviceSeconds += seconds;
      break;
    case Placed::Kind::Chunk:
      seconds = flooredChunk(entry, begin);
      runDeviceSeconds += seconds;
      break;
    }
    start[index] = begin;
    finish[index] = begin + seconds;
    deviceFree = finish[index];
  }

  // The chord price of a kernel chunk, stretched by the memory floor: its
  // bytes and the run's transfers moving beside it share the memory channel.
  // The overlap grows with the duration, so the floor is iterated to its
  // fixed point.
  double flooredChunk(const Placed &entry, double begin) {
    double chord = chunkSeconds(entry.event, entry.count);
    double whole = prices.whole(entry.event);
    double bytes =
        std::min(prices.memoryBytes(entry.event), whole * memoryBandwidth()) /
        entry.count;
    double seconds = chord;
    for (unsigned pass = 0; pass < 4; ++pass) {
      double moved = streams.bytesMoved(begin, begin + seconds);
      seconds = std::max(chord, (bytes + machine.eventMemoryFactor * moved) /
                                    memoryBandwidth());
    }
    return seconds;
  }

  // The event `ref` stands for: a placed entry's, or the unplaced event.
  unsigned eventOf(Ref ref) const {
    return ref.placed ? placed[ref.index].event : ref.index;
  }

  // The transfer timing `ref`: a placed chunk's, or an outside collective's.
  std::optional<unsigned> transferFor(Ref ref) const {
    if (ref.placed)
      return transferOf[ref.index];
    return outsideTransfer.lookup(ref.index);
  }

  // Whether `ref` is an outside collective in the streams.
  bool isOutside(Ref ref) const {
    return (!ref.placed || placed[ref.index].kind == Placed::Kind::Original) &&
           outsideTransfer.count(eventOf(ref));
  }

  // How far the releasers delay what they release beyond their frozen
  // finishes, at least 0.
  double shiftOf(std::initializer_list<std::optional<Ref>> releasers) {
    double shift = 0;
    for (const std::optional<Ref> &releaser : releasers)
      if (releaser)
        shift = std::max(shift,
                         ready(*releaser) - times.finish[eventOf(*releaser)]);
    return shift;
  }

  // Times what is timed against frozen times as soon as its releasers are
  // known, so each is timed or added when it is released, as ChunkStreams
  // asks: the `pending` outside collectives, added to the streams, and the
  // `offLink` placed collectives outside the run, which ready() reads at
  // their frozen times plus their releasers' shift. A releaser is known once
  // timed or added; one the window doesn't place is known at once. Event and
  // placed order take a chain's steps in turn, and a pass repeats while one
  // releases another.
  void timeReleased(SmallVectorImpl<OutsideCollective> &pending,
                    SmallVectorImpl<unsigned> &offLink) {
    auto known = [&](const std::optional<Ref> &releaser) {
      if (!releaser)
        return true;
      if (isOutside(*releaser))
        return transferFor(*releaser).has_value();
      return !releaser->placed || timed[releaser->index];
    };
    for (bool progress = true; progress;) {
      progress = false;
      llvm::erase_if(offLink, [&](unsigned index) {
        const Placed &entry = placed[index];
        if (timed[index] || !known(entry.supplier) || !known(entry.issueAfter))
          return timed[index];
        time(index);
        progress = true;
        return true;
      });
      llvm::erase_if(pending, [&](const OutsideCollective &collective) {
        if (!known(collective.supplier) || !known(collective.issueAfter))
          return false;
        addOutside(collective);
        progress = true;
        return true;
      });
    }
  }

  void addOutside(const OutsideCollective &collective) {
    unsigned event = collective.event;
    const auto &comm = std::get<CommEvent>(events.events[event].body);
    std::optional<unsigned> after;
    if (collective.supplier)
      after = transferFor(*collective.supplier);
    std::optional<double> release;
    double shift = 0;
    if (after) {
      assert(!collective.issueAfter &&
             "only a chain's head, supplied by a kernel, has an issue point");
    } else {
      release = 0;
      for (const std::optional<Ref> &releaser :
           {collective.supplier, collective.issueAfter})
        if (releaser)
          release = std::max(*release, ready(*releaser));
      shift = shiftOf({collective.supplier, collective.issueAfter});
    }
    LayoutOrder order =
        collective.placedAt
            ? LayoutOrder{Tier::Placed, *collective.placedAt}
            : LayoutOrder{collective.pastWindow ? Tier::Past : Tier::Ahead,
                          event};
    unsigned transfer =
        streams.addOutside(comm, release, after, order,
                           {times.start[event], times.finish[event]}, shift);
    outsideTransfer[event] = transfer;
    if (collective.placedAt)
      transferOf[*collective.placedAt] = transfer;
  }

  void timeCommunication(unsigned index) {
    const Placed &entry = placed[index];
    const auto &comm = std::get<CommEvent>(events.events[entry.event].body);
    if (entry.kind == Placed::Kind::Original) {
      if (outsideTransfer.count(entry.event)) {
        assert(transferOf[index] &&
               "an outside collective is added before the window reaches it");
        return;
      }
      // Outside the run and off its links: its frozen time, delayed as far as
      // a join delays what it reads, or the run delays its issue point.
      double shift = shiftOf({entry.supplier, entry.issueAfter});
      start[index] = times.start[entry.event] + shift;
      finish[index] = times.finish[entry.event] + shift;
      return;
    }
    if (transferOf[index])
      return;
    assert(entry.supplier && "a program input's chunks are added first");
    std::optional<double> release;
    std::optional<unsigned> after;
    if (entry.supplier->placed && transferOf[entry.supplier->index])
      after = transferOf[entry.supplier->index];
    else
      release = ready(*entry.supplier);
    transferOf[index] =
        streams.add(chunkOf(comm, entry.count), release, after,
                    {Tier::Placed, index}, previousTransfers(entry));
  }

  // The transfers of a chain head's previous chunks when the chunks are
  // collectives of their own (chunksAreCollectives). Chunks are added in
  // layout order, so they are already in the streams.
  SmallVector<unsigned, 1> previousTransfers(const Placed &entry) const {
    SmallVector<unsigned, 1> previous;
    if (!chunksAreCollectives(machine))
      return previous;
    for (Ref earlier : entry.previousChunks) {
      assert(earlier.placed && transferOf[earlier.index] &&
             "a chain's previous chunk is added before it");
      previous.push_back(*transferOf[earlier.index]);
    }
    return previous;
  }

  const EventList &events;
  ArrayRef<Placed> placed;
  const FrozenTimes &times;
  const Machine &machine;
  ChunkPrices &prices;
  ChunkSeconds chunkSeconds;
  ChunkStreams streams;
  SmallVector<std::optional<unsigned>> transferOf;
  // Per entry, whether it is timed (or added to the streams).
  SmallVector<bool> timed;
  // Per outside collective, its transfer once added.
  llvm::DenseMap<unsigned, std::optional<unsigned>> outsideTransfer;
};

//===----------------------------------------------------------------------===//
// Runs from their items.
//===----------------------------------------------------------------------===//

// Whether a run's split or join takes device time under `charge`: the one
// rule describeRun's marks and the stall screen's forced copies both follow.
bool chargesSplitOrJoin(SplitJoinCharge charge) {
  return charge == SplitJoinCharge::Pass;
}

// Fills `run`'s stages, splits and joins from its items, each split and join
// marked charged as `charge` says. A kernel item's stage is one more than that
// of the item supplying any collective it reads, through the run; a collective
// read from outside the run starts a stage.
void describeRun(ChunkRun &run, const EventList &events,
                 ArrayRef<SmallVector<unsigned>> readers, ChunkPrices &prices,
                 SplitJoinCharge charge) {
  llvm::sort(run.items,
             [](const ChunkRun::Item &one, const ChunkRun::Item &other) {
               return one.event < other.event;
             });
  llvm::DenseMap<unsigned, unsigned> stage;
  auto inRun = [&](unsigned event) { return run.find(event) != nullptr; };
  // The stage a collective's readers in the run start: one past its chain's
  // supplier's, or 1 when that supplier is not in the run.
  auto afterCollective = [&](unsigned step) {
    std::optional<unsigned> supplier =
        chainSupplier(events, chainEndingAt(events, step).front());
    if (!supplier || !inRun(*supplier))
      return 1u;
    return stage.lookup(*supplier) + 1;
  };
  SmallVector<unsigned> kernels;
  for (const ChunkRun::Item &item : run.items) {
    const auto *kernel =
        std::get_if<KernelEvent>(&events.events[item.event].body);
    if (!kernel)
      continue;
    unsigned level = 0;
    for (unsigned input : kernel->inputs) {
      if (!inRun(input))
        continue;
      level = std::max(level, isKernel(events.events[input])
                                  ? stage.lookup(input)
                                  : afterCollective(input));
    }
    stage[item.event] = level;
    kernels.push_back(item.event);
  }
  SmallVector<unsigned> levels;
  for (unsigned kernel : kernels)
    levels.push_back(stage[kernel]);
  llvm::sort(levels);
  levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
  run.stages.assign(levels.size(), {});
  for (unsigned kernel : kernels)
    run.stages[llvm::lower_bound(levels, stage[kernel]) - levels.begin()]
        .push_back(kernel);

  run.splits.clear();
  run.joins.clear();
  bool charged = chargesSplitOrJoin(charge);
  auto addSplit = [&](unsigned reader, unsigned source) {
    if (llvm::none_of(run.splits, [&](const ChunkRun::Split &split) {
          return split.source == source;
        }))
      run.splits.push_back(
          {reader, source, prices.outputBytes(source), charged});
  };
  for (const ChunkRun::Item &item : run.items) {
    const Event &event = events.events[item.event];
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      for (unsigned input : kernel->inputs)
        if (!inRun(input) && digitBefore(events.events[input], item.digit))
          addSplit(item.event, input);
    } else if (std::optional<unsigned> supplier =
                   std::get<CommEvent>(event.body).supplier;
               supplier && !inRun(*supplier)) {
      addSplit(item.event, *supplier);
    }
    if (llvm::any_of(readers[item.event],
                     [&](unsigned reader) { return !inRun(reader); }))
      run.joins.push_back(
          {item.event, prices.outputBytes(item.event), charged});
  }
}

//===----------------------------------------------------------------------===//
// Side walks: the kernels a run takes beside a stalled collective.
//===----------------------------------------------------------------------===//

// The producer side grows back from the stalled chain's supplier, the
// consumer side forward from the stalled operator.
enum class Side { Producer, Consumer };

// A kernel a side walk takes, with its carried digit the run would use.
struct SideItem {
  unsigned event;
  CarriedDigit digit;
};

// Whether a walk may take `event` using its carried `digit`, beyond what
// every walk checks. Planning admits a kernel no other run uses by another
// digit and that carries the digit at its largest count; a walk without one
// takes any.
using Admits = function_ref<bool(unsigned event, const CarriedDigit &digit)>;

// What every side walk on a list reads, and the steps of the walk.
//
// Adjacency is in the list's own order: when a rollout scheduled the list,
// the scheduled order, which is the device's.
struct WalkContext {
  const EventList &events;
  ArrayRef<SmallVector<unsigned>> readers;
  // Per event; empty puts every event in one section.
  ArrayRef<unsigned> sections;
  ChunkPrices &prices;
  const ChunkRunOptions &options;

  unsigned sectionOf(unsigned event) const {
    return sections.empty() ? 0 : sections[event];
  }

  // The kernel event before (`step` -1) or after (+1) `event` in the list.
  std::optional<unsigned> adjacentKernel(unsigned event, int step) const {
    for (int index = int(event) + step;
         index >= 0 && index < int(events.events.size()); index += step)
      if (isKernel(events.events[index]))
        return index;
    return std::nullopt;
  }

  // Whether the kernel `event` carries `digit` at the digit's largest count.
  bool carriedAtLargest(unsigned event, const CarriedDigit &digit) const {
    SmallVector<unsigned> counts = allowedChunkCounts(digit, options.maxChunks);
    return counts.empty() || prices.carriesAt(event, digit, counts.back());
  }

  // Whether a kernel of a run with `items` reads a collective its group
  // defers (deferredByGroup), which expansion would lay out after that
  // kernel's chunks: the run breaks ChunkRun's invariant.
  bool readsDeferredChain(ArrayRef<unsigned> items) const {
    auto isItem = [&](unsigned event) {
      return llvm::is_contained(items, event);
    };
    SmallVector<unsigned> kernels;
    for (unsigned item : items)
      if (isKernel(events.events[item]))
        kernels.push_back(item);
    llvm::sort(kernels);
    for (unsigned first = 0; first < kernels.size();) {
      SmallVector<unsigned> group =
          groupFrom(events, kernels[first], events.events.size(), isItem);
      SmallVector<unsigned> deferred = deferredByGroup(events, group, isItem);
      for (unsigned kernel : group)
        for (unsigned input :
             std::get<KernelEvent>(events.events[kernel].body).inputs)
          if (llvm::is_contained(deferred, input))
            return true;
      first += group.size();
    }
    return false;
  }

  // Whether `event` reads or is read by an item of `itemDigits`.
  bool
  connectedToItems(unsigned event,
                   const std::map<unsigned, CarriedDigit> &itemDigits) const {
    return llvm::any_of(llvm::make_first_range(itemDigits), [&](unsigned item) {
      return llvm::is_contained(readers[item], event) ||
             llvm::is_contained(readers[event], item);
    });
  }

  // The digit of `event` that continues every item of `itemDigits` it reads
  // or is read by, on the tensor between them; none when it is connected to
  // no item, or no one digit does.
  std::optional<CarriedDigit>
  continuingDigit(unsigned event,
                  const std::map<unsigned, CarriedDigit> &itemDigits) const {
    if (!connectedToItems(event, itemDigits))
      return std::nullopt;
    return uniqueDigit(events.events[event], [&](const CarriedDigit &digit) {
      for (const auto &[item, itemDigit] : itemDigits) {
        if (llvm::is_contained(readers[item], event) &&
            !continues(itemDigit, digit))
          return false;
        if (llvm::is_contained(readers[event], item) &&
            !continues(digit, itemDigit))
          return false;
      }
      return true;
    });
  }

  // The first item of `side` for the digit `chainDigit` of the collective
  // chain ending at `chainEnd`, which the kernel `op` reads: the chain's
  // supplier with its digit the chain continues, in the operator's section,
  // or the operator with its digit continuing the chain's. None when that
  // kernel has no price or no such digit it is admitted by.
  std::optional<SideItem> start(unsigned op, unsigned chainEnd, Side side,
                                const CarriedDigit &chainDigit,
                                Admits admits) const {
    unsigned event;
    std::optional<CarriedDigit> digit;
    if (side == Side::Producer) {
      std::optional<unsigned> supplier =
          chainSupplier(events, chainEndingAt(events, chainEnd).front());
      if (!supplier || !isKernel(events.events[*supplier]) ||
          sectionOf(*supplier) != sectionOf(op) || prices.whole(*supplier) <= 0)
        return std::nullopt;
      event = *supplier;
      digit = digitBefore(events.events[event], chainDigit);
    } else {
      if (prices.whole(op) <= 0)
        return std::nullopt;
      event = op;
      digit = digitAfter(events.events[event], chainDigit);
    }
    if (!digit || (admits && !admits(event, *digit)))
      return std::nullopt;
    return SideItem{event, *digit};
  }

  // The kernel a walk on `side` meets after `from`, when it is in `section`
  // and has a price.
  std::optional<unsigned> neighbour(unsigned from, Side side,
                                    unsigned section) const {
    std::optional<unsigned> next =
        adjacentKernel(from, side == Side::Producer ? -1 : 1);
    if (!next || sectionOf(*next) != section || prices.whole(*next) <= 0)
      return std::nullopt;
    return next;
  }

  // The item a walk on `side` can take after `from`, in `section`.
  std::optional<SideItem>
  nextItem(unsigned from, Side side, unsigned section,
           const std::map<unsigned, CarriedDigit> &itemDigits,
           Admits admits) const {
    std::optional<unsigned> next = neighbour(from, side, section);
    if (!next)
      return std::nullopt;
    std::optional<CarriedDigit> digit = continuingDigit(*next, itemDigits);
    if (!digit || (admits && !admits(*next, *digit)))
      return std::nullopt;
    return SideItem{*next, *digit};
  }
};

// One side's walk from its first item (WalkContext::start), an item per
// `next` call; the caller stops it, at its work cap.
//
// The walk takes the adjacent kernel beyond its last item while that kernel
// is in the first item's section, has a price, carries one digit continuing
// every item it is connected to (`itemDigits`) and is admitted by it, and
// leaves no kernel of its group reading a collective the group defers
// (WalkContext::readsDeferredChain). It stops at `runReach` items.
//
// `itemDigits` holds the run's items so far, the stalled chain's steps among
// them, and receives each item taken. A two-sided run shares it between its
// two walks, so each side's next kernel is checked against the other side's
// items too.
class SideWalk {
public:
  // `admits` is held by reference and must outlive the walk.
  SideWalk(const WalkContext &context, Side side, std::optional<SideItem> start,
           std::map<unsigned, CarriedDigit> &itemDigits, Admits admits)
      : context(context), side(side), first(start), itemDigits(itemDigits),
        admits(admits) {}

  // Takes the side's next item; none when the walk stops there. A stopped
  // walk asked again checks the same kernel again.
  std::optional<SideItem> next() {
    if (last && taken >= context.options.runReach) {
      reachStopped = true;
      return std::nullopt;
    }
    std::optional<SideItem> item =
        last ? context.nextItem(*last, side, context.sectionOf(first->event),
                                itemDigits, admits)
             : first;
    if (!item) {
      stoppedShort = true;
      return std::nullopt;
    }
    // The kernel is checked against the items both ways, as the reader of a
    // collective an item releases and as the releaser of one an item reads:
    // a producer walk takes a reader before its supplier. The walk stops at
    // such a collective even when it could join the run, since work beyond
    // it falls in another stage and serves that collective's stall instead.
    SmallVector<unsigned> items =
        llvm::to_vector(llvm::make_first_range(itemDigits));
    items.push_back(item->event);
    if (context.readsDeferredChain(items)) {
      stoppedShort = true;
      return std::nullopt;
    }
    itemDigits[item->event] = item->digit;
    last = item->event;
    ++taken;
    return item;
  }

  // Whether the walk stopped at `runReach` items.
  bool stoppedAtReach() const { return reachStopped; }

  // Once `next` stopped the walk short of `runReach`, the kernel it stopped
  // at when that kernel has no dataflow link to any item yet carries a digit
  // of the walk's extent. Digit names are per tensor, so such a kernel can't
  // continue the walk's digit by name, but it would split as finely.
  std::optional<unsigned> unlinkedNeighbour() const {
    if (!last || !stoppedShort)
      return std::nullopt;
    std::optional<unsigned> next =
        context.neighbour(*last, side, context.sectionOf(first->event));
    if (!next || context.connectedToItems(*next, itemDigits) ||
        llvm::none_of(context.events.events[*next].carries,
                      [&](const CarriedDigit &digit) {
                        return digit.extent == first->digit.extent;
                      }))
      return std::nullopt;
    return next;
  }

private:
  const WalkContext &context;
  Side side;
  std::optional<SideItem> first;
  std::map<unsigned, CarriedDigit> &itemDigits;
  Admits admits;
  // The item taken last, and how many were taken.
  std::optional<unsigned> last;
  unsigned taken = 0;
  // Whether `next` stopped at `runReach`, or before it.
  bool reachStopped = false;
  bool stoppedShort = false;
};

//===----------------------------------------------------------------------===//
// Planning.
//===----------------------------------------------------------------------===//

class Planner {
public:
  Planner(const EventList &events, const FrozenTimes &times,
          ChunkPrices &prices, const Machine &machine,
          const ChunkRunOptions &options, ArrayRef<unsigned> sections,
          HeldMemory memory, ArrayRef<ChunkRun> seed)
      : events(events), times(times), prices(prices), machine(machine),
        options(options), sections(sections), memory(memory),
        readers(readersOf(events)),
        walks{events, readers, sections, prices, options} {
    claimed.assign(events.events.size(), std::nullopt);
    for (const ChunkRun &run : seed) {
      runs.push_back(run);
      claim(runs.size() - 1);
    }
    for (auto [index, event] : llvm::enumerate(events.events)) {
      const auto *comm = std::get_if<CommEvent>(&event.body);
      if (!comm)
        continue;
      SmallVector<unsigned> links = linksOf(machine, *comm);
      llvm::sort(links);
      links.erase(std::unique(links.begin(), links.end()), links.end());
      for (unsigned link : links) {
        LinkEvents &onLink = byLink[link];
        onLink.events.push_back(index);
        onLink.longest =
            std::max(onLink.longest, times.finish[index] - times.start[index]);
      }
    }
    for (auto &entry : byLink)
      llvm::stable_sort(entry.second.events, [&](unsigned one, unsigned other) {
        return times.start[one] < times.start[other];
      });
    for (double finish : times.finish)
      programFinish = std::max(programFinish, finish);
  }
  // `walks` reads this planner's `readers`, so a copy would read the
  // original's.
  Planner(const Planner &) = delete;
  Planner &operator=(const Planner &) = delete;

  RunPlan plan(ArrayRef<Stall> stalls) {
    RunPlan result;
    SmallVector<std::pair<double, unsigned>> order;
    for (auto [index, stall] : llvm::enumerate(stalls))
      order.push_back({stall.recoverable, index});
    llvm::stable_sort(order, [](const auto &one, const auto &other) {
      return one.first > other.first;
    });
    for (unsigned index : llvm::make_second_range(order))
      result.stalls.push_back(serve(stalls[index]));

    // Live runs, renumbered.
    SmallVector<std::optional<unsigned>> renumber(runs.size());
    for (auto [index, run] : llvm::enumerate(runs)) {
      if (!run)
        continue;
      renumber[index] = result.runs.size();
      describeRun(*run, events, readers, prices, options.splitJoin);
      result.runs.push_back(std::move(*run));
    }
    for (StallPlan &stall : result.stalls)
      if (stall.run)
        stall.run = renumber[*stall.run];
    checkCap(result.runs);
    return result;
  }

private:
  unsigned eventCount() const { return events.events.size(); }

  unsigned sectionOf(unsigned event) const { return walks.sectionOf(event); }

  // Whether `event` may be an item using its carried `digit`: no run uses
  // another of its digits.
  bool claimable(unsigned event, const CarriedDigit &digit) const {
    return !claimed[event] ||
           runs[*claimed[event]]->find(event)->digit == digit;
  }

  // What a planning walk admits: a kernel `claimable` by the digit and
  // carrying it at its largest count.
  auto takes() const {
    return [this](unsigned event, const CarriedDigit &digit) {
      return claimable(event, digit) && walks.carriedAtLargest(event, digit);
    };
  }

  bool usable(unsigned event, const CarriedDigit &digit) const {
    return carries(events.events[event], digit) && claimable(event, digit);
  }

  bool chainUsable(ArrayRef<unsigned> chain, const CarriedDigit &digit) const {
    return llvm::all_of(chain,
                        [&](unsigned step) { return usable(step, digit); });
  }

  StallPlan serve(const Stall &stall) {
    StallPlan result;
    result.stall = stall;
    result.candidates = candidatesFor(stall);
    double latency = lns::chainLatency(events, stall.input);

    std::optional<unsigned> chosen;
    double best = -kInfinity;
    for (const RunCandidate &candidate : result.candidates)
      if (eligible(candidate))
        best = std::max(best, *candidate.g);
    auto rank = [](const RunCandidate &candidate) {
      return std::make_tuple(
          candidate.itemCount(), candidate.k,
          std::max(candidate.producer.size(), candidate.consumer.size()),
          unsigned(candidate.shape), -*candidate.g);
    };
    for (auto [index, candidate] : llvm::enumerate(result.candidates)) {
      if (!eligible(candidate) || *candidate.g < best - latency)
        continue;
      if (!chosen || rank(candidate) < rank(result.candidates[*chosen]))
        chosen = index;
    }
    if (!chosen)
      return result;
    result.chosen = chosen;
    adopt(result, result.candidates[*chosen]);
    return result;
  }

  bool eligible(const RunCandidate &candidate) const {
    return candidate.g && *candidate.g > leastPositiveGain(programFinish) &&
           !candidate.refusedByMemory;
  }

  double chainTransfer(unsigned last) const {
    return chainSeconds(events, machine, last) -
           lns::chainLatency(events, last);
  }

  // Whether every event of `group` is in `section`.
  bool inSection(ArrayRef<unsigned> group, unsigned section) const {
    return llvm::all_of(
        group, [&](unsigned event) { return sectionOf(event) == section; });
  }

  // Every item of a candidate is in the stalled operator's section, so no run
  // crosses a call boundary: the stalled chain, the supplier, the co-stall's
  // chain for fan-in, each side's walk and each reader joined.
  SmallVector<RunCandidate, 0> candidatesFor(const Stall &stall) {
    SmallVector<RunCandidate, 0> candidates;
    unsigned section = sectionOf(stall.op);
    SmallVector<unsigned> chain = chainEndingAt(events, stall.input);
    if (!inSection(chain, section))
      return candidates;
    double transfer = chainTransfer(stall.input);
    double latency = lns::chainLatency(events, stall.input);
    SmallVector<unsigned> coChain;
    if (stall.coStall && !isKernel(events.events[*stall.coStall]) &&
        !isHeldChain(events, *stall.coStall))
      coChain = chainEndingAt(events, *stall.coStall);

    for (const CarriedDigit &digit : commonDigits(events, chain)) {
      if (!chainUsable(chain, digit))
        continue;
      std::optional<SideItem> producerStart =
          walks.start(stall.op, stall.input, Side::Producer, digit, takes());
      std::optional<SideItem> consumerStart =
          walks.start(stall.op, stall.input, Side::Consumer, digit, takes());
      bool producerSide = producerStart.has_value();
      bool consumerSide = consumerStart.has_value();
      bool bothSides = producerSide && consumerSide;
      std::optional<CarriedDigit> coDigit;
      if (!coChain.empty())
        coDigit = fanInDigit(events, stall.op, digit, *stall.coStall);
      bool fanIn = coDigit && inSection(coChain, section) &&
                   chainUsable(coChain, *coDigit);
      for (unsigned k : allowedChunkCounts(digit, options.maxChunks)) {
        auto make = [&](RunShape shape, bool withCoStall) {
          RunCandidate candidate;
          candidate.digit = digit;
          candidate.k = k;
          candidate.shape = shape;
          candidate.fanIn = withCoStall;
          candidate.collectives.append(chain);
          for (unsigned step : chain)
            candidate.itemDigits[step] = digit;
          if (withCoStall) {
            candidate.collectives.append(coChain);
            for (unsigned step : coChain)
              candidate.itemDigits[step] = *coDigit;
          }
          llvm::sort(candidate.collectives);
          double recover =
              withCoStall ? stall.seconds : stall.waitOnDependencies;
          grow(candidate, recover, transfer, latency, producerStart,
               consumerStart);
          bool hasSides =
              (shape == RunShape::Consumer || !candidate.producer.empty()) &&
              (shape == RunShape::Producer || !candidate.consumer.empty());
          if (candidate.budget <= 0 || !hasSides)
            return;
          score(candidate, stall);
          candidates.push_back(std::move(candidate));
        };
        if (producerSide)
          make(RunShape::Producer, false);
        if (bothSides) {
          make(RunShape::TwoSided, false);
          if (fanIn)
            make(RunShape::TwoSided, true);
        }
        if (consumerSide) {
          make(RunShape::Consumer, false);
          if (fanIn)
            make(RunShape::Consumer, true);
        }
      }
    }
    return candidates;
  }

  // Grows `candidate`'s sides by work to its shape's budget (see planRuns),
  // each side walking from its first item, `producer` or `consumer`.
  void grow(RunCandidate &candidate, double recover, double transfer,
            double latency, std::optional<SideItem> producer,
            std::optional<SideItem> consumer) {
    double k = candidate.k;
    bool twoSided = candidate.shape == RunShape::TwoSided;
    double budget = twoSided
                        ? std::min(latency + transfer, recover) * k / (k - 1)
                        : std::min(transfer, recover * k / (k - 1));
    // And the work that hides the latencies the chunks add, at 1 - 1/k of it.
    if (budget > 0)
      budget += addedLatency(machine, latency, candidate.k) * k / (k - 1);
    candidate.budget = budget;
    double producerWork = 0, consumerWork = 0;
    auto admits = takes();
    SideWalk producerWalk(walks, Side::Producer, producer, candidate.itemDigits,
                          admits);
    SideWalk consumerWalk(walks, Side::Consumer, consumer, candidate.itemDigits,
                          admits);
    auto take = [&](bool onProducer) -> bool {
      SideWalk &walk = onProducer ? producerWalk : consumerWalk;
      std::optional<SideItem> item = walk.next();
      candidate.reachStopped |= walk.stoppedAtReach();
      if (!item)
        return false;
      if (onProducer)
        candidate.producer.insert(candidate.producer.begin(), item->event);
      else
        candidate.consumer.push_back(item->event);
      (onProducer ? producerWork : consumerWork) += prices.whole(item->event);
      return true;
    };

    switch (candidate.shape) {
    case RunShape::Producer:
      while (producerWork < candidate.budget && take(true))
        ;
      break;
    case RunShape::Consumer:
      while (consumerWork < candidate.budget && take(false))
        ;
      break;
    case RunShape::TwoSided: {
      take(true);
      take(false);
      bool producerOpen = true, consumerOpen = true;
      while (producerWork + consumerWork < candidate.budget &&
             (producerOpen || consumerOpen)) {
        bool producer =
            producerOpen && (!consumerOpen || producerWork <= consumerWork);
        if (!take(producer))
          (producer ? producerOpen : consumerOpen) = false;
      }
      break;
    }
    }
  }

  // The candidate's run, its items holding the prefix of the digit's chunk
  // digits whose product is its count.
  ChunkRun runOf(const RunCandidate &candidate) const {
    ChunkRun run;
    run.digit = candidate.digit;
    SmallVector<unsigned> digits =
        allowedChunkDigits(candidate.digit, options.maxChunks);
    unsigned held = 0;
    for (unsigned count = 1; count != candidate.k; count *= digits[held++])
      assert(held < digits.size() && "k is a count the digit allows");
    run.extents.assign(digits.begin(), digits.begin() + held);
    run.largest = allowedChunkCounts(candidate.digit, options.maxChunks).back();
    auto add = [&](ArrayRef<unsigned> events) {
      for (unsigned event : events)
        run.items.push_back({event, candidate.itemDigits.at(event), held});
    };
    add(candidate.producer);
    add(candidate.consumer);
    add(candidate.collectives);
    add(candidate.readersJoined);
    describeRun(run, events, readers, prices, options.splitJoin);
    return run;
  }

  // Scores `candidate` (see planRuns) at the chord price: its kernel items'
  // chunk prices first, then readers join where that raises `g`.
  void score(RunCandidate &candidate, const Stall &stall) {
    auto [begin, last] = windowOf(candidate, stall);
    if (last + 1 - begin > options.windowEvents) {
      candidate.windowCapped = true;
      return;
    }
    unsigned largest =
        allowedChunkCounts(candidate.digit, options.maxChunks).back();
    llvm::DenseMap<unsigned, double> chunkPrice;
    for (unsigned item :
         llvm::concat<const unsigned>(candidate.producer, candidate.consumer)) {
      std::optional<double> price =
          prices.largestChunk(item, candidate.itemDigits.at(item), largest);
      if (!price) {
        candidate.unpriced = true;
        return;
      }
      chunkPrice[item] = *price;
    }
    auto chord = [&](unsigned event, unsigned count) {
      return chordPrice(prices.whole(event), chunkPrice.lookup(event), largest,
                        count);
    };
    double best = localGain(candidate, stall, chord).first;
    SmallVector<unsigned> kernels(candidate.producer);
    kernels.append(candidate.consumer);
    for (unsigned item : kernels) {
      for (unsigned reader : readers[item]) {
        if (isKernel(events.events[reader]) ||
            llvm::is_contained(candidate.collectives, reader) ||
            llvm::is_contained(candidate.readersJoined, reader))
          continue;
        SmallVector<unsigned> chain = chainStartingAt(events, readers, reader);
        // A held chain had slack, so no run takes it.
        if (!inSection(chain, sectionOf(stall.op)) ||
            isHeldChain(events, reader))
          continue;
        std::optional<CarriedDigit> digit =
            digitAfter(events.events[reader], candidate.itemDigits.at(item));
        if (!digit || !chainUsable(chain, *digit))
          continue;
        RunCandidate joined = candidate;
        joined.readersJoined.append(chain);
        for (unsigned step : chain)
          joined.itemDigits[step] = *digit;
        llvm::sort(joined.readersJoined);
        double gain = localGain(joined, stall, chord).first;
        if (gain > best) {
          candidate = std::move(joined);
          best = gain;
        }
      }
    }
    auto [gain, overhead] = localGain(candidate, stall, chord);
    candidate.g = gain;
    candidate.overhead = overhead;
    candidate.refusedByMemory = exceedsMemory(runOf(candidate));
  }

  bool exceedsMemory(const ChunkRun &run) const {
    if (memory.held.empty())
      return false;
    auto over = [&](unsigned point, double bytes) {
      return memory.held[point] + bytes > memory.capacity;
    };
    return llvm::any_of(run.splits,
                        [&](const ChunkRun::Split &split) {
                          return over(split.reader, split.bytes);
                        }) ||
           llvm::any_of(run.joins, [&](const ChunkRun::Join &join) {
             return over(join.item, join.bytes);
           });
  }

  // The first and last list events of the window `candidate`'s `g` times:
  // from its first item through its last kernel item, or through the stalled
  // operator for a producer-only run.
  std::pair<unsigned, unsigned> windowOf(const RunCandidate &candidate,
                                         const Stall &stall) const {
    unsigned begin = candidate.collectives.front();
    for (ArrayRef<unsigned> items :
         {ArrayRef<unsigned>(candidate.producer),
          ArrayRef<unsigned>(candidate.consumer),
          ArrayRef<unsigned>(candidate.readersJoined)})
      if (!items.empty())
        begin = std::min(begin, items.front());
    unsigned last =
        candidate.consumer.empty() ? stall.op : candidate.consumer.back();
    return {begin, last};
  }

  // The collectives outside `run` that use one of its collectives' links and
  // whose frozen admission-to-finish overlaps [spanStart, spanEnd), in
  // ascending order.
  SmallVector<unsigned> outsideCollectives(const ChunkRun &run,
                                           double spanStart,
                                           double spanEnd) const {
    SmallVector<unsigned> links;
    for (const ChunkRun::Item &item : run.items)
      if (const auto *comm =
              std::get_if<CommEvent>(&events.events[item.event].body))
        links.append(linksOf(machine, *comm));
    llvm::sort(links);
    links.erase(std::unique(links.begin(), links.end()), links.end());
    SmallVector<unsigned> outside;
    for (unsigned link : links) {
      const LinkEvents &onLink = byLink.find(link)->second;
      // Only an event admitted at most `longest` before the span can still
      // be in flight when it starts.
      const unsigned *first =
          llvm::partition_point(onLink.events, [&](unsigned event) {
            return times.start[event] < spanStart - onLink.longest;
          });
      for (const unsigned *event = first;
           event != onLink.events.end() && times.start[*event] < spanEnd;
           ++event)
        if (times.finish[*event] > spanStart && !run.find(*event))
          outside.push_back(*event);
    }
    llvm::sort(outside);
    outside.erase(std::unique(outside.begin(), outside.end()), outside.end());
    return outside;
  }

  // `g` and the device overhead of `candidate` with kernel chunks at
  // `chunkSeconds` (see planRuns).
  std::pair<double, double>
  localGain(const RunCandidate &candidate, const Stall &stall,
            LocalTiming::ChunkSeconds chunkSeconds) const {
    ChunkRun run = runOf(candidate);
    auto [begin, last] = windowOf(candidate, stall);
    bool producerOnly = candidate.consumer.empty();
    unsigned end = last + 1;

    RunLayout layout(events, run, readers);
    layout.build(begin, end);
    double deviceFree = 0;
    if (std::optional<unsigned> before = walks.adjacentKernel(begin, -1))
      deviceFree = times.finish[*before];
    // The span starts where the run's first chunk can be released: at 0 for
    // a program input's collective, else on the device.
    bool fromStart = llvm::any_of(run.items, [&](const ChunkRun::Item &item) {
      const auto *comm =
          std::get_if<CommEvent>(&events.events[item.event].body);
      return comm && !comm->supplier;
    });
    SmallVector<OutsideCollective> outside;
    for (unsigned event : outsideCollectives(run, fromStart ? 0 : deviceFree,
                                             times.finish[last])) {
      outside.push_back(layout.outside(event));
      outside.back().pastWindow = event >= end;
    }
    LocalTiming timing(events, layout.placed, outside, times, machine, prices,
                       chunkSeconds, begin, deviceFree);

    double gain;
    if (producerOnly)
      gain = times.start[stall.op] - timing.start[*layout.originalOf[stall.op]];
    else
      gain = times.finish[last] - timing.deviceFree;

    double overhead = timing.runDeviceSeconds;
    for (unsigned item :
         llvm::concat<const unsigned>(candidate.producer, candidate.consumer))
      overhead -= prices.whole(item);
    double memoryBandwidth = machine.channels[machine.memory].capacity;
    for (const ChunkRun::Join &join : layout.unplacedJoins) {
      if (!join.charged)
        continue;
      gain -= 2 * join.bytes / memoryBandwidth;
      overhead += 2 * join.bytes / memoryBandwidth;
    }

    // Collectives outside the run that finish later than they ran, unless a
    // kernel the window times reads their chain: those a join releases later,
    // and those the streams delay, by the largest delay of their chain's
    // steps there. A chain counts once, at the larger of the two, by its head,
    // and is charged only the part of its delay beyond its slack: a chain
    // read long after it finished, or never read before the program ends,
    // can finish later without delaying anything. The slack is the frozen
    // rollout's, so the charge can err either way: a delay beyond it may
    // already be covered by a later wait, and the run itself can move the
    // chain's reader or the program's end earlier and so take some of the
    // slack. The model over the whole plan judges both.
    std::map<unsigned, double> joinDelay, streamDelay;
    for (const ChunkRun::Item &item : run.items) {
      if (!layout.joinOf[item.event] || !isKernel(events.events[item.event]))
        continue;
      double delay = std::max(0.0, timing.finish[*layout.joinOf[item.event]] -
                                       times.finish[item.event]);
      for (unsigned reader : readers[item.event])
        if (!isKernel(events.events[reader]) && !run.find(reader))
          joinDelay[reader] = std::max(joinDelay[reader], delay);
    }
    for (const OutsideCollective &collective : outside) {
      double &delay = streamDelay[chainHead(events, collective.event)];
      delay = std::max(delay, timing.outsideFinish(collective.event) -
                                  times.finish[collective.event]);
    }
    std::map<unsigned, double> chainDelay(joinDelay);
    for (auto [head, delay] : streamDelay)
      chainDelay[head] = std::max(chainDelay[head], delay);
    for (auto [head, delay] : chainDelay) {
      SmallVector<unsigned> chain = chainStartingAt(events, readers, head);
      bool timed = llvm::any_of(chain, [&](unsigned step) {
        return llvm::any_of(readers[step], [&](unsigned use) {
          return isKernel(events.events[use]) && use >= begin && use < end;
        });
      });
      if (timed)
        continue;
      // A reader of an earlier step of a fanned-out chain can start before
      // its last step finishes, so the slack can be negative; the charge
      // never exceeds the delay itself.
      ChainSlack slack = chainSlack(events, times, readers, chain);
      double room =
          std::max(0.0, std::min(slack.seconds,
                                 programFinish - times.finish[slack.last]));
      gain -= std::max(0.0, delay - room);
    }
    return {gain, overhead};
  }

  // Makes the chosen candidate a run, or merges it into the runs it shares an
  // item with, a shared item taking the larger count. The walk took a shared
  // item only by the digit its run uses (claimable), so the runs agree on
  // it.
  void adopt(StallPlan &result, const RunCandidate &candidate) {
    ChunkRun fresh = runOf(candidate);
    SmallVector<unsigned> sharing;
    for (const ChunkRun::Item &item : fresh.items)
      if (claimed[item.event] &&
          !llvm::is_contained(sharing, *claimed[item.event]))
        sharing.push_back(*claimed[item.event]);
    if (sharing.empty()) {
      unsigned index = runs.size();
      runs.push_back(std::move(fresh));
      claim(index);
      result.outcome = StallPlan::Outcome::Kept;
      result.run = index;
      return;
    }

    ChunkRun merged = *runs[sharing.front()];
    for (unsigned other : ArrayRef<unsigned>(sharing).drop_front())
      mergeRun(merged, *runs[other]);
    mergeRun(merged, fresh);
    // Skip a merge that would leave a kernel reading a collective its group
    // defers: the merged groups can span what no walk crossed.
    SmallVector<unsigned> mergedEvents;
    for (const ChunkRun::Item &item : merged.items)
      mergedEvents.push_back(item.event);
    if (walks.readsDeferredChain(mergedEvents))
      return;
    assert(llvm::all_of(merged.items,
                        [&](const ChunkRun::Item &item) {
                          return merged.count(item) <= options.maxChunks;
                        }) &&
           "the longer of two prefixes within max-chunks is within it");
    for (unsigned other : sharing)
      runs[other].reset();
    runs[sharing.front()] = std::move(merged);
    claim(sharing.front());
    result.outcome = StallPlan::Outcome::Merged;
    result.run = sharing.front();
  }

  // Adds the items of `other` to `run`, which takes the longer of their
  // lists of chunk digits.
  static void mergeRun(ChunkRun &run, const ChunkRun &other) {
    ArrayRef<unsigned> shorter = run.extents, longer = other.extents;
    if (shorter.size() > longer.size())
      std::swap(shorter, longer);
    assert(llvm::equal(shorter, longer.take_front(shorter.size())) &&
           "runs sharing an item use digits of one extent, so one list of "
           "chunk digits is a prefix of the other");
    if (other.extents.size() > run.extents.size())
      run.extents = other.extents;
    for (const ChunkRun::Item &item : other.items)
      mergeItem(run, item);
  }

  // Adds `item` to `run`; an item already there keeps the longer prefix of
  // the chunk digits.
  static void mergeItem(ChunkRun &run, const ChunkRun::Item &item) {
    for (ChunkRun::Item &existing : run.items)
      if (existing.event == item.event) {
        assert(existing.digit == item.digit &&
               "runs merge only through items using the same digit");
        existing.held = std::max(existing.held, item.held);
        return;
      }
    run.items.push_back(item);
  }

  void claim(unsigned index) {
    for (const ChunkRun::Item &item : runs[index]->items)
      claimed[item.event] = index;
  }

  void checkCap(ArrayRef<ChunkRun> result) const {
#ifndef NDEBUG
    SmallVector<bool> seen(eventCount(), false);
    for (const ChunkRun &run : result)
      for (const ChunkRun::Item &item : run.items) {
        assert(!seen[item.event] && "an event is an item of at most one run");
        seen[item.event] = true;
        assert(run.count(item) <= options.maxChunks &&
               "no item is chunked more than max-chunks times");
      }
#else
    (void)result;
#endif
  }

  const EventList &events;
  const FrozenTimes &times;
  ChunkPrices &prices;
  const Machine &machine;
  const ChunkRunOptions &options;
  ArrayRef<unsigned> sections;
  HeldMemory memory;
  SmallVector<SmallVector<unsigned>> readers;
  WalkContext walks;
  // The runs so far; a run merged into another is reset.
  SmallVector<std::optional<ChunkRun>, 0> runs;
  // Per event, the run it is an item of.
  SmallVector<std::optional<unsigned>> claimed;
  // Per link, the communication events using it by frozen admission, and the
  // longest frozen time of one, so that a window finds those in flight
  // during its span from a range of admissions.
  struct LinkEvents {
    SmallVector<unsigned> events;
    double longest = 0;
  };
  llvm::DenseMap<unsigned, LinkEvents> byLink;
  // When the frozen rollout's last event finishes.
  double programFinish = 0;
};

} // namespace

FrozenTimes collapseTimes(const ExpandedList &expanded,
                          const CostRecord &record, unsigned originalCount) {
  using Kind = ExpandedList::Origin::Kind;
  FrozenTimes subEvents = frozenTimes(record, expanded.events.events.size());
  FrozenTimes times;
  times.start.assign(originalCount, kInfinity);
  times.finish.assign(originalCount, -kInfinity);
  times.critical.assign(originalCount, false);
  times.heldBehind.assign(originalCount, std::nullopt);
  // Per original event, its sub-event other than a split or join (both
  // kernels, which wait for no link) that finished last.
  SmallVector<std::optional<unsigned>> lastPart(originalCount);
  SmallVector<unsigned> chunkCount(originalCount, 0);
  for (auto [index, origin] : llvm::enumerate(expanded.origins)) {
    if (origin.kind == Kind::Split)
      continue;
    unsigned event = origin.event;
    if (origin.kind == Kind::Chunk)
      ++chunkCount[event];
    // A join finishes after its item's last chunk, so it only moves the
    // finish.
    if (origin.kind != Kind::Join) {
      times.start[event] = std::min(times.start[event], subEvents.start[index]);
      if (!lastPart[event] ||
          subEvents.finish[index] >= subEvents.finish[*lastPart[event]])
        lastPart[event] = index;
    }
    times.finish[event] =
        std::max(times.finish[event], subEvents.finish[index]);
    if (subEvents.critical[index])
      times.critical[event] = true;
  }
  // An event in chunks whose chunks serialise on a link has its last chunk
  // queued behind a sibling, which queued behind another; what the event
  // waited behind is the first holder outside it along that chain. Each step
  // moves to another chunk, so the walk takes fewer steps than the event has
  // chunks.
  for (auto [event, part] : llvm::enumerate(lastPart)) {
    if (!part)
      continue;
    std::optional<unsigned> holder = subEvents.heldBehind[*part];
    for ([[maybe_unused]] unsigned steps = 0;
         holder && expanded.origins[*holder].event == event; ++steps) {
      assert(steps < chunkCount[event] &&
             "sibling hold edges lead out of the event");
      holder = subEvents.heldBehind[*holder];
    }
    if (!holder)
      continue;
    const ExpandedList::Origin &origin = expanded.origins[*holder];
    assert((origin.kind == Kind::Original || origin.kind == Kind::Chunk) &&
           "a link holder is a collective or one of its chunks");
    times.heldBehind[event] = origin.event;
  }
  return times;
}

FrozenTimes frozenTimes(const CostRecord &record, unsigned eventCount) {
  FrozenTimes times;
  times.start.assign(eventCount, 0);
  times.finish.assign(eventCount, 0);
  times.critical.assign(eventCount, false);
  times.heldBehind.assign(eventCount, std::nullopt);
  for (unsigned event : record.criticalPath)
    times.critical[event] = true;
  for (const OpRecord &op : record.ops) {
    times.start[op.event] = op.start;
    times.finish[op.event] = op.finish;
  }
  for (const EventRecord &event : record.events) {
    times.start[event.event] = event.start;
    times.finish[event.event] = event.finish;
    times.heldBehind[event.event] = event.heldBehind;
  }
  return times;
}

SmallVector<Stall> findStalls(const EventList &events, const FrozenTimes &times,
                              const Machine &machine, bool carriedOnly,
                              unsigned holdEdges) {
  assert(!events.infeasible && "stalls are read from a run of a feasible list");
  assert(holdEdges >= 1 && "a hold walk takes at least one edge");
  double threshold = machine.launchLatency;
  // Only a holder's slack test reads them.
  std::optional<SmallVector<SmallVector<unsigned>>> readers;
  auto readersOnce = [&]() -> ArrayRef<SmallVector<unsigned>> {
    if (!readers)
      readers = readersOf(events);
    return *readers;
  };
  SmallVector<Stall> stalls;
  double previousFinish = 0;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    const auto *kernel = std::get_if<KernelEvent>(&event.body);
    if (!kernel)
      continue;
    double t0 = previousFinish;
    previousFinish = times.finish[index];
    double seconds = times.start[index] - t0;
    if (seconds < threshold || kernel->inputs.empty())
      continue;

    SmallVector<unsigned> inputs(kernel->inputs);
    llvm::sort(inputs);
    inputs.erase(std::unique(inputs.begin(), inputs.end()), inputs.end());
    llvm::stable_sort(inputs, [&](unsigned one, unsigned other) {
      return times.finish[one] > times.finish[other];
    });
    unsigned input = inputs.front();
    if (isKernel(events.events[input]) ||
        (carriedOnly && isHeldChain(events, input)))
      continue;
    SmallVector<CarriedDigit> digits =
        commonDigits(events, chainEndingAt(events, input));
    if (carriedOnly && digits.empty())
      continue;
    std::optional<unsigned> coStall;
    if (inputs.size() > 1 && times.finish[inputs[1]] - t0 >= threshold)
      coStall = inputs[1];
    // The chain may queue on its links behind collectives that no run at
    // this stall moves, so hiding it recovers at most its own time.
    double afterCoStall = times.finish[input] -
                          std::max(t0, coStall ? times.finish[*coStall] : t0);
    double ownTime = chainSeconds(events, machine, input);
    double waitOnDependencies = std::min(ownTime, afterCoStall);

    bool coStallCarries =
        coStall && coStallCanJoin(events, index, input, *coStall);
    // On a tie the critical path may run through the co-stall; a run that
    // takes it in (fan-in) moves that path too.
    bool critical =
        times.critical[input] || (coStallCarries && times.critical[*coStall]);
    if (waitOnDependencies < threshold && !coStallCarries)
      continue;
    Stall stall{unsigned(index),
                input,
                coStall,
                seconds,
                waitOnDependencies,
                coStallCarries ? seconds : waitOnDependencies,
                critical};
    SmallVector<unsigned> walkedHeads;
    stall.holder = walkHoldEdges(events, times, input, holdEdges, walkedHeads);
    if (stall.holder) {
      stall.holder->kind =
          holderKindOf(events, times, machine, readersOnce, index, input,
                       coStall, stall.holder->event);
      // W leaves out every chain the hold walk went through: where the
      // operator reads one, the input's chain waited behind it, directly or
      // through the holders between them, so its finish is part of the wait
      // on resources rather than a bound on it.
      double latestOther = t0;
      for (unsigned read : kernel->inputs) {
        if (!isKernel(events.events[read]) &&
            llvm::is_contained(walkedHeads, chainHead(events, read)))
          continue;
        latestOther = std::max(latestOther, times.finish[read]);
      }
      double afterOthers = times.finish[input] - latestOther;
      stall.waitOnResources = afterOthers - std::min(ownTime, afterOthers);
    }
    stalls.push_back(std::move(stall));
  }
  return stalls;
}

std::string
describeWaitOnResources(const Stall &stall,
                        function_ref<std::string(unsigned)> eventName) {
  assert(stall.holder && "a stall with a holder");
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "resources " << llvm::format("%g", stall.waitOnResources) << " behind "
     << eventName(stall.holder->event) << " ("
     << describeHolderKind(stall.holder->kind) << ")";
  if (stall.holder->holdEdges > 1)
    os << " hold edges " << stall.holder->holdEdges;
  if (stall.holder->walkCapped)
    os << " capped";
  return text;
}

StringRef describeHolderKind(HolderKind kind) {
  switch (kind) {
  case HolderKind::ReadJoins:
    return "read, joins";
  case HolderKind::ReadApart:
    return "read, apart";
  case HolderKind::Unread:
    return "unread";
  case HolderKind::AtTimeZero:
    return "at time zero";
  case HolderKind::HeldBySchedule:
    return "held by schedule";
  case HolderKind::LeftToSchedule:
    return "left to schedule";
  }
  llvm_unreachable("unknown holder kind");
}

double heldStallSeconds(const EventList &events, const FrozenTimes &times,
                        const Machine &machine) {
  double seconds = 0;
  for (const Stall &stall :
       findStalls(events, times, machine, /*carriedOnly=*/false))
    if (isHeldChain(events, stall.input))
      seconds += stall.seconds;
  return seconds;
}

ScreenedStalls screenStalls(ArrayRef<Stall> stalls, double plainTime,
                            std::optional<double> coverage,
                            function_ref<double(const Stall &)> leastCost) {
  using Outcome = ScreenedStalls::Outcome;
  ScreenedStalls screened;
  screened.outcomes.assign(stalls.size(), Outcome::OffCritical);
  SmallVector<unsigned> taken;
  double left = 0;
  for (auto [index, stall] : llvm::enumerate(stalls))
    if (!coverage || stall.critical) {
      taken.push_back(index);
      left += stall.recoverable;
    }
  llvm::stable_sort(taken, [&](unsigned one, unsigned other) {
    return stalls[one].recoverable > stalls[other].recoverable;
  });
  double share = coverage ? *coverage * plainTime : 0;
  for (unsigned index : taken) {
    const Stall &stall = stalls[index];
    if (coverage && left < share) {
      screened.outcomes[index] = Outcome::BelowCoverage;
      continue;
    }
    left -= stall.recoverable;
    if (stall.recoverable <= leastCost(stall)) {
      screened.outcomes[index] = Outcome::Insignificant;
      continue;
    }
    screened.outcomes[index] = Outcome::Served;
    screened.served.push_back(stall);
  }
  return screened;
}

unsigned ScreenedStalls::count(Outcome outcome) const {
  return llvm::count(outcomes, outcome);
}

StringRef describeOutcome(ScreenedStalls::Outcome outcome) {
  switch (outcome) {
  case ScreenedStalls::Outcome::Served:
    return "served";
  case ScreenedStalls::Outcome::Insignificant:
    return "insignificant";
  case ScreenedStalls::Outcome::OffCritical:
    return "off critical";
  case ScreenedStalls::Outcome::BelowCoverage:
    return "below coverage";
  }
  llvm_unreachable("unknown screen outcome");
}

std::optional<SplitJoinCharge> parseSplitJoinCharge(StringRef text) {
  if (text == "free")
    return SplitJoinCharge::Free;
  if (text == "pass")
    return SplitJoinCharge::Pass;
  return std::nullopt;
}

std::string
describeCandidate(const RunCandidate &candidate,
                  function_ref<std::string(unsigned)> eventName,
                  function_ref<std::string(const CarriedDigit &)> digitName) {
  std::string text;
  llvm::raw_string_ostream os(text);
  switch (candidate.shape) {
  case RunShape::Producer:
    os << "producer";
    break;
  case RunShape::TwoSided:
    os << "two-sided";
    break;
  case RunShape::Consumer:
    os << "consumer";
    break;
  }
  if (candidate.fanIn)
    os << " fan-in";
  os << " " << digitName(candidate.digit) << " k " << candidate.k << " budget "
     << llvm::format("%g", candidate.budget) << " items [";
  SmallVector<unsigned> items(candidate.producer);
  items.append(candidate.consumer);
  items.append(candidate.collectives);
  items.append(candidate.readersJoined);
  llvm::sort(items);
  llvm::interleave(
      items, os, [&](unsigned item) { os << eventName(item); }, " ");
  os << "]";
  if (candidate.g)
    os << " g " << llvm::format("%g", *candidate.g);
  if (candidate.unpriced)
    os << " unpriced";
  if (candidate.refusedByMemory)
    os << " refused by memory";
  if (candidate.reachStopped)
    os << " reach";
  if (candidate.windowCapped)
    os << " window capped";
  return text;
}

double chainLatency(const EventList &events, unsigned last) {
  double latency = 0;
  for (unsigned step : chainEndingAt(events, last))
    latency += std::get<CommEvent>(events.events[step].body).latency;
  return latency;
}

double leastRunCost(const EventList &events, const Stall &stall,
                    ChunkPrices &prices, const Machine &machine,
                    const ChunkRunOptions &options,
                    ArrayRef<unsigned> sections) {
  auto sectionOf = [&](unsigned event) {
    return sections.empty() ? 0u : sections[event];
  };
  double memoryBandwidth = machine.channels[machine.memory].capacity;
  SmallVector<unsigned> chain = chainEndingAt(events, stall.input);
  std::optional<unsigned> supplier = chainSupplier(events, chain.front());
  bool supplierIsKernel = supplier && isKernel(events.events[*supplier]);
  // The device time the kernel `event` adds along `digit` at the digit's
  // smallest count; none when it can't start a run.
  auto itemOverhead =
      [&](unsigned event,
          std::optional<CarriedDigit> digit) -> std::optional<double> {
    if (!digit || sectionOf(event) != sectionOf(stall.op) ||
        prices.whole(event) <= 0)
      return std::nullopt;
    SmallVector<unsigned> counts =
        allowedChunkCounts(*digit, options.maxChunks);
    if (counts.empty() || !prices.carriesAt(event, *digit, counts.back()))
      return std::nullopt;
    std::optional<double> largest =
        prices.largestChunk(event, *digit, counts.back());
    if (!largest)
      return std::nullopt;
    double whole = prices.whole(event);
    unsigned smallest = counts.front();
    return smallest * chordPrice(whole, *largest, counts.back(), smallest) -
           whole;
  };
  auto copy = [&](unsigned event) {
    if (!chargesSplitOrJoin(options.splitJoin))
      return 0.0;
    return 2 * prices.outputBytes(event) / memoryBandwidth;
  };

  std::optional<double> least;
  auto consider = [&](double overhead) {
    least = least ? std::min(*least, overhead) : overhead;
  };
  for (const CarriedDigit &digit : commonDigits(events, chain)) {
    std::optional<double> producer =
        supplierIsKernel
            ? itemOverhead(*supplier,
                           digitBefore(events.events[*supplier], digit))
            : std::nullopt;
    std::optional<double> consumer =
        itemOverhead(stall.op, digitAfter(events.events[stall.op], digit));
    if (producer)
      consider(*producer + copy(stall.input));
    if (consumer)
      consider(*consumer + (supplier ? copy(*supplier) : 0.0));
    if (producer && consumer)
      consider(*producer + *consumer);
  }
  return std::max(0.0, least.value_or(0));
}

namespace {

// One side of a credited chain: its items in walk order, their summed whole
// price, and the unlinked kernel its walk stopped at.
struct CreditSide {
  SmallVector<unsigned> items;
  double work = 0;
  std::optional<unsigned> unlinked;
};

// Walks both sides of the chain `chain` (rising), read by `op`, on its digit
// `digit`, prefix then suffix: as a two-sided candidate grows, the next item
// goes to the open side with less work, and the sides share their items, so
// a kernel linked to either side's items must continue them. A side closes
// when its walk stops or its work reaches `cap`.
//
// Planning's claims and refusals at the largest count are not checked: a
// refusal is read by a chunk price query, which a credit avoids, so the
// credit is optimistic past a refused kernel.
std::pair<CreditSide, CreditSide>
walkCreditSides(const WalkContext &walks, unsigned op, ArrayRef<unsigned> chain,
                const CarriedDigit &digit, double cap) {
  std::map<unsigned, CarriedDigit> itemDigits;
  for (unsigned step : chain)
    itemDigits[step] = digit;
  auto walkOf = [&](Side side) {
    return SideWalk(
        walks, side,
        walks.start(op, chain.back(), side, digit, /*admits=*/nullptr),
        itemDigits, /*admits=*/nullptr);
  };
  SideWalk prefixWalk = walkOf(Side::Producer);
  SideWalk suffixWalk = walkOf(Side::Consumer);
  CreditSide prefix, suffix;
  bool prefixOpen = cap > 0, suffixOpen = cap > 0;
  while (prefixOpen || suffixOpen) {
    bool onPrefix = prefixOpen && (!suffixOpen || prefix.work <= suffix.work);
    SideWalk &walk = onPrefix ? prefixWalk : suffixWalk;
    CreditSide &side = onPrefix ? prefix : suffix;
    bool &open = onPrefix ? prefixOpen : suffixOpen;
    std::optional<SideItem> item = walk.next();
    if (!item) {
      side.unlinked = walk.unlinkedNeighbour();
      open = false;
      continue;
    }
    side.items.push_back(item->event);
    side.work += walks.prices.whole(item->event);
    open = side.work < cap;
  }
  return {std::move(prefix), std::move(suffix)};
}

// The best credit of the chain ending at `chainEnd`, read by the stalled
// `stall.op` and exposed for `exposure`, over the chain's digits and the
// counts credited: the most credit, then the most work walked. Adds the chosen
// digit's unlinked stops to `counters`. None when no digit allows a count or
// the chain leaves the operator's section.
std::optional<StallCredit> creditChain(const WalkContext &walks,
                                       const Machine &machine,
                                       const Stall &stall, unsigned chainEnd,
                                       double exposure,
                                       CreditCounters &counters) {
  const EventList &events = walks.events;
  SmallVector<unsigned> chain = chainEndingAt(events, chainEnd);
  unsigned section = walks.sectionOf(stall.op);
  if (llvm::any_of(chain, [&](unsigned step) {
        return walks.sectionOf(step) != section;
      }))
    return std::nullopt;
  double latency = lns::chainLatency(events, chainEnd);
  std::optional<StallCredit> best;
  std::optional<unsigned> bestUnlinked[2];
  for (const CarriedDigit &digit : commonDigits(events, chain)) {
    SmallVector<unsigned> counts =
        allowedChunkCounts(digit, walks.options.maxChunks);
    if (counts.empty())
      continue;
    // Chunks that are collectives of their own add a latency per chunk, so a
    // smaller count may credit more; otherwise the largest count does.
    if (!chunksAreCollectives(machine))
      counts.erase(counts.begin(), counts.end() - 1);
    for (unsigned count : counts) {
      double k = count;
      // A side hides at most (1 - 1/k) of its work, and must first hide the
      // latencies the chunks add, so work past (exposure + added) k/(k-1)
      // hides nothing more.
      double added = addedLatency(machine, latency, count);
      double cap = (exposure + added) * k / (k - 1);
      auto [prefix, suffix] =
          walkCreditSides(walks, stall.op, chain, digit, cap);
      double hidden = (1 - 1 / k) * (prefix.work + suffix.work) - added;
      double credit = std::max(0.0, std::min(exposure, hidden) - latency);
      if (best &&
          std::make_pair(credit, prefix.work + suffix.work) <=
              std::make_pair(best->credit, best->prefixWork + best->suffixWork))
        continue;
      std::reverse(prefix.items.begin(), prefix.items.end());
      best = StallCredit{stall,        chainEnd,    digit,        count,
                         prefix.items, prefix.work, suffix.items, suffix.work,
                         exposure,     latency,     credit};
      bestUnlinked[0] = prefix.unlinked;
      bestUnlinked[1] = suffix.unlinked;
    }
  }
  for (std::optional<unsigned> unlinked : bestUnlinked)
    if (unlinked) {
      ++counters.unlinkedStops;
      counters.unlinkedWork += walks.prices.whole(*unlinked);
    }
  return best;
}

} // namespace

StallCredits stallCredits(const EventList &events, const FrozenTimes &times,
                          ArrayRef<Stall> stalls, ChunkPrices &prices,
                          const Machine &machine,
                          const ChunkRunOptions &options,
                          ArrayRef<unsigned> sections) {
  SmallVector<SmallVector<unsigned>> readers = readersOf(events);
  WalkContext walks{events, readers, sections, prices, options};
  StallCredits result;
  auto add = [&](const Stall &stall, unsigned chainEnd, double exposure) {
    std::optional<StallCredit> credit =
        creditChain(walks, machine, stall, chainEnd, exposure, result.counters);
    if (credit && credit->credit > 0)
      result.credits.push_back(std::move(*credit));
  };
  for (const Stall &stall : stalls) {
    assert(!isHeldChain(events, stall.input) &&
           "a held input has no stall (findStalls with carriedOnly)");
    // The last input is exposed after the co-stall finishes, as findStalls
    // caps it (E_e); a co-stall that can join a run is exposed from t0.
    add(stall, stall.input, stall.waitOnDependencies);
    if (stall.coStall &&
        coStallCanJoin(events, stall.op, stall.input, *stall.coStall)) {
      double t0 = times.start[stall.op] - stall.seconds;
      add(stall, *stall.coStall,
          std::min(chainSeconds(events, machine, *stall.coStall),
                   times.finish[*stall.coStall] - t0));
    }
  }

  // Chains crediting a shared kernel count its hiding more than once.
  for (auto [index, one] : llvm::enumerate(result.credits))
    for (const StallCredit &other :
         ArrayRef<StallCredit>(result.credits).drop_front(index + 1)) {
      auto shares = [&](ArrayRef<unsigned> items) {
        return llvm::any_of(items, [&](unsigned item) {
          return llvm::is_contained(other.prefix, item) ||
                 llvm::is_contained(other.suffix, item);
        });
      };
      if (shares(one.prefix) || shares(one.suffix)) {
        ++result.counters.sharedPairs;
        result.counters.sharedCredit += std::min(one.credit, other.credit);
      }
    }
  return result;
}

SmallVector<unsigned> allowedChunkCounts(const CarriedDigit &digit,
                                         unsigned maxChunks) {
  return chunkCounts(digit.extent, maxChunks);
}

SmallVector<unsigned> allowedChunkDigits(const CarriedDigit &digit,
                                         unsigned maxChunks) {
  return chunkDigits(digit.extent, maxChunks);
}

double chordPrice(double whole, double largestChunk, unsigned largest,
                  unsigned k) {
  if (k == largest)
    return largestChunk;
  return whole +
         (largestChunk - whole) * (1.0 - 1.0 / k) / (1.0 - 1.0 / largest);
}

double chordWidth(double whole, double largestChunk, unsigned largest) {
  return largest * largestChunk / whole - 1.0;
}

FixedChunkPrices::FixedChunkPrices(const EventList &events)
    : events(events), largest(events.events.size()),
      output(events.events.size(), 0) {}

void FixedChunkPrices::setLargestChunk(unsigned event, double seconds) {
  largest[event] = seconds;
}

void FixedChunkPrices::setOutputBytes(unsigned event, double bytes) {
  output[event] = bytes;
}

double FixedChunkPrices::whole(unsigned event) {
  return std::get<KernelEvent>(events.events[event].body).seconds;
}

void FixedChunkPrices::setRefusedAtCount(unsigned event,
                                         const CarriedDigit &digit) {
  refused.insert({event, digit.key()});
}

std::optional<double> FixedChunkPrices::largestChunk(unsigned event,
                                                     const CarriedDigit &digit,
                                                     unsigned count) {
  asked.insert({event, digit.key()});
  if (refused.count({event, digit.key()}))
    return std::nullopt;
  return largest[event] ? *largest[event] : whole(event) / count;
}

bool FixedChunkPrices::carriesAt(unsigned event, const CarriedDigit &digit,
                                 unsigned) {
  return !refused.count({event, digit.key()});
}

double FixedChunkPrices::memoryBytes(unsigned event) {
  return std::get<KernelEvent>(events.events[event].body).touchedBytes;
}

double FixedChunkPrices::outputBytes(unsigned event) { return output[event]; }

unsigned RunCandidate::itemCount() const {
  return producer.size() + consumer.size() + collectives.size() +
         readersJoined.size();
}

const ChunkRun::Item *ChunkRun::find(unsigned event) const {
  for (const Item &item : items)
    if (item.event == event)
      return &item;
  return nullptr;
}

unsigned ChunkRun::count(const Item &item) const {
  assert(item.held <= extents.size() && "an item holds a prefix of extents");
  unsigned count = 1;
  for (unsigned extent : ArrayRef<unsigned>(extents).take_front(item.held))
    count *= extent;
  return count;
}

bool ChunkRun::sameItems(const ChunkRun &other) const {
  return llvm::equal(
      items, other.items, [](const Item &one, const Item &another) {
        return one.event == another.event && one.digit == another.digit &&
               one.held == another.held;
      });
}

RunPlan planRuns(const EventList &events, const FrozenTimes &times,
                 ArrayRef<Stall> stalls, ChunkPrices &prices,
                 const Machine &machine, const ChunkRunOptions &options,
                 ArrayRef<unsigned> sections, HeldMemory memory,
                 ArrayRef<ChunkRun> seed) {
  assert(!events.infeasible && "runs are planned on a feasible list");
  return Planner(events, times, prices, machine, options, sections, memory,
                 seed)
      .plan(stalls);
}

ExpandedList expand(const EventList &events, ArrayRef<ChunkRun> runs,
                    ChunkPrices &prices, const Machine &machine) {
  assert(!events.infeasible && "runs are expanded on a feasible list");
  SmallVector<SmallVector<unsigned>> readers = readersOf(events);
  RunLayout layout(events, runs, readers);
  layout.build(0, events.events.size());
  assert(layout.unplacedJoins.empty() && "every join has a reader");

  double memoryBandwidth = machine.channels[machine.memory].capacity;
  auto index = [](Ref ref) {
    assert(ref.placed && "the whole list is laid out");
    return ref.index;
  };
  ExpandedList expanded;
  for (const Placed &entry : layout.placed) {
    expanded.origins.push_back(
        {entry.kind, entry.event, entry.chunk, entry.count});
    const Event &parent = events.events[entry.event];
    Event event{parent.step, parent.term, parent.body, parent.piece};
    if (entry.kind == Placed::Kind::Original)
      event.carries = parent.carries;
    if (entry.communication) {
      auto comm = std::get<CommEvent>(parent.body);
      if (entry.kind == Placed::Kind::Chunk)
        comm = chunkOf(comm, entry.count);
      comm.supplier.reset();
      if (entry.supplier)
        comm.supplier = index(*entry.supplier);
      comm.issueAfter.reset();
      if (entry.issueAfter)
        comm.issueAfter = index(*entry.issueAfter);
      comm.previousChunks.clear();
      if (chunksAreCollectives(machine))
        for (Ref earlier : entry.previousChunks)
          comm.previousChunks.push_back(index(earlier));
      event.body = comm;
    } else {
      KernelEvent kernel;
      switch (entry.kind) {
      case Placed::Kind::Original:
        kernel = std::get<KernelEvent>(parent.body);
        break;
      case Placed::Kind::Chunk: {
        const ChunkRun &run = runs[*layout.runOf[entry.event]];
        std::optional<double> largest = prices.largestChunk(
            entry.event, run.find(entry.event)->digit, run.largest);
        assert(largest && "a planned item has a chunk price");
        kernel.seconds = chordPrice(prices.whole(entry.event), *largest,
                                    run.largest, entry.count);
        kernel.touchedBytes =
            std::get<KernelEvent>(parent.body).touchedBytes / entry.count;
        break;
      }
      case Placed::Kind::Split:
      case Placed::Kind::Join: {
        double share = entry.kind == Placed::Kind::Split ? entry.count : 1;
        kernel.seconds = 2 * entry.bytes / share / memoryBandwidth;
        kernel.touchedBytes = 2 * entry.bytes / share;
        break;
      }
      }
      kernel.inputs.clear();
      for (Ref input : entry.inputs)
        kernel.inputs.push_back(index(input));
      event.body = kernel;
    }
    expanded.events.events.push_back(std::move(event));
  }
  return expanded;
}

} // namespace mlir::enzyme::distributed::lns
