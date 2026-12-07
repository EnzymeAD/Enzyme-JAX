#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"

#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>
#include <tuple>
#include <variant>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// A bite's trace follows at most this many collectives back from the kernel
// that waited; a longer one is dropped.
constexpr unsigned kTraceSteps = 12;

// R3's forecast of the next need of a link looks this many windows past the
// first kernel not yet run, once it has found one.
constexpr unsigned kNeedReach = 4;

bool isKernel(const Event &event) {
  return std::holds_alternative<KernelEvent>(event.body);
}

const CommEvent &commOf(const Event &event) {
  return std::get<CommEvent>(event.body);
}

// The bytes one device holds as kernel events run in some order, under
// heldPeak's model: a kernel event's tile from its run through its last kernel
// reader's, direct or through a chain; a communication event's tile, if a
// kernel reads it, from the first kernel event run after it is released
// through its last reader's.
class HeldBytes {
public:
  HeldBytes(const EventList &events, llvm::ArrayRef<double> tiles)
      : tiles(tiles) {
    unsigned count = events.events.size();
    readersLeft.assign(count, 0);
    readByKernel.assign(count, false);
    reads.resize(count);
    for (auto [reader, event] : llvm::enumerate(events.events)) {
      if (!isKernel(event))
        continue;
      llvm::SmallVector<unsigned> &held = reads[reader];
      for (unsigned input : std::get<KernelEvent>(event.body).inputs) {
        unsigned root = input;
        if (!isKernel(events.events[input])) {
          held.push_back(input);
          readByKernel[input] = true;
          for (std::optional<unsigned> up = input; up;
               up = commOf(events.events[*up]).supplier) {
            root = *up;
            if (isKernel(events.events[*up]))
              break;
          }
        }
        if (isKernel(events.events[root]))
          held.push_back(root);
      }
      llvm::sort(held);
      held.erase(llvm::unique(held), held.end());
      for (unsigned buffer : held)
        ++readersLeft[buffer];
    }
  }

  // Communication event `event` is released: its tile is held from the next
  // kernel event run.
  void release(unsigned event) {
    if (readByKernel[event])
      pending += tiles[event];
  }

  // The bytes held while `kernel` runs, if it runs next.
  double heldDuring(unsigned kernel) const {
    return live + pending + tiles[kernel];
  }

  // The bytes `kernel` frees, if it runs next, less those it defines.
  double netFreed(unsigned kernel) const {
    double freed = readersLeft[kernel] == 0 ? tiles[kernel] : 0;
    for (unsigned buffer : reads[kernel])
      if (readersLeft[buffer] == 1)
        freed += tiles[buffer];
    return freed - tiles[kernel];
  }

  // The bytes held between kernel events.
  double held() const { return live + pending; }

  void run(unsigned kernel) {
    live = heldDuring(kernel);
    pending = 0;
    peak = std::max(peak, live);
    for (unsigned buffer : reads[kernel])
      if (--readersLeft[buffer] == 0)
        live -= tiles[buffer];
    if (readersLeft[kernel] == 0)
      live -= tiles[kernel];
  }

  double peak = 0;

private:
  llvm::ArrayRef<double> tiles;
  // Per event, its kernel readers not yet run; per communication event,
  // whether a kernel event reads it; per kernel event, the tiles it reads.
  llvm::SmallVector<unsigned> readersLeft;
  llvm::SmallVector<bool> readByKernel;
  llvm::SmallVector<llvm::SmallVector<unsigned>> reads;
  double live = 0, pending = 0;
};

// What the rules read that no decision changes, computed once per schedule.
class ScheduleFacts {
public:
  ScheduleFacts(const EventList &events, const Machine &machine,
                const ScheduleOptions &options)
      : events(events), machine(machine), options(options) {
    unsigned count = events.events.size();
    position.assign(count, 0);
    head.assign(count, 0);
    prefix.push_back(0);
    for (auto [index, event] : llvm::enumerate(events.events)) {
      if (isKernel(event)) {
        position[index] = kernels.size();
        kernels.push_back(index);
        prefix.push_back(prefix.back() + secondsOf(index));
        continue;
      }
      std::optional<unsigned> supplier = commOf(event).supplier;
      head[index] = supplier && !isKernel(events.events[*supplier])
                        ? head[*supplier]
                        : index;
    }
    chains.resize(count);
    for (auto [index, event] : llvm::enumerate(events.events))
      if (!isKernel(event))
        addToChain(index, chains[head[index]]);
    for (auto [index, event] : llvm::enumerate(events.events))
      if (isKernel(event))
        for (unsigned input : std::get<KernelEvent>(event.body).inputs)
          if (!isKernel(events.events[input]))
            noteReader(chains[head[input]], index);
    // What each step's kernel events read from outside the step. A step's
    // own communication (a unit's relayouts, a term kernel's pieces) counts
    // through the event that supplies its chain, when that lies outside.
    for (auto [at, kernel] : llvm::enumerate(kernels))
      stepKernels[stepOf(kernel)].push_back(at);
    for (unsigned kernel : kernels) {
      unsigned step = stepOf(kernel);
      for (unsigned input :
           std::get<KernelEvent>(events.events[kernel].body).inputs) {
        std::optional<unsigned> source = input;
        while (source && !isKernel(events.events[*source]) &&
               stepOf(*source) == step) {
          // An issue point outside the step must run before it, too.
          std::optional<unsigned> issueAfter =
              commOf(events.events[*source]).issueAfter;
          if (issueAfter && stepOf(*issueAfter) != step)
            stepInputs[step].push_back(*issueAfter);
          source = commOf(events.events[*source]).supplier;
        }
        if (source && stepOf(*source) != step)
          stepInputs[step].push_back(*source);
      }
    }
    for (auto [index, event] : llvm::enumerate(events.events)) {
      if (isKernel(event) || head[index] != index)
        continue;
      Chain &chain = chains[index];
      // A chain is released once its supplier and any issue point it already
      // has have run, so its forecasts count from the later of the two.
      for (std::optional<unsigned> releaser :
           {commOf(event).supplier, commOf(event).issueAfter})
        if (releaser && (!chain.supplierPosition ||
                         position[*releaser] > *chain.supplierPosition))
          chain.supplierPosition = position[*releaser];
      if (chain.firstReader) {
        double released =
            chain.supplierPosition ? prefix[*chain.supplierPosition + 1] : 0;
        chain.slack = prefix[*chain.firstReader] - released - chain.time;
      }
      chain.holdable = isHoldable(index, chain);
      if (!chain.links.empty() && chain.supplierPosition)
        bySupplier.push_back(index);
    }
    llvm::stable_sort(bySupplier, [&](unsigned lhs, unsigned rhs) {
      return *chains[lhs].supplierPosition < *chains[rhs].supplierPosition;
    });
    assert((options.tileBytes.empty() ||
            options.tileBytes.size() == events.events.size()) &&
           "one tile per event");
    if (!options.tileBytes.empty())
      budget = std::max(options.capacity.value_or(0),
                        heldPeak(events, options.tileBytes));
  }

  // A chain of communication events, by its head.
  struct Chain {
    // Its time alone, and the links it uses, rising.
    double time = 0;
    llvm::SmallVector<unsigned, 2> links;
    // The list position of the kernel event it is released after: its
    // supplier, or its issue point if that comes later (none for a program
    // input with neither); and of its first kernel reader, if any.
    std::optional<unsigned> supplierPosition, firstReader;
    // Kernel work in list order between its release and its first reader,
    // less its time alone; infinite without a reader.
    double slack = kInfinity;
    // Whether R3 may hold it at all.
    bool holdable = false;
    // The segment of its first event, and whether its kernel readers are all
    // in it.
    unsigned segment = 0;
    bool readersInSegment = true;
    // The steps of its kernel readers.
    llvm::SmallDenseSet<unsigned, 4> readerSteps;
    // Its events, rising.
    llvm::SmallVector<unsigned, 2> events;
  };

  double secondsOf(unsigned kernel) const {
    return std::get<KernelEvent>(events.events[kernel].body).seconds;
  }
  unsigned segmentOf(unsigned event) const {
    return options.segments.empty() ? 0 : options.segments[event];
  }
  unsigned stepOf(unsigned event) const {
    return options.steps.empty() ? event : options.steps[event];
  }
  bool sharesLink(const Chain &lhs, const Chain &rhs) const {
    return llvm::any_of(lhs.links, [&](unsigned link) {
      return llvm::is_contained(rhs.links, link);
    });
  }

  const EventList &events;
  const Machine &machine;
  const ScheduleOptions &options;
  // The kernel events in list order, each kernel event's position there, and
  // prefix[k], the kernel time before position k.
  llvm::SmallVector<unsigned> kernels;
  llvm::SmallVector<unsigned> position;
  llvm::SmallVector<double> prefix;
  // Per communication event, its chain's head; per head, its chain.
  llvm::SmallVector<unsigned> head;
  std::vector<Chain> chains;
  // The heads of the chains on some link with a kernel supplier, by their
  // supplier's position.
  llvm::SmallVector<unsigned> bySupplier;
  // Per step, the list positions of its kernel events, rising.
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 2>> stepKernels;
  // Per step, the inputs its kernel events read from outside it.
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned>> stepInputs;
  // R2's budget, with tiles: the larger of the capacity and list order's
  // peak, so that in the common case a schedule overflows no more than list
  // order does.
  std::optional<double> budget;

private:
  void addToChain(unsigned index, Chain &chain) {
    const CommEvent &comm = commOf(events.events[index]);
    chain.events.push_back(index);
    if (head[index] == index)
      chain.segment = segmentOf(index);
    chain.time += aloneSeconds(machine, events.events[index]);
    for (auto [axis, volume] : llvm::enumerate(comm.volume)) {
      unsigned link = machine.axisLink[axis];
      if (volume != 0 && !llvm::is_contained(chain.links, link))
        chain.links.insert(llvm::upper_bound(chain.links, link), link);
    }
  }

  void noteReader(Chain &chain, unsigned reader) {
    chain.readerSteps.insert(stepOf(reader));
    unsigned at = position[reader];
    if (!chain.firstReader || at < *chain.firstReader)
      chain.firstReader = at;
    chain.readersInSegment &= segmentOf(reader) == chain.segment;
  }

  // Only an edge's chain is held (a unit's relayout and a term kernel's
  // pieces stay with their term), and only one with slack to spare: at least
  // `holdMargin` of its time, the margin at which `due` ends a hold.
  bool isHoldable(unsigned index, const Chain &chain) const {
    const Event &event = events.events[index];
    return !event.term && !event.piece && !chain.links.empty() &&
           chain.time > 0 && chain.firstReader && chain.readersInSegment &&
           chain.slack >= options.holdMargin * chain.time;
  }
};

// One pass of the schedule: R1 and R3's decisions as the model runs, and R4's
// bites traced from its idle time.
class SchedulePassDispatch : public ModelDispatch {
public:
  SchedulePassDispatch(const ScheduleFacts &facts,
                       llvm::ArrayRef<double> allowance)
      : facts(facts), allowance(allowance) {
    if (facts.budget)
      memory.emplace(facts.events, facts.options.tileBytes);
    unsigned count = facts.events.events.size();
    started.assign(facts.kernels.size(), false);
    released.assign(count, false);
    holdStart.assign(count, 0);
    held.assign(count, kInfinity);
    issueAfter.assign(count, std::nullopt);
    blockedBy.assign(count, std::nullopt);
  }

  std::optional<unsigned> nextKernel(const ModelState &state) override {
    if (front == facts.kernels.size())
      return std::nullopt;
    std::optional<unsigned> pick;
    if (isReady(front, state) && !readsHeld(facts.kernels[front])) {
      pick = front;
    } else if (openStep) {
      // A step started out of order fills with its own events until it ends,
      // as its kernel op runs them together in the IR.
      for (unsigned at : facts.stepKernels.lookup(*openStep))
        if (!started[at] && isReady(at, state)) {
          pick = at;
          break;
        }
    } else {
      pick = filler(state);
    }
    if (!pick)
      return std::nullopt;
    start(*pick);
    return facts.kernels[*pick];
  }

  void startAfterIdle(unsigned kernel, double idleSince,
                      const ModelState &state) override {
    double idle = state.now - idleSince;
    if (idle <= 0)
      return;
    // The collective the kernel waited on last: the latest input finishing as
    // it starts.
    std::optional<unsigned> late;
    double tolerance = 1e-9 * state.now;
    for (unsigned input :
         std::get<KernelEvent>(facts.events.events[kernel].body).inputs)
      if (!isKernel(facts.events.events[input]) &&
          state.finish[input] >= state.now - tolerance &&
          (!late || input > *late))
        late = input;
    if (late)
      traceBite(*late, idle, state);
  }

  bool hold(unsigned event, const ModelState &state) override {
    unsigned chainHead = facts.head[event];
    if (chainHead != event)
      return false;
    const ScheduleFacts::Chain &chain = facts.chains[event];
    // A chain read by a step already started can't go after a later kernel.
    if (!chain.holdable || allowance[event] <= 0 ||
        llvm::any_of(
            chain.readerSteps,
            [&](unsigned step) { return startedSteps.contains(step); }) ||
        nextNeed(event) >= chain.time) {
      releaseChain(event);
      return false;
    }
    holding.push_back(event);
    holdStart[event] = state.now;
    return true;
  }

  void issue(std::optional<unsigned> finished, bool stuck,
             const ModelState &state,
             SmallVectorImpl<unsigned> &issued) override {
    llvm::erase_if(holding, [&](unsigned chainHead) {
      // A chain goes only after a kernel of its own segment, so its issue
      // point never crosses a call's border, and never after an event of a
      // step reading it, as the step's kernel op would then come before the
      // chain it reads.
      if (!stuck && (!due(chainHead, state) ||
                     (finished && !mayIssueAfter(chainHead, *finished))))
        return false;
      held[chainHead] = state.now - holdStart[chainHead];
      issueAfter[chainHead] = stuck ? stuckIssuePoint(chainHead) : finished;
      releaseChain(chainHead);
      issued.push_back(chainHead);
      return true;
    });
  }

  void firstWait(unsigned event, unsigned holder,
                 llvm::ArrayRef<unsigned> inFlight,
                 const ModelState &state) override {
    // Blame prefers a held chain among those in flight on its links: what
    // went ahead of a held chain would have gone anyway.
    const unsigned *heldAhead = llvm::find_if(
        inFlight, [&](unsigned other) { return wasHeld(facts.head[other]); });
    blockedBy[event] = heldAhead != inFlight.end() ? *heldAhead : holder;
  }

  // The kernel events in the order run.
  llvm::SmallVector<unsigned> order;
  // Per head of a chain held and issued: how long it was held, else
  // infinity, and the kernel event it was issued after.
  llvm::SmallVector<double> held;
  llvm::SmallVector<std::optional<unsigned>> issueAfter;
  // The bites, by head.
  llvm::DenseMap<unsigned, double> bites;

private:
  bool wasHeld(unsigned chainHead) const {
    return held[chainHead] != kInfinity && held[chainHead] > 0;
  }

  bool mayIssueAfter(unsigned chainHead, unsigned kernel) const {
    const ScheduleFacts::Chain &chain = facts.chains[chainHead];
    return facts.segmentOf(kernel) == chain.segment &&
           !chain.readerSteps.contains(facts.stepOf(kernel));
  }

  // Where a chain issued with nothing else left to happen goes: after the
  // last kernel run in its segment, if that ran after its supplier and may
  // take it; else after its supplier, as list order has it. The rebuilt list
  // then releases it no later than the model did.
  std::optional<unsigned> stuckIssuePoint(unsigned chainHead) const {
    std::optional<unsigned> last =
        lastRunInSegment.lookup(facts.chains[chainHead].segment);
    std::optional<unsigned> supplier =
        commOf(facts.events.events[chainHead]).supplier;
    if (!last || !mayIssueAfter(chainHead, *last) ||
        (supplier && isKernel(facts.events.events[*supplier]) &&
         runAt.lookup(*last) < runAt.lookup(*supplier)))
      return supplier;
    return last;
  }

  void releaseChain(unsigned chainHead) {
    released[chainHead] = true;
    if (memory)
      for (unsigned event : facts.chains[chainHead].events)
        memory->release(event);
  }

  // Whether every input `kernel`'s step reads from outside has finished, so
  // its kernel op, placed at the first of its events to run, follows all it
  // reads.
  bool stepReady(unsigned kernel, const ModelState &state) const {
    if (startedSteps.contains(facts.stepOf(kernel)))
      return true;
    auto found = facts.stepInputs.find(facts.stepOf(kernel));
    return found == facts.stepInputs.end() ||
           llvm::all_of(found->second,
                        [&](unsigned input) { return state.done[input]; });
  }

  // Whether `kernel`'s step reads a chain still held: the step's kernel op
  // goes where its first event runs, so it must wait for the chain's issue.
  bool readsHeld(unsigned kernel) const {
    return llvm::any_of(holding, [&](unsigned chainHead) {
      return facts.chains[chainHead].readerSteps.contains(facts.stepOf(kernel));
    });
  }

  bool isReady(unsigned at, const ModelState &state) const {
    return llvm::all_of(
        std::get<KernelEvent>(facts.events.events[facts.kernels[at]].body)
            .inputs,
        [&](unsigned input) { return state.done[input]; });
  }

  // R1: the first ready kernel among the next `window` positions past the
  // waiting one, a direct consumer of the kernel just run first. Under R2 a
  // kernel that would hold more than the budget is passed over, and once more
  // than half the budget is held, the kernel freeing the most bytes less
  // those it defines goes first.
  std::optional<unsigned> filler(const ModelState &state) const {
    const ScheduleOptions &options = facts.options;
    unsigned waiting = facts.kernels[front];
    double wait = options.fillThreshold > 0 ? waitOf(waiting, state) : 0;
    bool pressed = memory && memory->held() > *facts.budget / 2;
    unsigned end = std::min<size_t>(facts.kernels.size(),
                                    size_t(front) + 1 + options.window);
    std::optional<unsigned> pick;
    std::tuple<double, bool, unsigned> best;
    for (unsigned at = front + 1; at < end; ++at) {
      unsigned kernel = facts.kernels[at];
      // A kernel past a call's border stays on its side of it.
      if (facts.segmentOf(kernel) != facts.segmentOf(waiting))
        break;
      if (started[at] || !isReady(at, state) || !stepReady(kernel, state) ||
          readsHeld(kernel) ||
          wait < options.fillThreshold * facts.secondsOf(kernel) ||
          (memory && memory->heldDuring(kernel) > *facts.budget * (1 + 1e-12)))
        continue;
      bool consumes =
          lastRun &&
          llvm::is_contained(
              std::get<KernelEvent>(facts.events.events[kernel].body).inputs,
              *lastRun);
      std::tuple<double, bool, unsigned> key = {
          pressed ? -memory->netFreed(kernel) : 0.0, !consumes, at};
      if (!pick || key < best) {
        pick = at;
        best = key;
      }
    }
    return pick;
  }

  // A lower bound on how long `kernel` still waits on its inputs: each
  // collective's latency and transfer left, from its admission or from now.
  double waitOf(unsigned kernel, const ModelState &state) const {
    double wait = 0;
    for (unsigned input :
         std::get<KernelEvent>(facts.events.events[kernel].body).inputs) {
      if (state.done[input])
        continue;
      if (isKernel(facts.events.events[input]))
        return kInfinity;
      double ready =
          state.admitted[input]
              ? std::max(state.latencyEnd[input], state.now)
              : state.now + commOf(facts.events.events[input]).latency;
      wait = std::max(wait, ready + state.left[input] - state.now);
    }
    return wait;
  }

  void start(unsigned at) {
    started[at] = true;
    unsigned kernel = facts.kernels[at];
    order.push_back(kernel);
    lastRun = kernel;
    lastRunInSegment[facts.segmentOf(kernel)] = kernel;
    unsigned step = facts.stepOf(kernel);
    startedSteps.insert(step);
    unsigned &left =
        stepKernelsLeft.try_emplace(step, facts.stepKernels.lookup(step).size())
            .first->second;
    openStep = --left > 0 ? std::optional<unsigned>(step) : std::nullopt;
    runAt[kernel] = order.size() - 1;
    if (memory)
      memory->run(kernel);
    if (at != front) {
      startedAhead.push_back(at);
      return;
    }
    while (front < started.size() && started[front])
      ++front;
    llvm::erase_if(startedAhead, [&](unsigned ahead) { return ahead < front; });
  }

  // Kernel work in list order still to start before position `at`.
  double workBefore(unsigned at) const {
    if (at <= front)
      return 0;
    double work = facts.prefix[at] - facts.prefix[front];
    for (unsigned ahead : startedAhead)
      if (ahead < at)
        work -= facts.secondsOf(facts.kernels[ahead]);
    return work;
  }

  // R3's forecast: how soon a chain that `chainHead` would hold up needs one
  // of its links. Such a chain is not released, shares a link, has less slack
  // than `chainHead`'s time and has a supplier not yet run; it needs the link
  // once its supplier has run and its latency passed.
  double nextNeed(unsigned chainHead) const {
    const ScheduleFacts::Chain &chain = facts.chains[chainHead];
    double soonest = kInfinity;
    unsigned reach = front + kNeedReach * facts.options.window;
    const unsigned *first =
        llvm::partition_point(facts.bySupplier, [&](unsigned other) {
          return *facts.chains[other].supplierPosition < front;
        });
    for (unsigned other : llvm::make_range(first, facts.bySupplier.end())) {
      const ScheduleFacts::Chain &need = facts.chains[other];
      unsigned supplier = *need.supplierPosition;
      if (other == chainHead || released[other] || started[supplier] ||
          need.slack >= chain.time || !facts.sharesLink(chain, need))
        continue;
      soonest =
          std::min(soonest, workBefore(supplier) +
                                facts.secondsOf(facts.kernels[supplier]) +
                                commOf(facts.events.events[other]).latency);
      if (supplier > reach)
        break;
    }
    return soonest;
  }

  // Whether a held chain goes now: nothing needs its links before it would
  // finish, its slack is down to the margin, or its allowance is spent.
  bool due(unsigned chainHead, const ModelState &state) const {
    const ScheduleFacts::Chain &chain = facts.chains[chainHead];
    double slack = workBefore(*chain.firstReader) - chain.time;
    // The front waiting on the chain ends the hold.
    bool frontReads =
        front < facts.kernels.size() &&
        chain.readerSteps.contains(facts.stepOf(facts.kernels[front]));
    return frontReads || slack <= facts.options.holdMargin * chain.time ||
           state.now - holdStart[chainHead] >=
               allowance[chainHead] * (1 - 1e-12) ||
           nextNeed(chainHead) >= chain.time;
  }

  // R4: gives `idle` to the held chain the wait on `event` comes down to,
  // following the event's chain back to its head and whatever it waited
  // behind for a link.
  void traceBite(unsigned event, double idle, const ModelState &state) {
    for (unsigned step = 0; step < kTraceSteps; ++step) {
      unsigned chainHead = facts.head[event];
      if (wasHeld(chainHead)) {
        bites[chainHead] += std::min(idle, held[chainHead]);
        return;
      }
      if (std::optional<unsigned> blocker = blockedBy[event]) {
        unsigned blockerHead = facts.head[*blocker];
        if (wasHeld(blockerHead)) {
          double waited = std::max(
              0.0, state.finish[event] - state.released[event] -
                       aloneSeconds(facts.machine, facts.events.events[event]));
          bites[blockerHead] += std::min({idle, waited, held[blockerHead]});
          return;
        }
        event = *blocker;
        continue;
      }
      std::optional<unsigned> supplier =
          commOf(facts.events.events[event]).supplier;
      if (!supplier || isKernel(facts.events.events[*supplier]))
        return;
      event = *supplier;
    }
  }

  const ScheduleFacts &facts;
  llvm::ArrayRef<double> allowance;
  // Per list position, whether its kernel has started; the first position
  // not started, and those started past it.
  llvm::SmallVector<bool> started;
  unsigned front = 0;
  llvm::SmallVector<unsigned> startedAhead;
  std::optional<unsigned> lastRun;
  // Per step started, its kernel events not yet started, and the step whose
  // kernel events have started but not all.
  llvm::DenseMap<unsigned, unsigned> stepKernelsLeft;
  std::optional<unsigned> openStep;
  // The steps some kernel event of which has started.
  llvm::DenseSet<unsigned> startedSteps;
  // Per kernel event run, its place in the run order.
  llvm::DenseMap<unsigned, unsigned> runAt;
  // Per segment, the kernel event run last there.
  llvm::DenseMap<unsigned, std::optional<unsigned>> lastRunInSegment;
  // Per event, whether it was released (a held chain's head once issued),
  // and per head held, when its hold began.
  llvm::SmallVector<bool> released;
  llvm::SmallVector<double> holdStart;
  // The heads held now, in the order they were held.
  llvm::SmallVector<unsigned> holding;
  // Per communication event, what it first waited behind for a link.
  llvm::SmallVector<std::optional<unsigned>> blockedBy;
  // The bytes held, under R2.
  std::optional<HeldBytes> memory;
};

} // namespace

Schedule schedule(const EventList &events, const Machine &machine,
                  const ScheduleOptions &options) {
  assert(!events.infeasible && "only a feasible list is scheduled");
  ScheduleFacts facts(events, machine, options);
  llvm::SmallVector<double> allowance(events.events.size(), kInfinity);
  Schedule result;
  for (unsigned pass = 0;; ++pass) {
    SchedulePassDispatch dispatch(facts, allowance);
    ModelRecord model =
        criticalPathModel(events, machine, ModelPace{}, nullptr, &dispatch);
    SchedulePass &record = result.passes.emplace_back();
    record.modelTime = model.time;
    for (auto [chainHead, limit] : llvm::enumerate(allowance))
      if (limit != kInfinity)
        record.allowances.push_back({unsigned(chainHead), limit});
    double bitten = 0;
    for (auto [chainHead, bite] : dispatch.bites) {
      record.bites.push_back({chainHead, bite});
      bitten += bite;
    }
    llvm::sort(record.bites);
    for (auto [chainHead, time] : llvm::enumerate(dispatch.held)) {
      if (time == kInfinity || time <= 0)
        continue;
      std::optional<unsigned> issueAfter = dispatch.issueAfter[chainHead];
      if (issueAfter == commOf(events.events[chainHead]).supplier)
        issueAfter.reset();
      record.holds.push_back({unsigned(chainHead), issueAfter, time});
    }
    // Feedback only steers the passes; the schedule is the fastest of them,
    // the later on a tie as it holds less.
    if (pass == 0 || model.time <= result.passes[result.chosen].modelTime) {
      result.chosen = pass;
      result.order = std::move(dispatch.order);
      result.holds = record.holds;
    }
    if (bitten < options.biteStop * model.time ||
        pass == options.feedbackPasses)
      return result;
    // A chain that bit may next be held half as long as it was, counted
    // from its allowance where the hold overran it (holds end only at kernel
    // finishes); entering the last pass, not at all.
    bool last = pass + 1 == options.feedbackPasses;
    for (auto [chainHead, bite] : record.bites) {
      double time = dispatch.held[chainHead];
      allowance[chainHead] =
          last ? 0
               : std::max(0.0, std::min(allowance[chainHead], time) - time / 2);
    }
  }
}

ScheduledList scheduledList(const EventList &events, const Schedule &schedule) {
  assert(!events.infeasible && "only a feasible list is scheduled");
  unsigned count = events.events.size();
  // Per head, the kernel event its chain follows; per kernel event, the heads
  // following it, the held ones last.
  llvm::SmallVector<std::optional<unsigned>> gate(count);
  llvm::SmallVector<bool> heldLate(count, false);
  llvm::SmallVector<SmallVector<unsigned>> chainOf(count);
  llvm::SmallVector<unsigned> heads;
  llvm::SmallVector<unsigned> runsAt(count, 0);
  for (auto [at, kernel] : llvm::enumerate(schedule.order))
    runsAt[kernel] = at;
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (isKernel(event))
      continue;
    std::optional<unsigned> supplier = commOf(event).supplier;
    std::optional<unsigned> issueAfter = commOf(event).issueAfter;
    if (supplier && !isKernel(events.events[*supplier])) {
      assert(!issueAfter && "only a chain's head has an issue point");
      unsigned chainHead = index;
      while (std::optional<unsigned> up =
                 commOf(events.events[chainHead]).supplier) {
        if (isKernel(events.events[*up]))
          break;
        chainHead = *up;
      }
      chainOf[chainHead].push_back(index);
      continue;
    }
    chainOf[index].push_back(index);
    // A chain released by an issue point it already has follows the later
    // to run of that and its supplier.
    gate[index] = supplier;
    if (issueAfter && (!supplier || runsAt[*issueAfter] > runsAt[*supplier]))
      gate[index] = issueAfter;
    heads.push_back(index);
  }
  for (const ScheduleHold &hold : schedule.holds)
    if (hold.issueAfter) {
      gate[hold.head] = hold.issueAfter;
      heldLate[hold.head] = true;
    }
  llvm::SmallVector<SmallVector<unsigned>> following(count);
  llvm::SmallVector<unsigned> first;
  for (unsigned chainHead : heads)
    (gate[chainHead] ? following[*gate[chainHead]] : first)
        .push_back(chainHead);

  ScheduledList result;
  llvm::SmallVector<unsigned> renumbered(count, 0);
  auto place = [&](unsigned index) {
    renumbered[index] = result.original.size();
    result.original.push_back(index);
  };
  auto placeChains = [&](llvm::SmallVector<unsigned> &chainHeads) {
    llvm::stable_sort(chainHeads, [&](unsigned lhs, unsigned rhs) {
      return std::make_pair(heldLate[lhs], lhs) <
             std::make_pair(heldLate[rhs], rhs);
    });
    for (unsigned chainHead : chainHeads)
      for (unsigned index : chainOf[chainHead])
        place(index);
  };
  placeChains(first);
  for (unsigned kernel : schedule.order) {
    place(kernel);
    placeChains(following[kernel]);
  }
  assert(result.original.size() == count &&
         "the schedule runs every kernel event once");

  for (unsigned index : result.original) {
    Event event = events.events[index];
    if (auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      for (unsigned &input : kernel->inputs)
        input = renumbered[input];
    } else {
      CommEvent &comm = std::get<CommEvent>(event.body);
      assert(comm.previousChunks.empty() &&
             "only lists built by expand chain chunks, and none is scheduled");
      if (comm.supplier)
        comm.supplier = renumbered[*comm.supplier];
      if (heldLate[index])
        comm.issueAfter = renumbered[*gate[index]];
      else if (comm.issueAfter)
        comm.issueAfter = renumbered[*comm.issueAfter];
    }
    result.events.events.push_back(std::move(event));
  }
#ifndef NDEBUG
  for (auto [index, event] : llvm::enumerate(result.events.events)) {
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      assert(llvm::all_of(kernel->inputs,
                          [&](unsigned input) { return input < index; }) &&
             "a scheduled kernel event reads only earlier events");
      continue;
    }
    const CommEvent &comm = commOf(event);
    assert((!comm.supplier || *comm.supplier < index) &&
           (!comm.issueAfter || *comm.issueAfter < index) &&
           "a scheduled chain follows its supplier and issue point");
  }
#endif
  return result;
}

OrderMoves orderMoves(const EventList &events, llvm::ArrayRef<unsigned> order) {
  llvm::SmallVector<unsigned> listed;
  for (auto [index, event] : llvm::enumerate(events.events))
    if (isKernel(event))
      listed.push_back(index);
  assert(listed.size() == order.size() && "the order runs every kernel event");
  llvm::DenseMap<unsigned, unsigned> scheduledAt;
  for (auto [at, kernel] : llvm::enumerate(order))
    scheduledAt[kernel] = at;
  OrderMoves moves;
  for (auto [at, kernel] : llvm::enumerate(listed)) {
    unsigned now = scheduledAt.lookup(kernel);
    if (order[at] != kernel)
      ++moves.moved;
    moves.largestMove =
        std::max<unsigned>(moves.largestMove, now > at ? now - at : at - now);
    if (at + 1 == listed.size())
      continue;
    unsigned next = listed[at + 1];
    if (!llvm::is_contained(
            std::get<KernelEvent>(events.events[next].body).inputs, kernel))
      continue;
    ++moves.pairs;
    if (scheduledAt.lookup(next) != now + 1)
      ++moves.pairsBroken;
  }
  return moves;
}

ScheduleGrouping scheduleGrouping(const ProgramOrder &order,
                                  const EventList &events) {
  llvm::DenseSet<unsigned> withKernelEvents;
  for (const Event &event : events.events)
    if (isKernel(event))
      withKernelEvents.insert(event.step);
  // Per step, the kernel steps before it with no kernel event, events or
  // not: the IR keeps each in its place, so each is a border.
  SmallVector<unsigned> bordersBefore;
  unsigned borders = 0;
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    bordersBefore.push_back(borders);
    if (step.kind == ProgramOrder::Step::Kind::Kernel &&
        !withKernelEvents.contains(index))
      ++borders;
  }
  // An event starts a segment when a border lies between it and the event
  // before, or when it enters or leaves the events of a border step.
  ScheduleGrouping grouping;
  unsigned segment = 0;
  std::optional<std::tuple<unsigned, unsigned, std::optional<unsigned>>>
      previous;
  for (const Event &event : events.events) {
    const ProgramOrder::Step &step = order.steps[event.step];
    bool border = step.kind == ProgramOrder::Step::Kind::Kernel &&
                  !withKernelEvents.contains(event.step);
    std::tuple<unsigned, unsigned, std::optional<unsigned>> key = {
        step.callBorders, bordersBefore[event.step],
        border ? std::optional<unsigned>(event.step) : std::nullopt};
    if (previous && key != *previous)
      ++segment;
    previous = key;
    grouping.segments.push_back(segment);
    grouping.steps.push_back(event.step);
  }
  return grouping;
}

std::vector<BodyOrder> bodyOrders(const ProgramOrder &order,
                                  const EventList &events,
                                  const Schedule &schedule) {
  // Per body, per call instance: its kernels in schedule order and its holds.
  struct Instance {
    SmallVector<Operation *> kernels;
    llvm::SmallPtrSet<Operation *, 16> seen;
    SmallVector<std::pair<Operation *, Operation *>> held;
  };
  llvm::MapVector<Block *, std::map<unsigned, Instance>> bodies;
  auto stepOf = [&](unsigned event) -> const ProgramOrder::Step & {
    return order.steps[events.events[event].step];
  };
  for (unsigned kernel : schedule.order) {
    const ProgramOrder::Step &step = stepOf(kernel);
    if (step.kind != ProgramOrder::Step::Kind::Kernel)
      continue;
    Instance &instance = bodies[step.op->getBlock()][step.call];
    if (instance.seen.insert(step.op).second)
      instance.kernels.push_back(step.op);
  }
  for (const ScheduleHold &hold : schedule.holds) {
    if (!hold.issueAfter)
      continue;
    const ProgramOrder::Step &collective = stepOf(hold.head);
    assert(collective.kind == ProgramOrder::Step::Kind::Edge &&
           "only an edge's chain is held");
    bodies[collective.op->getBlock()][collective.call].held.push_back(
        {collective.op, stepOf(*hold.issueAfter).op});
  }
  std::vector<BodyOrder> result;
  for (auto &[block, instances] : bodies) {
    for (auto &[call, instance] : instances)
      llvm::sort(instance.held);
    const Instance &first = instances.begin()->second;
    if (llvm::any_of(instances, [&](const auto &entry) {
          return entry.second.held != first.held;
        }))
      continue;
    result.push_back({block, first.kernels, first.held});
  }
  return result;
}

double heldPeak(const EventList &events, llvm::ArrayRef<double> outputBytes) {
  HeldBytes memory(events, outputBytes);
  for (auto [index, event] : llvm::enumerate(events.events)) {
    if (isKernel(event))
      memory.run(index);
    else
      memory.release(index);
  }
  return memory.peak;
}

} // namespace mlir::enzyme::distributed::lns
