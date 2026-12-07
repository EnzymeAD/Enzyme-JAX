#include "src/enzyme_ad/jax/Passes/Distributed/LnsWalk.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <variant>
#include <vector>

namespace mlir::enzyme::distributed::lns {

Canon canonOf(const DigitProgram &program, const Plan &plan,
              llvm::ArrayRef<unsigned> binding) {
  Canon canon;
  for (auto [group, meshDigit] : llvm::zip_equal(plan.groups, binding))
    canon.push_back(
        {group.prime, group.axes, program.meshDigits[meshDigit].swapClass});
  llvm::sort(canon);
  return canon;
}

llvm::SmallVector<Move> singleMoves(const DigitProgram &program,
                                    const Plan &plan,
                                    llvm::ArrayRef<unsigned> binding) {
  llvm::SmallVector<unsigned> order =
      llvm::to_vector(llvm::seq<unsigned>(0, plan.groups.size()));
  llvm::sort(order, [&](unsigned lhs, unsigned rhs) {
    return std::tie(plan.groups[lhs], lhs) < std::tie(plan.groups[rhs], rhs);
  });

  std::set<Canon> seen{canonOf(program, plan, binding)};
  llvm::SmallVector<Move> moves;
  for (unsigned group : order) {
    unsigned from = binding[group];
    const MeshDigit &own = program.meshDigits[from];
    for (auto [to, digit] : llvm::enumerate(program.meshDigits)) {
      if (digit.prime != own.prime || digit.swapClass == own.swapClass)
        continue;
      Move move{{group}, Binding(binding)};
      if (const unsigned *partner = llvm::find(binding, to);
          partner != binding.end()) {
        unsigned partnerGroup = partner - binding.begin();
        move.groups.push_back(partnerGroup);
        move.trial[partnerGroup] = from;
      }
      move.trial[group] = to;
      if (seen.insert(canonOf(program, plan, move.trial)).second)
        moves.push_back(std::move(move));
    }
  }
  return moves;
}

namespace {

// Re-times `comm` as if its part over mesh digit `oldDigit`, its volume and
// rounds on that digit's physical axis, ran over `newDigit` instead. Each
// digit's lone-step link against its port link gives its topology's factors:
// the volume is scaled by the ratio of their gammas (port over lone-step
// bandwidth), and the rounds, read in switch rounds at the old digit's
// lone-step latency, move to the new digit's. A move between two digits of one
// axis (a ring's) leaves the volume on that axis.
void moveToDigit(const Machine &machine, CommEvent &comm, unsigned oldDigit,
                 unsigned newDigit) {
  unsigned oldAxis = machine.digitLevel[oldDigit];
  unsigned newAxis = machine.digitLevel[newDigit];
  Link oldLink = machine.link(oldDigit);
  Link newLink = machine.link(newDigit);
  double gammaRatio =
      (machine.portLink(newDigit).bandwidth / newLink.bandwidth) /
      (machine.portLink(oldDigit).bandwidth / oldLink.bandwidth);
  double rounds = roundsOnAxis(machine, comm, oldAxis, oldLink.roundLatency);
  double volume = comm.volume[oldAxis] * gammaRatio;
  comm.volume[oldAxis] = 0;
  comm.volume[newAxis] += volume;
  comm.latency +=
      std::llround(rounds * (newLink.roundLatency - oldLink.roundLatency));
}

// The events of the chain `index` is a step of, from its first step on. A
// chain's steps are listed one after another, each the next one's supplier:
// boundEvents lists them so, and a scheduled list keeps them so.
llvm::SmallVector<unsigned> chainOf(const EventList &events, unsigned index) {
  const auto *comm = &std::get<CommEvent>(events.events[index].body);
  while (comm->chainIndex > 0) {
    assert(comm->supplier && "a chain's later step is supplied by the one "
                             "before it");
    index = *comm->supplier;
    comm = &std::get<CommEvent>(events.events[index].body);
  }
  llvm::SmallVector<unsigned> chain{index};
  for (unsigned next = index + 1; next < events.events.size(); ++next) {
    const auto *step = std::get_if<CommEvent>(&events.events[next].body);
    if (!step || step->supplier != next - 1 ||
        step->chainIndex != comm->chainIndex + 1)
      break;
    chain.push_back(next);
    comm = step;
  }
  return chain;
}

// Whether `move` changes how a critical collective's steps fill a ring or line
// axis: for some chain in `chains` that a moved group takes part in, the set
// of its mesh digits on a non-switch axis changes, with two or more on one
// side. Merging steps on one axis can close a ring and save a launch, and
// splitting them does the reverse; re-timing each event alone on a per-digit
// link sees neither.
bool changesClosure(const Machine &machine, const CriticalChainDigits &chains,
                    llvm::ArrayRef<unsigned> binding, const Move &move) {
  // Only the axes of the moved groups' digits can change.
  llvm::SmallVector<unsigned, 4> axes;
  for (unsigned group : move.groups)
    for (unsigned meshDigit : {binding[group], move.trial[group]}) {
      unsigned axis = machine.digitLevel[meshDigit];
      if (!machine.isSwitch(axis) && !llvm::is_contained(axes, axis))
        axes.push_back(axis);
    }
  if (axes.empty())
    return false;
  for (const llvm::SmallVector<unsigned> &before : chains) {
    llvm::SmallVector<unsigned> after(before);
    bool takesPart = false;
    for (unsigned &meshDigit : after)
      for (unsigned group : move.groups)
        if (meshDigit == binding[group]) {
          meshDigit = move.trial[group];
          takesPart = true;
          break;
        }
    if (!takesPart)
      continue;
    llvm::sort(after);
    for (unsigned axis : axes) {
      auto onAxis = [&](unsigned meshDigit) {
        return machine.digitLevel[meshDigit] == axis;
      };
      llvm::SmallVector<unsigned> axisBefore =
          llvm::to_vector(llvm::make_filter_range(before, onAxis));
      llvm::SmallVector<unsigned> axisAfter =
          llvm::to_vector(llvm::make_filter_range(after, onAxis));
      if (axisBefore != axisAfter &&
          std::max(axisBefore.size(), axisAfter.size()) >= 2)
        return true;
    }
  }
  return false;
}

// Whether `move` is a swap of two digits of one axis that `comm` both holds,
// so that the step is the same at the trial binding.
bool swapsWithinStep(const Machine &machine, const CommEvent &comm,
                     llvm::ArrayRef<unsigned> binding, const Move &move) {
  if (move.groups.size() != 2)
    return false;
  for (unsigned group : move.groups) {
    unsigned oldDigit = binding[group];
    unsigned newDigit = move.trial[group];
    if (machine.digitLevel[oldDigit] != machine.digitLevel[newDigit] ||
        llvm::is_contained(comm.meshDigits, oldDigit) !=
            llvm::is_contained(comm.meshDigits, newDigit))
      return false;
  }
  return true;
}

} // namespace

CriticalChainDigits criticalChainDigits(const Machine &machine,
                                        const EventList &events,
                                        const ModelRecord &model) {
  CriticalChainDigits chains;
  if (llvm::all_of(machine.topology, [](AxisTopology topology) {
        return topology == AxisTopology::Switch;
      }))
    return chains;
  std::set<unsigned> chainsSeen;
  for (unsigned index : model.critical) {
    if (!std::holds_alternative<CommEvent>(events.events[index].body))
      continue;
    llvm::SmallVector<unsigned> chain = chainOf(events, index);
    if (!chainsSeen.insert(chain.front()).second)
      continue;
    llvm::SmallVector<unsigned> digits;
    for (unsigned step : chain)
      llvm::append_range(
          digits, std::get<CommEvent>(events.events[step].body).meshDigits);
    llvm::sort(digits);
    digits.erase(std::unique(digits.begin(), digits.end()), digits.end());
    // A chain without a ring or line digit holds at most one after any move:
    // a moved group enters a chain only from one of its digits.
    if (llvm::any_of(digits, [&](unsigned meshDigit) {
          return !machine.isSwitch(machine.digitLevel[meshDigit]);
        }))
      chains.push_back(std::move(digits));
  }
  return chains;
}

bool speedsCritical(const Machine &machine, const EventList &events,
                    const ModelRecord &model, llvm::ArrayRef<unsigned> binding,
                    const Move &move, const CriticalChainDigits &chains) {
  for (unsigned group : move.groups) {
    unsigned oldDigit = binding[group];
    double before = 0;
    double after = 0;
    for (unsigned index : model.critical) {
      const Event &event = events.events[index];
      const auto *comm = std::get_if<CommEvent>(&event.body);
      if (!comm || !llvm::is_contained(comm->meshDigits, oldDigit) ||
          swapsWithinStep(machine, *comm, binding, move))
        continue;
      before += aloneSeconds(machine, event);
      Event moved = event;
      moveToDigit(machine, std::get<CommEvent>(moved.body), oldDigit,
                  move.trial[group]);
      after += aloneSeconds(machine, moved);
    }
    if (after < before)
      return true;
  }
  return changesClosure(machine, chains, binding, move);
}

double movedModelTime(const Machine &machine, const EventList &events,
                      llvm::ArrayRef<unsigned> binding, const Move &move) {
  EventList moved = events;
  for (Event &event : moved.events) {
    auto *comm = std::get_if<CommEvent>(&event.body);
    if (!comm)
      continue;
    // The moved groups' old digits the event covers, each with its new digit.
    llvm::SmallVector<std::pair<unsigned, unsigned>, 2> digitMoves;
    for (unsigned group : move.groups)
      if (llvm::is_contained(comm->meshDigits, binding[group]))
        digitMoves.push_back({binding[group], move.trial[group]});
    if (digitMoves.empty())
      continue;
    unsigned oldAxis = machine.digitLevel[digitMoves.front().first];
    unsigned newAxis = machine.digitLevel[digitMoves.front().second];
    if (digitMoves.size() == 1) {
      moveToDigit(machine, *comm, digitMoves.front().first,
                  digitMoves.front().second);
    } else {
      double oldRounds =
          roundsOnAxis(machine, *comm, oldAxis, machine.roundLatency[oldAxis]);
      double newRounds =
          roundsOnAxis(machine, *comm, newAxis, machine.roundLatency[newAxis]);
      if (newAxis != oldAxis)
        std::swap(comm->volume[newAxis], comm->volume[oldAxis]);
      comm->latency += std::llround(
          (oldRounds - newRounds) *
          (machine.roundLatency[newAxis] - machine.roundLatency[oldAxis]));
    }
    for (auto [from, to] : digitMoves)
      *llvm::find(comm->meshDigits, from) = to;
    llvm::sort(comm->meshDigits);
  }
  return criticalPathModel(moved, machine).time;
}

namespace {

// A binding the walk has priced, with what the next descent step's filter and
// its rollout read.
struct Point {
  Binding binding;
  EventList events;
  ModelRecord model;
};

class McpWalk {
public:
  McpWalk(const DigitProgram &program, const Machine &machine, const Plan &plan,
          unsigned movesPerStep, const WalkHooks &hooks)
      : program(program), machine(machine), plan(plan),
        movesPerStep(movesPerStep), hooks(hooks) {}

  FailureOr<WalkResult> run(llvm::ArrayRef<unsigned> start,
                            const EventList &startEvents,
                            const CostRecord &startRecord) {
    assert(Binding(start) == canonicalBinding(program, plan, start) &&
           "the start binding is canonical");
    result.binding = Binding(start);
    result.record = startRecord;
    if (plan.groups.empty() || startRecord.infeasible)
      return std::move(result);

    Point current{Binding(start), startEvents,
                  criticalPathModel(startEvents, machine)};
    modelTimes[current.binding] = current.model.time;
    std::set<Canon> tried{canonOf(program, plan, start)};
    while (true) {
      double floor = 1e-9 * result.record.time;
      FailureOr<std::vector<Point>> path = descend(current, floor);
      if (failed(path))
        return failure();
      unsigned descent = result.paths.size();
      result.paths.emplace_back();
      for (const Point &point : *path)
        result.paths.back().push_back({point.binding, point.model.time});

      size_t whole = path->size();
      size_t size = whole;
      bool kept = false;
      for (; size >= 1; size /= 2) {
        Point &point = (*path)[size - 1];
        if (!tried.insert(canonOf(program, plan, point.binding)).second)
          continue;
        FailureOr<CostRecord> record =
            hooks.rollout(point.binding, point.events);
        if (failed(record))
          return failure();
        kept = better(*record, result.record);
        result.trials.push_back({point.binding, *record, kept, descent});
        if (kept) {
          result.binding = point.binding;
          result.record = std::move(*record);
          current = std::move(point);
          break;
        }
      }
      // A descent from the path's end would find nothing, as its last step
      // did.
      if (!kept || size == whole)
        return std::move(result);
    }
  }

private:
  // The model time of a canonical binding, priced on a miss; a fresh price's
  // events and model go to `fresh`.
  FailureOr<double> modelTime(const Binding &binding,
                              std::optional<Point> &fresh) {
    if (auto found = modelTimes.find(binding); found != modelTimes.end())
      return found->second;
    FailureOr<Point> point = pricePoint(binding);
    if (failed(point))
      return failure();
    double time = point->model.time;
    modelTimes[binding] = time;
    fresh = std::move(*point);
    return time;
  }

  FailureOr<Point> pricePoint(const Binding &binding) {
    FailureOr<EventList> events = hooks.price(binding);
    if (failed(events))
      return failure();
    ++result.ratings;
    ModelRecord model = criticalPathModel(*events, machine);
    return Point{binding, std::move(*events), std::move(model)};
  }

  // The moves a step from `at` rates: those passing speedsCritical, in listed
  // order; when movesPerStep is above 0 and more pass, the movesPerStep of
  // least movedModelTime, least first (the first listed of equal times first).
  llvm::SmallVector<Move> ratedMoves(const Point &at) {
    llvm::SmallVector<Move> moves = singleMoves(program, plan, at.binding);
    CriticalChainDigits chains =
        criticalChainDigits(machine, at.events, at.model);
    llvm::erase_if(moves, [&](const Move &move) {
      return !speedsCritical(machine, at.events, at.model, at.binding, move,
                             chains);
    });
    if (movesPerStep == 0 || moves.size() <= movesPerStep)
      return moves;
    llvm::SmallVector<std::pair<double, unsigned>> ranked;
    for (auto [index, move] : llvm::enumerate(moves))
      ranked.push_back(
          {movedModelTime(machine, at.events, at.binding, move), index});
    llvm::sort(ranked);
    llvm::SmallVector<Move> kept;
    for (unsigned index : llvm::make_second_range(
             llvm::ArrayRef(ranked).take_front(movesPerStep)))
      kept.push_back(std::move(moves[index]));
    return kept;
  }

  // The steepest descent on the model from `from`, gains measured against
  // `from`'s model time; `from` itself is not on the path.
  FailureOr<std::vector<Point>> descend(const Point &from, double floor) {
    std::vector<Point> path;
    double base = from.model.time;
    double value = 0;
    unsigned rated = 0;
    while (rated < kPathRatings) {
      const Point &at = path.empty() ? from : path.back();
      std::optional<double> bestGain;
      Binding bestBinding;
      std::optional<Point> bestPoint;
      for (const Move &move : ratedMoves(at)) {
        ++rated;
        Binding trial = canonicalBinding(program, plan, move.trial);
        std::optional<Point> fresh;
        FailureOr<double> time = modelTime(trial, fresh);
        if (failed(time))
          return failure();
        double gain = base - *time;
        if (gain > value + floor && (!bestGain || gain > *bestGain)) {
          bestGain = gain;
          bestBinding = std::move(trial);
          bestPoint = std::move(fresh);
        }
      }
      if (!bestGain)
        break;
      // A binding rated earlier in the walk has only its time cached.
      if (!bestPoint) {
        FailureOr<Point> point = pricePoint(bestBinding);
        if (failed(point))
          return failure();
        bestPoint = std::move(*point);
      }
      value = *bestGain;
      path.push_back(std::move(*bestPoint));
    }
    return std::move(path);
  }

  const DigitProgram &program;
  const Machine &machine;
  const Plan &plan;
  unsigned movesPerStep;
  const WalkHooks &hooks;
  WalkResult result;
  std::map<Binding, double> modelTimes;
};

} // namespace

FailureOr<WalkResult> mcpWalk(const DigitProgram &program,
                              const Machine &machine, const Plan &plan,
                              llvm::ArrayRef<unsigned> start,
                              const EventList &startEvents,
                              const CostRecord &startRecord,
                              unsigned movesPerStep, const WalkHooks &hooks) {
  return McpWalk(program, machine, plan, movesPerStep, hooks)
      .run(start, startEvents, startRecord);
}

} // namespace mlir::enzyme::distributed::lns
