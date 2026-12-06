#include "src/enzyme_ad/jax/Passes/Distributed/LnsWalk.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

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

// Re-times `comm` as if its part on physical axis `oldAxis`, its volume and
// its rounds there, ran on `newAxis` instead. A move between two digits of
// one axis (a ring's) leaves the volume on that axis.
void moveToAxis(const Machine &machine, CommEvent &comm, unsigned oldAxis,
                unsigned newAxis) {
  double rounds =
      roundsOnAxis(machine, comm, oldAxis, machine.roundLatency[oldAxis]);
  if (newAxis != oldAxis) {
    comm.volume[newAxis] += comm.volume[oldAxis];
    comm.volume[oldAxis] = 0;
  }
  comm.latency += std::llround(
      rounds * (machine.roundLatency[newAxis] - machine.roundLatency[oldAxis]));
}

} // namespace

bool speedsCritical(const Machine &machine, const EventList &events,
                    const ModelRecord &model, llvm::ArrayRef<unsigned> binding,
                    const Move &move) {
  for (unsigned group : move.groups) {
    unsigned oldDigit = binding[group];
    unsigned oldAxis = machine.digitLevel[oldDigit];
    unsigned newAxis = machine.digitLevel[move.trial[group]];
    double before = 0;
    double after = 0;
    for (unsigned index : model.critical) {
      const Event &event = events.events[index];
      const auto *comm = std::get_if<CommEvent>(&event.body);
      if (!comm || !llvm::is_contained(comm->meshDigits, oldDigit))
        continue;
      before += aloneSeconds(machine, event);
      Event moved = event;
      moveToAxis(machine, std::get<CommEvent>(moved.body), oldAxis, newAxis);
      after += aloneSeconds(machine, moved);
    }
    if (after < before)
      return true;
  }
  return false;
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
      moveToAxis(machine, *comm, oldAxis, newAxis);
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
    llvm::erase_if(moves, [&](const Move &move) {
      return !speedsCritical(machine, at.events, at.model, at.binding, move);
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
