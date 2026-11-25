#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"

#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <tuple>
#include <variant>

namespace mlir::enzyme::distributed::lns {

namespace {

// The kinds named by a comma list, each looked up among `kinds` by `name`.
template <typename Kind, size_t N, typename Name>
std::optional<llvm::SmallVector<Kind>>
parseKinds(llvm::StringRef text, const Kind (&kinds)[N], Name name,
           std::string &error) {
  if (text.trim().empty()) {
    error = "the list is empty";
    return std::nullopt;
  }
  llvm::SmallVector<llvm::StringRef> names;
  text.split(names, ',');
  llvm::SmallVector<Kind> parsed;
  for (llvm::StringRef entry : names) {
    entry = entry.trim();
    if (entry.empty()) {
      error = "an empty name";
      return std::nullopt;
    }
    const Kind *found =
        llvm::find_if(kinds, [&](Kind kind) { return name(kind) == entry; });
    if (found == std::end(kinds)) {
      error = "unknown '" + entry.str() +
              "' (known: " + llvm::join(llvm::map_range(kinds, name), ", ") +
              ")";
      return std::nullopt;
    }
    if (llvm::is_contained(parsed, *found)) {
      error = "'" + entry.str() + "' given twice";
      return std::nullopt;
    }
    parsed.push_back(*found);
  }
  return parsed;
}

// 0 for each of `digits`.
DigitScores zeroScores(llvm::ArrayRef<ShardedDigit> digits) {
  DigitScores scores;
  for (const ShardedDigit &digit : digits)
    scores[digit] = 0;
  return scores;
}

} // namespace

llvm::StringRef destroyName(DestroyKind kind) {
  switch (kind) {
  case DestroyKind::Random:
    return "random";
  case DestroyKind::Blamed:
    return "blamed";
  case DestroyKind::ColorGroup:
    return "color-group";
  case DestroyKind::OperatorNeighborhood:
    return "operator-neighborhood";
  }
  llvm_unreachable("unknown destroy kind");
}

llvm::StringRef repairName(RepairKind kind) {
  switch (kind) {
  case RepairKind::Random:
    return "random";
  }
  llvm_unreachable("unknown repair kind");
}

std::optional<llvm::SmallVector<DestroyKind>>
parseDestroyKinds(llvm::StringRef text, std::string &error) {
  return parseKinds(text, kDestroyKinds, destroyName, error);
}

std::optional<llvm::SmallVector<RepairKind>>
parseRepairKinds(llvm::StringRef text, std::string &error) {
  return parseKinds(text, kRepairKinds, repairName, error);
}

//===----------------------------------------------------------------------===//
// Credit and blame
//===----------------------------------------------------------------------===//

std::vector<double> kernelSecondsByStep(const ProgramOrder &order,
                                        const EventList &events) {
  std::vector<double> seconds(order.steps.size(), 0);
  for (const Event &event : events.events)
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body))
      seconds[event.step] += kernel->seconds;
  return seconds;
}

std::vector<StepCredit> kernelStepCredits(const ProgramOrder &order,
                                          const EventList &events,
                                          const CostRecord &record,
                                          llvm::ArrayRef<double> unsharded) {
  assert(!record.infeasible && "only a feasible plan has critical steps");
  assert(record.ops.size() + record.events.size() == events.events.size() &&
         "`record` is the rollout of `events`");
  llvm::SmallVector<bool> criticalStep(order.steps.size(), false);
  for (unsigned event : record.criticalPath)
    if (std::holds_alternative<KernelEvent>(events.events[event].body))
      criticalStep[events.events[event].step] = true;
  std::vector<double> sharded = kernelSecondsByStep(order, events);
  std::vector<StepCredit> steps;
  for (auto [index, step] : llvm::enumerate(order.steps))
    if (step.kind == ProgramOrder::Step::Kind::Kernel)
      steps.push_back({unsigned(index),
                       unsharded.empty() ? sharded[index] : unsharded[index],
                       sharded[index], criticalStep[index]});
  return steps;
}

Heuristics creditAndBlame(const ProgramOrder &order,
                          llvm::ArrayRef<StepAxes> axes, const Machine &machine,
                          const Plan &plan, llvm::ArrayRef<unsigned> binding,
                          const EventList &events, const CostRecord &record,
                          llvm::ArrayRef<double> unsharded) {
  llvm::SmallVector<ShardedDigit> digits = shardedDigits(plan);
  Heuristics result{zeroScores(digits), zeroScores(digits)};

  for (const StepCredit &step :
       kernelStepCredits(order, events, record, unsharded)) {
    if (!step.critical)
      continue;
    llvm::SmallVector<ShardedDigit> carried;
    for (const ShardedDigit &digit : digits)
      if (llvm::is_contained(axes[step.step].slots, digit.axis))
        carried.push_back(digit);
    for (const ShardedDigit &digit : carried)
      result.credit[digit] +=
          (step.unsharded - step.sharded) / double(carried.size());
  }

  llvm::SmallVector<bool> onPath(events.events.size(), false);
  for (unsigned event : record.criticalPath)
    onPath[event] = true;
  std::vector<llvm::SmallVector<Owner>> owners =
      eventOwners(events, order, axes, plan, binding, machine);
  std::vector<DelaysByOwner> delays = delaysByOwner(record, owners);
  for (auto [op, byOwner] : llvm::zip_equal(record.ops, delays)) {
    if (!onPath[op.event])
      continue;
    for (const auto &[digit, seconds] : byOwner)
      result.blame[digit] += seconds;
  }
  return result;
}

FailureOr<Heuristics> heuristics(Evaluator &evaluator, const Scored &scored,
                                 llvm::ArrayRef<double> unsharded) {
  assert(!scored.record.infeasible &&
         "only a feasible plan has credit and blame");
  FailureOr<EventList> events = evaluator.events(scored.plan, scored.binding);
  if (failed(events))
    return failure();
  return creditAndBlame(evaluator.getOrder(), evaluator.getStepAxes(),
                        evaluator.getMachine(), scored.plan, scored.binding,
                        *events, scored.record, unsharded);
}

DigitScores netScores(const Heuristics &heuristics) {
  DigitScores net;
  for (const auto &[digit, credit] : heuristics.credit)
    net[digit] = credit - heuristics.blame.at(digit);
  return net;
}

std::vector<llvm::SmallVector<unsigned>>
kernelNeighborhoods(const ProgramOrder &order, llvm::ArrayRef<StepAxes> axes) {
  std::vector<llvm::SmallVector<unsigned>> neighborhoods;
  llvm::SmallPtrSet<Operation *, 16> seen;
  for (auto [step, stepAxes] : llvm::zip_equal(order.steps, axes))
    if (step.kind == ProgramOrder::Step::Kind::Kernel &&
        seen.insert(step.op).second)
      neighborhoods.push_back(stepAxes.slots);
  return neighborhoods;
}

//===----------------------------------------------------------------------===//
// Destroys and repairs
//===----------------------------------------------------------------------===//

unsigned uniform(std::mt19937 &rng, unsigned low, unsigned high) {
  return std::uniform_int_distribution<unsigned>(low, high)(rng);
}

unsigned biasedPick(std::mt19937 &rng, unsigned count, double power) {
  assert(count > 0 && "biasedPick needs a position to pick");
  double u = std::uniform_real_distribution<double>(0, 1)(rng);
  // generate_canonical may round up to 1.
  return std::min(count - 1, unsigned(std::pow(u, power) * count));
}

Draft randomDestroy(const Plan &plan, unsigned size, std::mt19937 &rng) {
  llvm::SmallVector<ShardedDigit> digits = shardedDigits(plan);
  unsigned taken = std::min<unsigned>(size, digits.size());
  // A partial Fisher-Yates shuffle: the first `taken` digits are a uniform
  // sample without replacement.
  for (unsigned index = 0; index < taken; ++index)
    std::swap(digits[index], digits[uniform(rng, index, digits.size() - 1)]);
  digits.truncate(taken);
  return {drop(plan, digits), taken};
}

Draft blamedDestroy(const Plan &plan, const DigitScores &net, unsigned size,
                    double power, std::mt19937 &rng) {
  llvm::SmallVector<ShardedDigit> remaining = shardedDigits(plan);
  llvm::sort(remaining, [&](const ShardedDigit &a, const ShardedDigit &b) {
    return std::make_tuple(net.at(a), a.axis, a.group) <
           std::make_tuple(net.at(b), b.axis, b.group);
  });
  llvm::SmallVector<ShardedDigit> chosen;
  unsigned taken = std::min<unsigned>(size, remaining.size());
  for (unsigned index = 0; index < taken; ++index) {
    unsigned position = biasedPick(rng, remaining.size(), power);
    chosen.push_back(remaining[position]);
    remaining.erase(remaining.begin() + position);
  }
  return {drop(plan, chosen), taken};
}

Draft colorGroupDestroy(const Plan &plan, std::mt19937 &rng) {
  if (plan.groups.empty())
    return {plan, 0};
  unsigned group = uniform(rng, 0, plan.groups.size() - 1);
  llvm::SmallVector<ShardedDigit> digits;
  for (unsigned axis : plan.groups[group].axes)
    digits.push_back({axis, group});
  return {drop(plan, digits), unsigned(digits.size())};
}

Draft operatorNeighborhoodDestroy(
    const Plan &plan, llvm::ArrayRef<llvm::SmallVector<unsigned>> neighborhoods,
    std::mt19937 &rng) {
  if (neighborhoods.empty())
    return {plan, 0};
  llvm::ArrayRef<unsigned> slots =
      neighborhoods[uniform(rng, 0, neighborhoods.size() - 1)];
  llvm::SmallVector<ShardedDigit> digits;
  for (const ShardedDigit &digit : shardedDigits(plan))
    if (llvm::is_contained(slots, digit.axis))
      digits.push_back(digit);
  return {drop(plan, digits), unsigned(digits.size())};
}

Plan randomRepair(const DigitProgram &program, const Plan &draft,
                  unsigned removed, std::mt19937 &rng) {
  Plan plan = draft;
  unsigned additions = uniform(rng, 0, removed + 1);
  for (unsigned added = 0; added < additions; ++added) {
    auto candidates = addable(program, plan);
    if (candidates.empty())
      break;
    const auto &[digit, groups] =
        candidates[uniform(rng, 0, candidates.size() - 1)];
    plan =
        add(program, plan, digit, groups[uniform(rng, 0, groups.size() - 1)]);
  }
  assert(!legality(program, plan) && "a repair keeps the plan legal");
  return plan;
}

} // namespace mlir::enzyme::distributed::lns
