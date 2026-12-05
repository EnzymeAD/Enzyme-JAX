#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <set>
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
  case DestroyKind::Opportunity:
    return "opportunity";
  case DestroyKind::ColorGroup:
    return "color-group";
  case DestroyKind::OperatorNeighborhood:
    return "operator-neighborhood";
  case DestroyKind::Fix:
    return "fix";
  }
  llvm_unreachable("unknown destroy kind");
}

bool destroyAlwaysAvailable(DestroyKind kind) {
  return kind != DestroyKind::Opportunity && kind != DestroyKind::Fix;
}

llvm::StringRef repairName(RepairKind kind) {
  switch (kind) {
  case RepairKind::Random:
    return "random";
  case RepairKind::Greedy:
    return "greedy";
  case RepairKind::Regret:
    return "regret";
  }
  llvm_unreachable("unknown repair kind");
}

std::optional<llvm::SmallVector<DestroyKind>>
parseDestroyKinds(llvm::StringRef text, std::string &error) {
  std::optional<llvm::SmallVector<DestroyKind>> kinds =
      parseKinds(text, kDestroyKinds, destroyName, error);
  if (kinds && llvm::none_of(*kinds, destroyAlwaysAvailable)) {
    llvm::SmallVector<llvm::StringRef> always;
    for (DestroyKind kind : kDestroyKinds)
      if (destroyAlwaysAvailable(kind))
        always.push_back(destroyName(kind));
    error = "every destroy listed can be unavailable; list one that always "
            "applies too (" +
            llvm::join(always, ", ") + ")";
    return std::nullopt;
  }
  return kinds;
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
  Heuristics result{zeroScores(digits), zeroScores(digits),
                    llvm::SmallVector<bool>(order.steps.size(), false)};

  for (const StepCredit &step :
       kernelStepCredits(order, events, record, unsharded)) {
    if (!step.critical)
      continue;
    result.criticalSteps[step.step] = true;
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
  FailureOr<EventList> events =
      evaluator.recordEvents(scored.plan, scored.binding);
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

double unitUniform(std::mt19937 &rng) {
  return std::uniform_real_distribution<double>(0, 1)(rng);
}

unsigned biasedPick(std::mt19937 &rng, unsigned count, double power) {
  assert(count > 0 && "biasedPick needs a position to pick");
  double u = unitUniform(rng);
  // generate_canonical may round up to 1.
  return std::min(count - 1, unsigned(std::pow(u, power) * count));
}

Draft takeOut(const Plan &plan, llvm::ArrayRef<unsigned> binding,
              llvm::ArrayRef<ShardedDigit> digits) {
  assert((binding.empty() || binding.size() == plan.groups.size()) &&
         "the binding has a mesh digit per group");
  llvm::SmallVector<unsigned> removedPerGroup(plan.groups.size(), 0);
  for (const ShardedDigit &digit : digits)
    ++removedPerGroup[digit.group];
  Draft draft{drop(plan, digits), unsigned(digits.size())};
  // drop keeps the groups it doesn't empty, in order.
  for (auto [group, meshDigit] : llvm::enumerate(binding))
    if (removedPerGroup[group] < plan.groups[group].axes.size())
      draft.hints.push_back(meshDigit);
  for (const ShardedDigit &digit : digits)
    draft.takenAxes.push_back(digit.axis);
  llvm::sort(draft.takenAxes);
  draft.takenAxes.erase(llvm::unique(draft.takenAxes), draft.takenAxes.end());
  return draft;
}

Draft randomDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                    unsigned size, std::mt19937 &rng) {
  llvm::SmallVector<ShardedDigit> digits = shardedDigits(plan);
  unsigned taken = std::min<unsigned>(size, digits.size());
  // A partial Fisher-Yates shuffle: the first `taken` digits are a uniform
  // sample without replacement.
  for (unsigned index = 0; index < taken; ++index)
    std::swap(digits[index], digits[uniform(rng, index, digits.size() - 1)]);
  digits.truncate(taken);
  return takeOut(plan, binding, digits);
}

Draft blamedDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                    const DigitScores &net, unsigned size, double power,
                    std::mt19937 &rng) {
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
  return takeOut(plan, binding, chosen);
}

Draft colorGroupDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                        std::mt19937 &rng) {
  if (plan.groups.empty())
    return takeOut(plan, binding, {});
  unsigned group = uniform(rng, 0, plan.groups.size() - 1);
  llvm::SmallVector<ShardedDigit> digits;
  for (unsigned axis : plan.groups[group].axes)
    digits.push_back({axis, group});
  return takeOut(plan, binding, digits);
}

Draft operatorNeighborhoodDestroy(
    const Plan &plan, llvm::ArrayRef<unsigned> binding,
    llvm::ArrayRef<llvm::SmallVector<unsigned>> neighborhoods,
    std::mt19937 &rng) {
  if (neighborhoods.empty())
    return takeOut(plan, binding, {});
  llvm::ArrayRef<unsigned> slots =
      neighborhoods[uniform(rng, 0, neighborhoods.size() - 1)];
  llvm::SmallVector<ShardedDigit> digits;
  for (const ShardedDigit &digit : shardedDigits(plan))
    if (llvm::is_contained(slots, digit.axis))
      digits.push_back(digit);
  return takeOut(plan, binding, digits);
}

//===----------------------------------------------------------------------===//
// Colouring fix
//===----------------------------------------------------------------------===//

KempeMove kempe(const DigitProgram &program, const Plan &plan,
                ShardedDigit seed, unsigned h, std::optional<unsigned> other) {
  unsigned g = seed.group;
  const Group &source = plan.groups[g];
  bool newGroup = h == plan.groups.size();
  assert(llvm::is_contained(source.axes, seed.axis) && h != g &&
         h <= plan.groups.size() && "a member of g, and another group");
  assert((!newGroup || !other) && "a new group has no second seed");
  assert((newGroup || plan.groups[h].prime == source.prime) &&
         "an exchange is between groups of one prime");
  llvm::ArrayRef<unsigned> target;
  if (!newGroup)
    target = plan.groups[h].axes;
  assert((!other || llvm::is_contained(target, *other)) &&
         "the second seed is a member of h");

  // Each group is free of conflicts, so the chain alternates between them:
  // h's axes conflicting with what leaves g, then g's conflicting with what
  // leaves h, until neither grows.
  auto conflictsWithAny = [&](unsigned axis, llvm::ArrayRef<unsigned> axes) {
    return llvm::any_of(
        axes, [&](unsigned other) { return program.conflict(axis, other); });
  };
  KempeMove move;
  move.g = g;
  move.h = h;
  move.left = {seed.axis};
  move.seeds = {seed};
  if (other) {
    move.right = {*other};
    move.seeds.push_back({*other, h});
  }
  while (true) {
    llvm::SmallVector<unsigned> growRight;
    for (unsigned axis : target)
      if (!llvm::is_contained(move.right, axis) &&
          conflictsWithAny(axis, move.left))
        growRight.push_back(axis);
    move.right.append(growRight);
    llvm::SmallVector<unsigned> growLeft;
    for (unsigned axis : source.axes)
      if (!llvm::is_contained(move.left, axis) &&
          conflictsWithAny(axis, move.right))
        growLeft.push_back(axis);
    move.left.append(growLeft);
    if (growRight.empty() && growLeft.empty())
      break;
  }
  llvm::sort(move.left);
  llvm::sort(move.right);

  auto swapped = [](llvm::ArrayRef<unsigned> axes,
                    llvm::ArrayRef<unsigned> leaving,
                    llvm::ArrayRef<unsigned> arriving) {
    llvm::SmallVector<unsigned> result;
    for (unsigned axis : axes)
      if (!llvm::is_contained(leaving, axis))
        result.push_back(axis);
    result.append(arriving.begin(), arriving.end());
    return result;
  };
  move.groups = plan.groups;
  if (newGroup)
    move.groups.emplace_back(source.prime, llvm::ArrayRef<unsigned>{});
  move.groups[g] =
      Group(source.prime, swapped(source.axes, move.left, move.right));
  move.groups[h] = Group(source.prime, swapped(target, move.right, move.left));
  for (const Group &group : move.groups)
    if (!group.axes.empty())
      move.plan.groups.push_back(group);
  assert(!legality(program, move.plan) &&
         "a Kempe exchange keeps the plan legal");
  return move;
}

namespace {

// The changed plan of `move` with each kept group named by its index in
// `parent`, -1 for a new group: what decides its inherited binding.
std::vector<std::pair<Group, int>> candidateKey(const Plan &parent,
                                                const KempeMove &move) {
  std::vector<std::pair<Group, int>> key;
  for (auto [index, group] : llvm::enumerate(move.groups))
    if (!group.axes.empty())
      key.emplace_back(group,
                       index < parent.groups.size() ? int(index) : int(-1));
  llvm::sort(key);
  return key;
}

} // namespace

std::vector<KempeMove> fixMoves(const DigitProgram &program, const Plan &plan) {
  PlanId here = planId(plan);
  std::vector<KempeMove> moves;
  auto offer = [&](KempeMove move) {
    if (!(planId(move.plan) == here))
      moves.push_back(std::move(move));
  };
  unsigned count = plan.groups.size();
  for (unsigned g = 0; g < count; ++g) {
    uint64_t prime = plan.groups[g].prime;
    unsigned groupsOfPrime = llvm::count_if(
        plan.groups, [&](const Group &other) { return other.prime == prime; });
    bool spare = groupsOfPrime < program.meshDigitCount(prime);
    for (unsigned axis : plan.groups[g].axes)
      for (unsigned h = 0; h < count + (spare ? 1 : 0); ++h)
        if (h != g && (h == count || plan.groups[h].prime == prime))
          offer(kempe(program, plan, {axis, g}, h, std::nullopt));
  }
  for (unsigned g = 0; g < count; ++g)
    for (unsigned h = g + 1; h < count; ++h) {
      if (plan.groups[g].prime != plan.groups[h].prime)
        continue;
      for (unsigned axis : plan.groups[g].axes)
        for (unsigned other : plan.groups[h].axes)
          offer(kempe(program, plan, {axis, g}, h, other));
    }
  llvm::stable_sort(moves, [](const KempeMove &a, const KempeMove &b) {
    return a.chainSize() < b.chainSize();
  });

  std::set<std::vector<std::pair<Group, int>>> seen;
  std::vector<KempeMove> unique;
  for (KempeMove &move : moves)
    if (seen.insert(candidateKey(plan, move)).second)
      unique.push_back(std::move(move));
  return unique;
}

FailureOr<InheritedBinding> inheritedBinding(const DigitProgram &program,
                                             const Machine &machine,
                                             llvm::ArrayRef<unsigned> binding,
                                             const KempeMove &move,
                                             PlanEvents events) {
  auto priced = [&](const Binding &trial) -> FailureOr<InheritedBinding> {
    Binding canonical = canonicalBinding(program, move.plan, trial);
    FailureOr<EventList> list = events(move.plan, canonical);
    if (failed(list))
      return failure();
    return InheritedBinding{std::move(canonical),
                            criticalPathModel(*list, machine).time};
  };

  Binding kept;
  std::optional<unsigned> newGroup;
  for (auto [index, group] : llvm::enumerate(move.groups)) {
    if (group.axes.empty())
      continue;
    if (index < binding.size()) {
      kept.push_back(binding[index]);
    } else {
      newGroup = kept.size();
      // Filled below with each free mesh digit tried.
      kept.push_back(0);
    }
  }
  if (!newGroup)
    return priced(kept);

  uint64_t prime = move.plan.groups[*newGroup].prime;
  std::set<unsigned> classes;
  std::optional<InheritedBinding> best;
  for (unsigned meshDigit = 0; meshDigit < program.meshDigits.size();
       ++meshDigit) {
    const MeshDigit &digit = program.meshDigits[meshDigit];
    bool held = false;
    for (unsigned group = 0; group < kept.size(); ++group)
      held |= group != *newGroup && kept[group] == meshDigit;
    if (digit.prime != prime || held || !classes.insert(digit.swapClass).second)
      continue;
    Binding trial = kept;
    trial[*newGroup] = meshDigit;
    FailureOr<InheritedBinding> tried = priced(trial);
    if (failed(tried))
      return failure();
    if (!best || tried->modelTime < best->modelTime)
      best = std::move(*tried);
  }
  assert(best && "a new group has a spare mesh digit of its prime");
  return std::move(*best);
}

FailureOr<FixRanking> rankFixes(const DigitProgram &program,
                                const Machine &machine, const Plan &plan,
                                llvm::ArrayRef<unsigned> binding,
                                PlanEvents events) {
  FailureOr<EventList> parentEvents = events(plan, binding);
  if (failed(parentEvents))
    return failure();
  FixRanking ranking{criticalPathModel(*parentEvents, machine).time, {}};
  if (!std::isfinite(ranking.modelTime))
    return ranking;

  // Per changed plan, the best-scored move and its place in fixMoves' order.
  struct Entry {
    RankedFix fix;
    unsigned order;
  };
  std::map<PlanId, Entry> best;
  double floor = 1e-9 * ranking.modelTime;
  std::vector<KempeMove> moves = fixMoves(program, plan);
  for (unsigned order = 0; order < moves.size(); ++order) {
    KempeMove &move = moves[order];
    FailureOr<InheritedBinding> inherited =
        inheritedBinding(program, machine, binding, move, events);
    if (failed(inherited))
      return failure();
    double score = ranking.modelTime - inherited->modelTime;
    if (!(score > floor))
      continue;
    assert(
        planId(placeWanted(program, fixDestroy(plan, binding, move, 0, nullptr))
                   .plan) == planId(move.plan) &&
        "taking an exchange apart and placing its wanted digits rebuilds "
        "it");
    PlanId id = planId(move.plan);
    auto found = best.find(id);
    if (found != best.end() && !(score > found->second.fix.score))
      continue;
    Entry entry{{score, std::move(move), std::move(inherited->binding)}, order};
    if (found == best.end())
      best.emplace(std::move(id), std::move(entry));
    else
      found->second = std::move(entry);
  }

  std::vector<Entry> entries;
  for (auto &[id, entry] : best)
    entries.push_back(std::move(entry));
  llvm::sort(entries, [](const Entry &a, const Entry &b) {
    return std::make_tuple(-a.fix.score, a.fix.move.chainSize(), a.order) <
           std::make_tuple(-b.fix.score, b.fix.move.chainSize(), b.order);
  });
  for (Entry &entry : entries)
    ranking.fixes.push_back(std::move(entry.fix));
  return ranking;
}

Draft fixDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                 const KempeMove &fix, unsigned extra, const DigitScores *net) {
  bool newGroup = fix.h == plan.groups.size();
  uint64_t prime = plan.groups[fix.g].prime;
  llvm::SmallVector<ShardedDigit> removed;
  // (old group, axis): where each chain member goes.
  llvm::SmallVector<std::pair<unsigned, unsigned>> wanted;
  for (unsigned axis : fix.left) {
    removed.push_back({axis, fix.g});
    wanted.push_back({fix.h, axis});
  }
  for (unsigned axis : fix.right) {
    removed.push_back({axis, fix.h});
    wanted.push_back({fix.g, axis});
  }
  llvm::sort(wanted);

  // Room for the repair: more digits of g and h that stay, while each group
  // keeps one.
  if (extra > 0) {
    assert(net && "the net scores order the extra digits");
    std::map<unsigned, unsigned> staying;
    llvm::SmallVector<std::tuple<double, unsigned, unsigned>> candidates;
    auto addStaying = [&](unsigned group, llvm::ArrayRef<unsigned> leaving) {
      for (unsigned axis : plan.groups[group].axes)
        if (!llvm::is_contained(leaving, axis)) {
          ++staying[group];
          candidates.push_back({net->at({axis, group}), axis, group});
        }
    };
    addStaying(fix.g, fix.left);
    if (!newGroup)
      addStaying(fix.h, fix.right);
    llvm::sort(candidates);
    unsigned taken = 0;
    for (const auto &[score, axis, group] : candidates) {
      if (taken == extra)
        break;
      if (staying[group] > 1) {
        --staying[group];
        removed.push_back({axis, group});
        ++taken;
      }
    }
  }

  // drop deletes the groups it empties and keeps the others in order.
  llvm::SmallVector<unsigned> removedPerGroup(plan.groups.size(), 0);
  for (const ShardedDigit &digit : removed)
    ++removedPerGroup[digit.group];
  auto emptied = [&](unsigned group) {
    return removedPerGroup[group] == plan.groups[group].axes.size();
  };
  Draft draft = takeOut(plan, binding, removed);
  for (const auto &[group, axis] : wanted) {
    if (group == plan.groups.size() || emptied(group)) {
      draft.wanted.push_back({{axis, prime}, group, /*newGroup=*/true});
      continue;
    }
    unsigned emptiedBefore =
        llvm::count_if(llvm::seq<unsigned>(0, group), emptied);
    draft.wanted.push_back(
        {{axis, prime}, group - emptiedBefore, /*newGroup=*/false});
  }
  return draft;
}

Draft placeWanted(const DigitProgram &program, const Draft &draft) {
  Plan plan = draft.plan;
  // Per tag, the group its first placed digit started.
  std::map<unsigned, unsigned> started;
  for (const WantedDigit &wanted : draft.wanted) {
    llvm::SmallVector<unsigned> legal =
        legalGroups(program, plan, wanted.digit);
    unsigned target = wanted.target;
    if (wanted.newGroup) {
      auto found = started.find(wanted.target);
      target = found != started.end() ? found->second : plan.groups.size();
    }
    if (!llvm::is_contained(legal, target))
      continue;
    if (wanted.newGroup && target == plan.groups.size())
      started[wanted.target] = target;
    plan = add(program, plan, wanted.digit, target);
  }
  return {std::move(plan), draft.removed, {}, draft.hints, draft.takenAxes};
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

namespace {

// One way to extend a plan: a digit, one of its legal groups, and its gain.
struct Addition {
  double gain;
  Digit digit;
  unsigned group;
};

// The estimator a repair step reads: over `plan`, the draft so far, with the
// draft's hints.
GainEstimator stepEstimator(const EstimateSources &sources, const Draft &draft,
                            const Plan &plan,
                            llvm::ArrayRef<bool> criticalSteps) {
  return GainEstimator(sources, Draft{plan, draft.removed, {}, draft.hints},
                       criticalSteps);
}

void recordStep(RepairTrace *trace, const Plan &plan, const Addition &added,
                double gap) {
  if (trace)
    trace->steps.push_back({added.digit, added.group,
                            added.group == plan.groups.size(), added.gain,
                            gap});
}

} // namespace

FailureOr<Plan> greedyRepair(const EstimateSources &sources, const Draft &draft,
                             llvm::ArrayRef<bool> criticalSteps,
                             double skipBest, std::mt19937 &rng,
                             RepairTrace *trace) {
  assert(draft.wanted.empty() && "a repair starts from a placed draft");
  const DigitProgram &program = sources.program;
  Plan plan = draft.plan;
  while (true) {
    GainEstimator estimator =
        stepEstimator(sources, draft, plan, criticalSteps);
    llvm::SmallVector<Addition> additions;
    for (const auto &[digit, groups] : addable(program, plan)) {
      FailureOr<llvm::SmallVector<std::pair<double, unsigned>>> ranked =
          estimator.bestGroups(digit, groups);
      if (failed(ranked))
        return failure();
      for (const auto &[gain, group] : *ranked)
        additions.push_back({gain, digit, group});
    }
    llvm::stable_sort(additions, [](const Addition &a, const Addition &b) {
      return std::make_tuple(-a.gain, a.digit.axis, a.digit.prime, a.group) <
             std::make_tuple(-b.gain, b.digit.axis, b.digit.prime, b.group);
    });
    if (additions.empty() || !(additions.front().gain > 0)) {
      if (trace && !additions.empty())
        trace->stopBest = additions.front().gain;
      return plan;
    }
    bool skip = skipBest > 0 && unitUniform(rng) < skipBest &&
                additions.size() > 1 && additions[1].gain > 0;
    const Addition &chosen = skip ? additions[1] : additions.front();
    recordStep(trace, plan, chosen, 0);
    plan = add(program, plan, chosen.digit, chosen.group);
  }
}

FailureOr<Plan> regretRepair(const EstimateSources &sources, const Draft &draft,
                             llvm::ArrayRef<bool> criticalSteps,
                             RepairTrace *trace) {
  assert(draft.wanted.empty() && "a repair starts from a placed draft");
  const DigitProgram &program = sources.program;
  Plan plan = draft.plan;
  while (true) {
    GainEstimator estimator =
        stepEstimator(sources, draft, plan, criticalSteps);
    std::optional<double> bestGain;
    std::optional<std::pair<Regret, Digit>> chosen;
    // P's max over (gap, best, axis): ties go to the larger axis and prime.
    auto key = [](const Regret &regret, Digit digit) {
      return std::make_tuple(regret.gap, regret.best, digit.axis, digit.prime);
    };
    for (const auto &[digit, groups] : addable(program, plan)) {
      FailureOr<Regret> found = regret(estimator, digit, groups);
      if (failed(found))
        return failure();
      if (!bestGain || found->best > *bestGain)
        bestGain = found->best;
      if (!(found->best > 0))
        continue;
      if (!chosen || key(chosen->first, chosen->second) < key(*found, digit))
        chosen = {*found, digit};
    }
    if (!chosen) {
      if (trace)
        trace->stopBest = bestGain;
      return plan;
    }
    const auto &[found, digit] = *chosen;
    recordStep(trace, plan, {found.best, digit, found.group}, found.gap);
    plan = add(program, plan, digit, found.group);
  }
}

} // namespace mlir::enzyme::distributed::lns
