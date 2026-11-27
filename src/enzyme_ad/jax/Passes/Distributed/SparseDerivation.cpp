#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MinSum.h"

#include <limits>
#include <set>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// Min-sums with fewer labelings are compared with enumeration under
// DeriverOptions::checkMinSum.
constexpr size_t kMostCheckedLabelings = 50'000;

using Layouts = SmallVector<JointLayout>;

// Whether `price` is below `incumbent` beyond the re-price tolerance.
bool cheaper(double price, double incumbent) {
  return price < incumbent && !pricesAgree(price, incumbent);
}

// Per star of `segment`, its class: how the segment's terms read it, per
// term and tensor position absent, batch, or a role digit (communicating or
// not) of one role dimension. Stars of one class differ to the terms only in
// where in the dimension they sit, so a search need try only the major-most
// and minor-most of each.
std::vector<std::vector<int64_t>>
starClassesOf(const Skeleton &skeleton, const SegmentGraph::Segment &segment) {
  enum Reading : int64_t { Absent, Batch, Role, CommunicatingRole };
  const GeneralPlan &plan = skeleton.plan;
  const GrammarRegistry &registry =
      getGrammarRegistry(plan.mesh.symbol.getContext());
  Holding unheld(plan.digits.extents.size(), std::nullopt);
  std::vector<std::vector<int64_t>> classes(segment.stars.size());
  for (unsigned termIndex : segment.terms) {
    GrammarTermOp term = plan.terms[termIndex];
    const GrammarKindEntry *entry = registry.lookup(term.getKind());
    assert(entry && "a segment's terms are of registered kinds");
    // Digit roles don't depend on the holding, so any assignment serves.
    TermAssignment assignment = assignGeneralTerm(
        plan, term,
        [&](DerivationTensorOp) -> const Holding & { return unheld; });
    TermDigitRoles roles = termDigitRolesOf(*entry, term, assignment);
    const auto &roleDims = plan.digits.roleDims.find(term)->second;
    size_t numInputs = term.getInputs().size();
    for (size_t position = 0; position < roleDims.size(); ++position) {
      bool isOutput = position >= numInputs;
      DerivationTensorOp tensor =
          term.getTensor(isOutput, isOutput ? position - numInputs : position);
      const unsigned *found =
          llvm::find_if(segment.tensors, [&](unsigned candidate) {
            return plan.tensors[candidate] == tensor;
          });
      assert(found != segment.tensors.end() &&
             "a non-relayout term's tensors are in its segment");
      size_t tensorIndex = found - segment.tensors.begin();
      for (auto [star, digits] : llvm::enumerate(segment.stars)) {
        std::vector<int64_t> &signature = classes[star];
        std::optional<PlanDigit> digit = digits[tensorIndex];
        if (!digit) {
          signature.insert(signature.end(), {Absent, 0});
          continue;
        }
        // A digit outside the role dimensions is a batch digit.
        std::pair<int64_t, int64_t> reading{Batch, 0};
        for (auto [dimension, dimensionDigits] :
             llvm::enumerate(roleDims[position])) {
          const PlanDigit *at = llvm::find(dimensionDigits, *digit);
          if (at == dimensionDigits.end())
            continue;
          assert(roles[position][dimension].size() == dimensionDigits.size() &&
                 "a role dimension's assignment digits are its plan digits");
          DigitRole role =
              roles[position][dimension][at - dimensionDigits.begin()];
          reading = {role == DigitRole::Batch  ? Batch
                     : role == DigitRole::Role ? Role
                                               : CommunicatingRole,
                     int64_t(dimension)};
        }
        signature.insert(signature.end(), {reading.first, reading.second});
      }
    }
  }
  return classes;
}

} // namespace

DeriverWork DeriverWork::operator-(const DeriverWork &earlier) const {
  DeriverWork difference;
  difference.plansPriced = plansPriced - earlier.plansPriced;
  difference.termLowerings = termLowerings - earlier.termLowerings;
  difference.relayoutForms = relayoutForms - earlier.relayoutForms;
  difference.relayoutSizes = relayoutSizes - earlier.relayoutSizes;
  difference.tableEntries = tableEntries - earlier.tableEntries;
  difference.minSumCalls = minSumCalls - earlier.minSumCalls;
  difference.guardTrips = guardTrips - earlier.guardTrips;
  difference.fallbacks = fallbacks - earlier.fallbacks;
  difference.exactStops = exactStops - earlier.exactStops;
  difference.estimateViolations =
      estimateViolations - earlier.estimateViolations;
  difference.minSumChecks = minSumChecks - earlier.minSumChecks;
  difference.seedsRefused = seedsRefused - earlier.seedsRefused;
  difference.witnessesUntranslated =
      witnessesUntranslated - earlier.witnessesUntranslated;
  return difference;
}

// A skeleton with what proposing labels for it needs.
struct SkeletonEntry {
  struct StarInfo {
    int64_t extent;
    // Holds a frozen batch digit: never a label.
    bool frozen;
    unsigned starClass;
    // Where its digit sits on the first of the segment's tensors that carries
    // it, in that tensor's natural (major-first) order.
    size_t rank;
    // The lineage classes of its digits (SegmentGraph::lineage).
    SmallVector<PlanDigit> lineage;
  };
  Skeleton skeleton;
  // Per segment, per star.
  SmallVector<SmallVector<StarInfo>> stars;
  // Per boundary position (inputs, then outputs), the plan digit of its
  // tensor at each contract place.
  SmallVector<std::map<std::pair<int64_t, int64_t>, PlanDigit>> planDigitAt;
};

// Skeletons of one unit shape. Entries keep their addresses, which the
// pricer's per-skeleton state is keyed by.
struct SparseDeriver::Shape {
  PhysicalMeshOp mesh;
  std::set<std::string> seeded;
  SmallVector<std::unique_ptr<SkeletonEntry>> skeletons;
  // Mask keys whose frontier witnesses are seeded.
  std::set<std::vector<int64_t>> masksSeeded;
};

namespace {

// The text a seed is deduplicated by.
std::string seedText(ArrayRef<StepChoice> choices) {
  return llvm::join(llvm::map_range(choices,
                                    [](const StepChoice &choice) {
                                      return choice.rule.empty()
                                                 ? std::string("base")
                                                 : choice.rule + ":" +
                                                       std::to_string(
                                                           choice.choice);
                                    }),
                    ",");
}

std::unique_ptr<SkeletonEntry> describeSkeleton(Skeleton skeleton) {
  auto entry = std::make_unique<SkeletonEntry>();
  entry->skeleton = std::move(skeleton);
  const Skeleton &built = entry->skeleton;
  const GeneralPlan &plan = built.plan;
  for (const SegmentGraph::Segment &segment : built.graph.segments) {
    SmallVector<SkeletonEntry::StarInfo> &stars = entry->stars.emplace_back();
    std::map<std::vector<int64_t>, unsigned> classes;
    for (auto [star, signature] :
         llvm::zip_equal(segment.stars, starClassesOf(built, segment))) {
      SkeletonEntry::StarInfo &info = stars.emplace_back();
      info.frozen = false;
      std::optional<PlanDigit> first;
      for (auto [index, digit] : llvm::enumerate(star)) {
        if (!digit)
          continue;
        if (!first) {
          first = digit;
          SmallVector<PlanDigit> order =
              plan.digits.naturalOrder(plan.tensors[segment.tensors[index]]);
          info.rank = llvm::find(order, *digit) - order.begin();
        }
        info.frozen |= llvm::is_contained(built.frozenDigits, digit);
        PlanDigit root = built.graph.lineage[*digit];
        if (!llvm::is_contained(info.lineage, root))
          info.lineage.push_back(root);
      }
      assert(first && "a star has a digit");
      info.extent = plan.digits.extents[*first];
      info.starClass =
          classes.try_emplace(signature, classes.size()).first->second;
    }
  }
  for (const DenseMap<PlanDigit, DigitPlace> &places : built.boundaryPlaces) {
    auto &at = entry->planDigitAt.emplace_back();
    for (auto [digit, place] : places)
      at[{place.dimension, place.digit}] = digit;
  }
  return entry;
}

} // namespace

// One unit at one budget: what ranking, default plans and descend share.
class SparseDeriver::Search {
public:
  Search(SparseDeriver &deriver, const DerivationUnit &unit, Shape &shape,
         const PathBudget &budget)
      : deriver(deriver), unit(unit), shape(shape), budget(budget),
        pricer(*deriver.segmentPricer) {}

  FailureOr<SmallVector<unsigned>> ranked();
  FailureOr<std::optional<Layouts>> defaultLayouts(unsigned skeleton);
  FailureOr<Answer> start(unsigned skeleton, Layouts layouts);
  FailureOr<Answer> descend(Answer current);

private:
  const SkeletonEntry &entryOf(unsigned skeleton) {
    return *shape.skeletons[skeleton];
  }
  bool legalWithoutBudget(const Skeleton &skeleton, unsigned segment,
                          const JointLayout &joint) {
    return pricer.legal(unit, skeleton, segment, joint, PathBudget{});
  }
  bool withinBudget(const Skeleton &skeleton, ArrayRef<JointLayout> layouts) {
    for (auto [segment, joint] : llvm::enumerate(layouts))
      if (pricer.excess(unit, skeleton, segment, joint, budget) > 0)
        return false;
    return true;
  }
  // Whether `star` may hold mask digit `digit`: its extent, and no frozen
  // digit.
  bool fits(const SkeletonEntry::StarInfo &star, size_t digit) const {
    return !star.frozen &&
           star.extent ==
               unit.contract.mesh.digits[unit.maskDigits[digit]].extent;
  }
  // The star of `segment` whose lineage holds the plan digit at mask digit
  // `digit`'s contract cell on boundary `position`, if any.
  std::optional<Star> lineageImage(const SkeletonEntry &entry, unsigned segment,
                                   size_t position, size_t digit);

  Layouts contractProjection(unsigned skeleton);
  FailureOr<std::optional<Layouts>> repair(unsigned skeleton, Layouts layouts);
  SmallVector<std::optional<Star>> labelsOf(const SkeletonEntry &entry,
                                            unsigned segment,
                                            const JointLayout &joint,
                                            size_t digit,
                                            std::optional<size_t> excluded);
  SmallVector<Layouts> domainsOf(unsigned skeleton,
                                 ArrayRef<JointLayout> layouts,
                                 ArrayRef<size_t> digits);
  FailureOr<std::optional<Layouts>> choose(unsigned skeleton,
                                           ArrayRef<Layouts> domains,
                                           ArrayRef<JointLayout> current,
                                           bool allowFallback);
  FailureOr<Answer> solveDigits(Answer incumbent, ArrayRef<size_t> digits);
  FailureOr<PricedPlan> price(unsigned skeleton, ArrayRef<JointLayout> layouts);

  SparseDeriver &deriver;
  const DerivationUnit &unit;
  Shape &shape;
  const PathBudget &budget;
  SegmentPricer &pricer;
  // Plans priced in this search, by skeleton and layouts.
  std::map<std::pair<unsigned, Layouts>, PricedPlan> prices;
  std::map<unsigned, std::optional<Layouts>> defaults;
};

std::optional<Star>
SparseDeriver::Search::lineageImage(const SkeletonEntry &entry,
                                    unsigned segment, size_t position,
                                    size_t digit) {
  std::optional<DigitPlace> place = unit.cells[position][digit];
  if (!place)
    return std::nullopt;
  auto found =
      entry.planDigitAt[position].find({place->dimension, place->digit});
  if (found == entry.planDigitAt[position].end())
    return std::nullopt;
  PlanDigit root = entry.skeleton.graph.lineage[found->second];
  for (auto [star, info] : llvm::enumerate(entry.stars[segment]))
    if (fits(info, digit) && llvm::is_contained(info.lineage, root))
      return Star(star);
  return std::nullopt;
}

// Per segment and mask digit: the star of the input cell's lineage, else the
// output cell's, where the segment has one and the layout stays legal
// whatever the budget; else nothing.
Layouts SparseDeriver::Search::contractProjection(unsigned skeleton) {
  const SkeletonEntry &entry = entryOf(skeleton);
  const Skeleton &built = entry.skeleton;
  Layouts layouts;
  for (unsigned segment = 0; segment < built.graph.segments.size(); ++segment) {
    JointLayout joint(unit.maskDigits.size(), std::nullopt);
    for (size_t digit = 0; digit < unit.maskDigits.size(); ++digit) {
      for (size_t position = 0; position < unit.cells.size(); ++position) {
        std::optional<Star> star =
            lineageImage(entry, segment, position, digit);
        if (!star || llvm::is_contained(joint, star))
          continue;
        JointLayout trial = joint;
        trial[digit] = star;
        if (legalWithoutBudget(built, segment, trial)) {
          joint = std::move(trial);
          break;
        }
      }
    }
    layouts.push_back(std::move(joint));
  }
  return layouts;
}

// Brings each segment within the budget by labelling unlabelled mask digits,
// one at a time, with the legal star that leaves the least excess, then the
// least excess summed over the segment's tensors, then the lower estimate.
// Holding more never adds excess. A step may leave the peak excess unchanged
// when the largest tensor doesn't carry the star; the summed excess then
// prefers a star that shrinks some other over-budget tensor. None when a
// segment runs out of labels while over budget, which is a heuristic's
// verdict: another order of labels might fit.
FailureOr<std::optional<Layouts>>
SparseDeriver::Search::repair(unsigned skeleton, Layouts layouts) {
  const SkeletonEntry &entry = entryOf(skeleton);
  const Skeleton &built = entry.skeleton;
  for (unsigned segment = 0; segment < layouts.size(); ++segment) {
    if (!legalWithoutBudget(built, segment, layouts[segment]))
      return std::optional<Layouts>();
    while (pricer.excess(unit, built, segment, layouts[segment], budget) > 0) {
      const JointLayout &joint = layouts[segment];
      std::optional<std::pair<double, double>> leastExcess;
      SmallVector<JointLayout> least;
      for (size_t digit = 0; digit < joint.size(); ++digit) {
        if (joint[digit])
          continue;
        for (auto [star, info] : llvm::enumerate(entry.stars[segment])) {
          if (!fits(info, digit) || llvm::is_contained(joint, Star(star)))
            continue;
          JointLayout trial = joint;
          trial[digit] = Star(star);
          if (!legalWithoutBudget(built, segment, trial))
            continue;
          std::pair<double, double> excess{
              pricer.excess(unit, built, segment, trial, budget),
              pricer.summedExcess(unit, built, segment, trial, budget)};
          if (leastExcess && excess > *leastExcess)
            continue;
          if (!leastExcess || excess < *leastExcess)
            least.clear();
          leastExcess = excess;
          least.push_back(std::move(trial));
        }
      }
      if (least.empty())
        return std::optional<Layouts>();
      double lowest = kInfinity;
      JointLayout chosen = least.front();
      for (JointLayout &trial : least) {
        Layouts candidate = layouts;
        candidate[segment] = trial;
        FailureOr<double> estimate = pricer.estimate(unit, built, candidate);
        if (failed(estimate))
          return failure();
        if (*estimate < lowest) {
          lowest = *estimate;
          chosen = trial;
        }
      }
      layouts[segment] = std::move(chosen);
    }
  }
  return std::optional<Layouts>(std::move(layouts));
}

SmallVector<std::optional<Star>>
SparseDeriver::Search::labelsOf(const SkeletonEntry &entry, unsigned segment,
                                const JointLayout &joint, size_t digit,
                                std::optional<size_t> excluded) {
  SmallVector<std::optional<Star>> labels{std::nullopt};
  for (size_t position = 0; position < unit.cells.size(); ++position)
    if (std::optional<Star> star =
            lineageImage(entry, segment, position, digit))
      labels.push_back(star);
  labels.push_back(joint[digit]);
  // Per class, the major-most and minor-most star no other digit holds.
  std::map<unsigned,
           std::pair<std::pair<size_t, Star>, std::pair<size_t, Star>>>
      ends;
  for (auto [star, info] : llvm::enumerate(entry.stars[segment])) {
    if (!fits(info, digit))
      continue;
    bool heldElsewhere = false;
    for (auto [other, label] : llvm::enumerate(joint))
      heldElsewhere |= other != digit && other != excluded &&
                       label == std::optional<Star>(star);
    if (heldElsewhere)
      continue;
    std::pair<size_t, Star> ranked{info.rank, Star(star)};
    auto [found, inserted] =
        ends.try_emplace(info.starClass, std::make_pair(ranked, ranked));
    if (!inserted) {
      found->second.first = std::min(found->second.first, ranked);
      found->second.second = std::max(found->second.second, ranked);
    }
  }
  for (auto &[starClass, extremes] : ends) {
    labels.push_back(extremes.first.second);
    labels.push_back(extremes.second.second);
  }
  SmallVector<std::optional<Star>> unique;
  for (std::optional<Star> label : labels)
    if (!llvm::is_contained(unique, label))
      unique.push_back(label);
  return unique;
}

// Per segment, its layout with `digits` (one mask digit, or two) relabelled
// every way labelsOf proposes, keeping those legal whatever the budget (an
// over-budget one stays for the tables' penalty), and the current layout
// when it is legal. A segment with no legal relabelling keeps its layout.
SmallVector<Layouts> SparseDeriver::Search::domainsOf(
    unsigned skeleton, ArrayRef<JointLayout> layouts, ArrayRef<size_t> digits) {
  const SkeletonEntry &entry = entryOf(skeleton);
  SmallVector<Layouts> domains;
  for (auto [segment, joint] : llvm::enumerate(layouts)) {
    Layouts candidates;
    if (digits.size() == 1) {
      for (std::optional<Star> label :
           labelsOf(entry, segment, joint, digits[0], std::nullopt)) {
        candidates.push_back(joint);
        candidates.back()[digits[0]] = label;
      }
    } else {
      auto [first, second] = std::make_pair(digits[0], digits[1]);
      auto firstLabels = labelsOf(entry, segment, joint, first, second);
      auto secondLabels = labelsOf(entry, segment, joint, second, first);
      for (std::optional<Star> a : firstLabels)
        for (std::optional<Star> b : secondLabels) {
          if (a && a == b)
            continue;
          candidates.push_back(joint);
          candidates.back()[first] = a;
          candidates.back()[second] = b;
        }
    }
    Layouts &domain = domains.emplace_back();
    for (JointLayout &candidate : candidates)
      if (legalWithoutBudget(entry.skeleton, segment, candidate))
        domain.push_back(std::move(candidate));
    if (!llvm::is_contained(domain, joint) &&
        (domain.empty() || legalWithoutBudget(entry.skeleton, segment, joint)))
      domain.push_back(joint);
  }
  return domains;
}

// The labels minimizing the estimate tables over `domains`, by min-sum; over
// the table guard, by coordinate descent from `current` when
// `allowFallback`, else none.
FailureOr<std::optional<Layouts>>
SparseDeriver::Search::choose(unsigned skeleton, ArrayRef<Layouts> domains,
                              ArrayRef<JointLayout> current,
                              bool allowFallback) {
  DeriverWork &own = deriver.own;
  FailureOr<MinSumTables> tables =
      pricer.tables(unit, entryOf(skeleton).skeleton, domains, budget);
  if (failed(tables))
    return failure();
  ++own.minSumCalls;
  std::optional<MinSumSolution> solution =
      minSum(tables->unary, tables->pair, deriver.options.maxTable);
  if (!solution) {
    ++own.guardTrips;
    if (!allowFallback)
      return std::optional<Layouts>();
    ++own.fallbacks;
    SmallVector<unsigned> start;
    for (auto [domain, joint] : llvm::zip_equal(domains, current)) {
      auto *found = llvm::find(domain, joint);
      start.push_back(found == domain.end() ? 0 : found - domain.begin());
    }
    solution = coordinateDescent(tables->unary, tables->pair, start);
  } else if (deriver.options.checkMinSum &&
             numLabelings(tables->unary) < kMostCheckedLabelings) {
    ++own.minSumChecks;
    MinSumSolution enumerated = bruteForceMinSum(tables->unary, tables->pair);
    if (!pricesAgree(solution->value, enumerated.value))
      return unit.op->emitError()
             << "min-sum by elimination gives " << solution->value
             << " but enumerating every labeling gives " << enumerated.value;
  }
  Layouts chosen;
  for (auto [domain, label] : llvm::zip_equal(domains, solution->labels))
    chosen.push_back(domain[label]);
  return std::optional<Layouts>(std::move(chosen));
}

FailureOr<PricedPlan>
SparseDeriver::Search::price(unsigned skeleton, ArrayRef<JointLayout> layouts) {
  auto key = std::make_pair(skeleton, Layouts(layouts.begin(), layouts.end()));
  if (auto found = prices.find(key); found != prices.end())
    return found->second;
  FailureOr<PricedPlan> priced =
      pricer.price(unit, entryOf(skeleton).skeleton, layouts, budget,
                   /*withSteps=*/false);
  if (failed(priced))
    return failure();
  if (priced->refused)
    priced->cost = kInfinity;
  prices.emplace(std::move(key), *priced);
  return priced;
}

FailureOr<std::optional<Layouts>>
SparseDeriver::Search::defaultLayouts(unsigned skeleton) {
  if (auto found = defaults.find(skeleton); found != defaults.end())
    return found->second;
  FailureOr<std::optional<Layouts>> repairedOrFailure =
      repair(skeleton, contractProjection(skeleton));
  if (failed(repairedOrFailure))
    return failure();
  std::optional<Layouts> &repaired = *repairedOrFailure;
  if (!repaired)
    return defaults[skeleton] = std::nullopt;

  // Most constrained mask digit first: fewest labels over the segments.
  SmallVector<std::pair<size_t, size_t>> order;
  for (size_t digit = 0; digit < unit.maskDigits.size(); ++digit) {
    size_t labels = 0;
    for (const Layouts &domain : domainsOf(skeleton, *repaired, {digit}))
      labels += domain.size();
    order.push_back({labels, digit});
  }
  llvm::sort(order);
  Layouts placed = *repaired;
  for (auto [labels, digit] : order) {
    FailureOr<std::optional<Layouts>> chosen =
        choose(skeleton, domainsOf(skeleton, placed, {digit}), placed,
               /*allowFallback=*/true);
    if (failed(chosen))
      return failure();
    placed = std::move(**chosen);
  }
  const Skeleton &built = entryOf(skeleton).skeleton;
  bool legal = withinBudget(built, placed);
  for (auto [segment, joint] : llvm::enumerate(placed))
    legal &= legalWithoutBudget(built, segment, joint);
  return defaults[skeleton] = legal ? placed : *repaired;
}

FailureOr<SmallVector<unsigned>> SparseDeriver::Search::ranked() {
  size_t count = shape.skeletons.size();
  SmallVector<std::pair<double, unsigned>> byContract;
  for (unsigned skeleton = 0; skeleton < count; ++skeleton) {
    FailureOr<double> estimate = pricer.estimate(
        unit, entryOf(skeleton).skeleton, contractProjection(skeleton));
    if (failed(estimate))
      return failure();
    byContract.push_back({*estimate, skeleton});
  }
  llvm::stable_sort(byContract,
                    [](auto lhs, auto rhs) { return lhs.first < rhs.first; });
  size_t refined = std::min(count, deriver.options.rankRefine);
  SmallVector<std::pair<double, unsigned>> byDefault;
  for (auto [estimate, skeleton] : ArrayRef(byContract).take_front(refined)) {
    FailureOr<std::optional<Layouts>> layouts = defaultLayouts(skeleton);
    if (failed(layouts))
      return failure();
    double value = kInfinity;
    if (*layouts) {
      FailureOr<double> estimate =
          pricer.estimate(unit, entryOf(skeleton).skeleton, **layouts);
      if (failed(estimate))
        return failure();
      value = *estimate;
    }
    byDefault.push_back({value, skeleton});
  }
  llvm::stable_sort(byDefault,
                    [](auto lhs, auto rhs) { return lhs.first < rhs.first; });
  SmallVector<unsigned> order;
  for (auto [estimate, skeleton] : byDefault)
    order.push_back(skeleton);
  for (auto [estimate, skeleton] : ArrayRef(byContract).drop_front(refined))
    order.push_back(skeleton);
  return order;
}

FailureOr<Answer> SparseDeriver::Search::start(unsigned skeleton,
                                               Layouts layouts) {
  FailureOr<PricedPlan> priced = price(skeleton, layouts);
  if (failed(priced))
    return failure();
  Answer answer;
  answer.plan.choices = entryOf(skeleton).skeleton.choices;
  answer.plan.layouts = std::move(layouts);
  answer.skeleton = skeleton;
  answer.priced = std::move(*priced);
  return answer;
}

// One digit (or pair) re-derived with the rest fixed, pricing lazily: each
// round re-tables the same domains under the grown ledger, so a winner's
// first-time atoms are priced into the next round's tables.
FailureOr<Answer> SparseDeriver::Search::solveDigits(Answer incumbent,
                                                     ArrayRef<size_t> digits) {
  unsigned skeleton = incumbent.skeleton;
  const Skeleton &built = entryOf(skeleton).skeleton;
  SmallVector<Layouts> domains =
      domainsOf(skeleton, incumbent.plan.layouts, digits);
  for (unsigned round = 0; round < deriver.options.repriceRounds; ++round) {
    FailureOr<std::optional<Layouts>> chosen =
        choose(skeleton, domains, incumbent.plan.layouts,
               /*allowFallback=*/digits.size() == 1);
    if (failed(chosen))
      return failure();
    // Under the soft budget an over-budget winner means the domains hold no
    // labels within it.
    if (!*chosen || !withinBudget(built, **chosen) ||
        **chosen == incumbent.plan.layouts)
      break;
    FailureOr<double> estimate = pricer.estimate(unit, built, **chosen);
    if (failed(estimate))
      return failure();
    if (!cheaper(*estimate, incumbent.priced.cost)) {
      ++deriver.own.exactStops;
      break;
    }
    bool known = pricer.allKnown(unit, built, **chosen);
    FailureOr<PricedPlan> priced = price(skeleton, **chosen);
    if (failed(priced))
      return failure();
    if (cheaper(priced->cost, incumbent.priced.cost)) {
      incumbent.plan.layouts = std::move(**chosen);
      incumbent.priced = std::move(*priced);
    }
    if (known)
      break;
  }
  return incumbent;
}

FailureOr<Answer> SparseDeriver::Search::descend(Answer current) {
  for (unsigned sweep = 0; sweep < deriver.options.sweeps; ++sweep) {
    double before = current.priced.cost;
    for (size_t digit = 0; digit < unit.maskDigits.size(); ++digit) {
      FailureOr<Answer> solved = solveDigits(std::move(current), {digit});
      if (failed(solved))
        return failure();
      current = std::move(*solved);
    }
    if (!cheaper(current.priced.cost, before))
      break;
  }
  const TermMesh &mesh = unit.contract.mesh;
  for (size_t first = 0; first < unit.maskDigits.size(); ++first)
    for (size_t second = first + 1; second < unit.maskDigits.size(); ++second) {
      if (mesh.digits[unit.maskDigits[first]].axis !=
          mesh.digits[unit.maskDigits[second]].axis)
        continue;
      FailureOr<Answer> solved =
          solveDigits(std::move(current), {first, second});
      if (failed(solved))
        return failure();
      current = std::move(*solved);
    }
  return current;
}

SparseDeriver::SparseDeriver(KernelCostQuery &query, DeriverOptions options)
    : query(query), options(options),
      atomLedger(std::make_unique<AtomLedger>(query, options.keys)),
      segmentPricer(std::make_unique<SegmentPricer>(query, *atomLedger)) {}

SparseDeriver::~SparseDeriver() = default;

DeriverWork SparseDeriver::work() const {
  DeriverWork work = own;
  work.plansPriced = segmentPricer->stats.plansPriced;
  work.tableEntries = segmentPricer->stats.tableEntries;
  work.estimateViolations = segmentPricer->stats.estimateViolations;
  work.termLowerings = atomLedger->stats.termMisses;
  work.relayoutForms = atomLedger->stats.relayoutFormMisses;
  work.relayoutSizes = atomLedger->stats.relayoutSizeMisses;
  return work;
}

namespace {

// The unit's operator key (the one choosePlan's flat counterparts and
// buildSkeleton derive on).
KeyId operatorKeyOf(const DerivationUnit &unit) {
  FailureOr<TypedDescription> described = describe(unit.op);
  assert(succeeded(described) && "a derivation unit's op is described");
  DerivationCache::Access access =
      getDerivationCache(unit.op->getContext()).use();
  return internKey(access, unit.op, described->description).id;
}

// What a unit's skeletons depend on: its operator key, how the contract cuts
// each boundary tensor's dimensions into digits (refineToPrimeDigits cuts by
// what the contract holds, and a skeleton's boundary places follow the cut),
// its contract mesh, its mask digits and the batch digits its frozen mesh
// digits hold.
std::string shapeTextOf(const DerivationUnit &unit, KeyId key) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "key " << key << " dims";
  for (const auto *tensors : {&unit.contract.inputs, &unit.contract.outputs})
    for (const TensorAssignment &tensor : *tensors) {
      os << " [";
      for (ArrayRef<int64_t> dimension : tensor.dims) {
        os << "(";
        llvm::interleave(dimension, os, " ");
        os << ")";
      }
      os << "]";
    }
  os << " mesh";
  for (const MeshDigit &digit : unit.contract.mesh.digits)
    os << " " << digit.axis << ":" << digit.extent;
  os << " mask";
  for (size_t digit : unit.maskDigits)
    os << " " << digit;
  os << " frozen";
  for (auto [meshDigit, place] : llvm::enumerate(unit.frozen))
    if (place)
      os << " " << meshDigit << "=" << place->position << "."
         << place->place.dimension << "." << place->place.digit;
  return text;
}

// The rule-choice seeds of `key`: every choice of every rule, in the rule's
// own order, with every child at its base step, at most `cap`.
SmallVector<SmallVector<StepChoice>> ruleChoiceSeeds(MLIRContext *context,
                                                     KeyId key, size_t cap) {
  const GrammarRegistry &registry = getGrammarRegistry(context);
  DerivationCache::Access access = getDerivationCache(context).use();
  SmallVector<SmallVector<StepChoice>> seeds;
  std::map<RuleId, unsigned> ordinal;
  for (auto [index, step] : llvm::enumerate(access.expander.steps(key))) {
    if (!step.rule)
      continue;
    unsigned choice = ordinal[*step.rule]++;
    if (seeds.size() == cap)
      break;
    SmallVector<StepChoice> &seed = seeds.emplace_back();
    seed.push_back(StepChoice{registry.getRule(*step.rule).name, choice});
    size_t children =
        access.expander.graph(StepRef{key, unsigned(index)}).occurrences.size();
    seed.append(children, StepChoice{});
  }
  return seeds;
}

// The witness derivations of the frontier strings of the unit's key, refined
// to its contract's digits, that dominate the contract's string (the strings
// choosePlan tries), as steps of `key`. Witnesses without a step-for-step
// counterpart are counted in `untranslated`. Fails, with an error at the
// unit's op, as choosePlan does when the contract can't be read on its key.
FailureOr<SmallVector<SmallVector<StepChoice>>>
frontierSeeds(const DerivationUnit &unit, KeyId key, size_t &untranslated) {
  Operation *op = unit.op;
  FailureOr<TypedDescription> described = describe(op);
  assert(succeeded(described) && "a derivation unit's op is described");
  FailureOr<RefinedAxes> refined =
      refineToContractDigits(described->description, unit.contract);
  assert(succeeded(refined) &&
         "a derivation unit's prime-cut contract refines its operator's axes");
  DerivationCache::Access access = getDerivationCache(op->getContext()).use();
  InternedKey refinedKey = internKey(access, op, refined->description);
  FailureOr<CanonicalString> string =
      contractString(op, refined->description, refinedKey.axisMap,
                     refinedKey.extents, unit.contract);
  if (failed(string))
    return failure();
  FailureOr<ArrayRef<ParetoEntry>> frontier =
      lookupFrontier(access, op, refinedKey.id);
  if (failed(frontier))
    return failure();
  SmallVector<SmallVector<StepChoice>> seeds;
  for (auto [index, entry] : llvm::enumerate(*frontier)) {
    if (!StringDomain::dominates(entry.value, *string))
      continue;
    Derivation witness = access.engine.derivation(refinedKey.id, index);
    SmallVector<StepChoice> choices;
    if (failed(translateDerivation(access.expander, witness, key, choices))) {
      ++untranslated;
      continue;
    }
    seeds.push_back(std::move(choices));
  }
  return seeds;
}

// Mask digit `digit`'s contract cells on boundary positions [first, first +
// count) as one integer, as MaskDigitCell takes a side: per position 0 for
// none or 1 + the place's index (dimension-major), in mixed radix. Two
// digits' integers are equal exactly when they hold the same places.
int64_t packCell(const DerivationUnit &unit, size_t digit, size_t first,
                 size_t count) {
  int64_t numDims = 0, numDigits = 0;
  for (const auto *tensors : {&unit.contract.inputs, &unit.contract.outputs})
    for (const TensorAssignment &tensor : *tensors) {
      numDims = std::max<int64_t>(numDims, tensor.dims.size());
      for (ArrayRef<int64_t> dimension : tensor.dims)
        numDigits = std::max<int64_t>(numDigits, dimension.size());
    }
  int64_t radix = 1 + numDims * numDigits;
  int64_t packed = 0;
  for (size_t position = first; position < first + count; ++position) {
    std::optional<DigitPlace> place = unit.cells[position][digit];
    int64_t code = place ? 1 + place->dimension * numDigits + place->digit : 0;
    assert(packed <= (std::numeric_limits<int64_t>::max() - code) / radix &&
           "a unit's cells pack into 64 bits");
    packed = packed * radix + code;
  }
  return packed;
}

// `layouts`, whose entries follow one unit's mask digits, with the entry of
// mask digit `from[slot]` moved to `to[slot]`.
Layouts remapDigits(ArrayRef<JointLayout> layouts, ArrayRef<size_t> from,
                    ArrayRef<size_t> to) {
  Layouts remapped;
  for (const JointLayout &joint : layouts) {
    JointLayout &mapped = remapped.emplace_back(joint.size(), std::nullopt);
    for (auto [source, target] : llvm::zip_equal(from, to))
      mapped[target] = joint[source];
  }
  return remapped;
}

} // namespace

MaskKey SparseDeriver::maskKeyOf(const DerivationUnit &unit) {
  size_t numInputs = unit.contract.inputs.size();
  size_t numOutputs = unit.contract.outputs.size();
  SmallVector<MaskDigitCell> cells;
  for (auto [index, meshDigit] : llvm::enumerate(unit.maskDigits))
    cells.push_back({meshDigit, packCell(unit, index, 0, numInputs),
                     packCell(unit, index, numInputs, numOutputs)});
  // Frozen batch digits are in the shape text, so the key needs none. Where
  // the ledger keys terms positionally (termKeysApply), two masks the
  // reductions would merge can price apart, so answers are keyed positionally
  // too.
  return maskKey(
      shapeTextOf(unit, operatorKeyOf(unit)), unit.contract.mesh, cells,
      /*batch=*/{}, linkClassesOf(query.getMeshParams(), unit.contract.mesh),
      atomLedger->termKeysCanonical() ? options.keys
                                      : AtomKeyOptions::positional());
}

FailureOr<SparseDeriver::Shape *>
SparseDeriver::shapeOf(const DerivationUnit &unit) {
  KeyId key = operatorKeyOf(unit);
  std::unique_ptr<Shape> &shape = shapes[shapeTextOf(unit, key)];
  MLIRContext *context = unit.op->getContext();
  auto addSeeds = [&](ArrayRef<SmallVector<StepChoice>> seeds) {
    for (ArrayRef<StepChoice> choices : seeds) {
      std::string text = seedText(choices);
      if (shape->seeded.count(text))
        continue;
      // Seeds the segment-plan path refuses (boundary cuts it doesn't
      // implement) are counted in `seedsRefused` and their diagnostics
      // dropped; the other seeds still give plans. A refused seed is tried
      // again when another mask proposes it.
      FailureOr<Skeleton> built = failure();
      {
        ScopedDiagnosticHandler quiet(context,
                                      [](Diagnostic &) { return success(); });
        built = buildSkeleton(unit, shape->mesh, choices);
      }
      if (failed(built)) {
        ++own.seedsRefused;
        continue;
      }
      shape->seeded.insert(std::move(text));
      shape->skeletons.push_back(describeSkeleton(std::move(*built)));
    }
  };
  if (!shape) {
    shape = std::make_unique<Shape>();
    shape->mesh = getAssignmentMesh(unit.op, unit.contract);
    SmallVector<SmallVector<StepChoice>> seeds;
    seeds.emplace_back(1, StepChoice{});
    llvm::append_range(seeds,
                       ruleChoiceSeeds(context, key, options.skeletonCap));
    addSeeds(seeds);
  }
  std::vector<int64_t> mask = maskKeyOf(unit).cells;
  if (!shape->masksSeeded.count(mask)) {
    FailureOr<SmallVector<SmallVector<StepChoice>>> witnesses =
        frontierSeeds(unit, key, own.witnessesUntranslated);
    if (failed(witnesses))
      return failure();
    addSeeds(*witnesses);
    shape->masksSeeded.insert(std::move(mask));
  }
  if (shape->skeletons.empty()) {
    // Every seed shares the unit's boundaries, so the base seed's refusal
    // says why; building it again reports it.
    (void)buildSkeleton(unit, shape->mesh, {StepChoice{}});
    return unit.op->emitError() << "not yet implemented: every skeleton of "
                                   "the unit is refused";
  }
  return shape.get();
}

const Skeleton &SparseDeriver::skeleton(const DerivationUnit &unit,
                                        unsigned index) {
  auto found = shapes.find(shapeTextOf(unit, operatorKeyOf(unit)));
  assert(found != shapes.end() && index < found->second->skeletons.size() &&
         "the unit's shape is seeded");
  return found->second->skeletons[index]->skeleton;
}

FailureOr<SmallVector<unsigned>>
SparseDeriver::ranked(const DerivationUnit &unit, const PathBudget &budget) {
  FailureOr<Shape *> shape = shapeOf(unit);
  if (failed(shape))
    return failure();
  Search search(*this, unit, **shape, budget);
  return search.ranked();
}

FailureOr<std::optional<SegmentPlan>>
SparseDeriver::defaultPlan(const DerivationUnit &unit, unsigned skeleton,
                           const PathBudget &budget) {
  FailureOr<Shape *> shape = shapeOf(unit);
  if (failed(shape))
    return failure();
  Search search(*this, unit, **shape, budget);
  FailureOr<std::optional<Layouts>> layouts = search.defaultLayouts(skeleton);
  if (failed(layouts))
    return failure();
  if (!*layouts)
    return std::optional<SegmentPlan>();
  return std::optional<SegmentPlan>(SegmentPlan{
      (*shape)->skeletons[skeleton]->skeleton.choices, std::move(**layouts)});
}

FailureOr<Answer> SparseDeriver::descend(const DerivationUnit &unit,
                                         Answer start,
                                         const PathBudget &budget) {
  FailureOr<Shape *> shape = shapeOf(unit);
  if (failed(shape))
    return failure();
  Search search(*this, unit, **shape, budget);
  return search.descend(std::move(start));
}

FailureOr<std::optional<Answer>>
SparseDeriver::firstAnswer(const DerivationUnit &unit, const PathBudget &budget,
                           FirstAnswerTrace *trace) {
  MaskKey key = maskKeyOf(unit);
  SmallVector<size_t> digits =
      llvm::to_vector(llvm::seq<size_t>(0, unit.maskDigits.size()));
  auto memoKey = std::make_tuple(key, budget.maxBytes, budget.maxReplicated);
  if (auto found = answers.find(memoKey); found != answers.end()) {
    if (trace)
      trace->memoized = true;
    if (!found->second)
      return std::optional<Answer>();
    Answer answer = *found->second;
    answer.plan.layouts = remapDigits(answer.plan.layouts, digits, key.slotOf);
    return std::optional<Answer>(std::move(answer));
  }

  FailureOr<Shape *> shape = shapeOf(unit);
  if (failed(shape))
    return failure();
  Search search(*this, unit, **shape, budget);
  FailureOr<SmallVector<unsigned>> order = search.ranked();
  if (failed(order))
    return failure();
  if (trace)
    trace->ranked = *order;
  std::optional<Answer> best;
  // The first ranked skeletons that have a default plan within the budget;
  // those without one are passed over (and traced).
  size_t descended = 0;
  for (unsigned skeleton : *order) {
    if (descended == options.firstSkeletons)
      break;
    FirstAnswerTrace::Tried tried{skeleton, std::nullopt, std::nullopt};
    FailureOr<std::optional<Layouts>> layouts = search.defaultLayouts(skeleton);
    if (failed(layouts))
      return failure();
    if (*layouts) {
      FailureOr<Answer> start = search.start(skeleton, std::move(**layouts));
      if (failed(start))
        return failure();
      tried.defaultPrice = start->priced.cost;
      FailureOr<Answer> answer = search.descend(std::move(*start));
      if (failed(answer))
        return failure();
      ++descended;
      tried.descendedPrice = answer->priced.cost;
      if (!best || cheaper(answer->priced.cost, best->priced.cost))
        best = std::move(*answer);
    }
    if (trace)
      trace->tried.push_back(tried);
  }
  if (best && std::isinf(best->priced.cost))
    best.reset();

  std::optional<Answer> canonical = best;
  if (canonical)
    canonical->plan.layouts =
        remapDigits(canonical->plan.layouts, key.slotOf, digits);
  answers.emplace(std::move(memoKey), std::move(canonical));
  return best;
}

} // namespace mlir::enzyme::distributed::lns
