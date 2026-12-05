#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlanPlacement.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MinSum.h"

#include <limits>
#include <random>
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
  difference.contractsUnkeyed = contractsUnkeyed - earlier.contractsUnkeyed;
  difference.movesRefused = movesRefused - earlier.movesRefused;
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
  // Whether this is a seed. Only seeds are ranked; other skeletons come from
  // moves.
  bool seed;
  // The skeletons one move away, once asked for (SparseDeriver::movesOf).
  std::optional<SmallVector<unsigned>> moves;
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
  // Per derivation built (seedText), its skeleton's index.
  std::map<std::string, unsigned> built;
  SmallVector<std::unique_ptr<SkeletonEntry>> skeletons;
  // The seeds in the order they became seeds. Ranking breaks ties in this
  // order, so a move skeleton later proposed as a seed ranks as if it had
  // been built as one.
  SmallVector<unsigned> seeds;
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

std::unique_ptr<SkeletonEntry> describeSkeleton(Skeleton skeleton, bool seed) {
  auto entry = std::make_unique<SkeletonEntry>();
  entry->skeleton = std::move(skeleton);
  entry->seed = seed;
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

  // The shape's seeds in rank order.
  FailureOr<SmallVector<unsigned>> ranked();
  FailureOr<std::optional<Layouts>> defaultLayouts(unsigned skeleton);
  // `layouts` priced as an answer; inf when refused.
  FailureOr<Answer> start(unsigned skeleton, Layouts layouts);
  FailureOr<Answer> descend(Answer current, unsigned sweeps);
  // The skeleton's default plan, priced and descended; none when it has no
  // default plan.
  FailureOr<std::optional<Answer>> startFromDefault(unsigned skeleton,
                                                    unsigned sweeps);
  FailureOr<Answer> solveDigits(Answer incumbent, ArrayRef<size_t> digits);
  // `layouts`, a plan of another mask of the unit's shape, priced here and
  // re-solved one mask digit at a time at `pivots`; none when it is illegal
  // here.
  FailureOr<std::optional<Answer>>
  transplant(unsigned skeleton, Layouts layouts, ArrayRef<size_t> pivots);
  // A legal plan of the skeleton drawn at random, none when a segment finds
  // none in `kRandomTries` draws.
  std::optional<Layouts> randomLayouts(unsigned skeleton, std::mt19937_64 &rng);
  // Whether every segment of `layouts` is legal within the budget.
  bool legal(unsigned skeleton, ArrayRef<JointLayout> layouts);
  FailureOr<double> estimate(unsigned skeleton, ArrayRef<JointLayout> layouts) {
    return pricer.estimate(unit, entryOf(skeleton).skeleton, layouts);
  }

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
      pricer.price(unit, entryOf(skeleton).skeleton, layouts, budget);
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
  SmallVector<std::pair<double, unsigned>> byContract;
  for (unsigned skeleton : shape.seeds) {
    FailureOr<double> estimate = pricer.estimate(
        unit, entryOf(skeleton).skeleton, contractProjection(skeleton));
    if (failed(estimate))
      return failure();
    byContract.push_back({*estimate, skeleton});
  }
  llvm::stable_sort(byContract,
                    [](auto lhs, auto rhs) { return lhs.first < rhs.first; });
  size_t refined = std::min(byContract.size(), deriver.options.rankRefine);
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

FailureOr<Answer> SparseDeriver::Search::descend(Answer current,
                                                 unsigned sweeps) {
  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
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

FailureOr<std::optional<Answer>>
SparseDeriver::Search::startFromDefault(unsigned skeleton, unsigned sweeps) {
  FailureOr<std::optional<Layouts>> layouts = defaultLayouts(skeleton);
  if (failed(layouts))
    return failure();
  if (!*layouts)
    return std::optional<Answer>();
  FailureOr<Answer> started = start(skeleton, std::move(**layouts));
  if (failed(started))
    return failure();
  FailureOr<Answer> descended = descend(std::move(*started), sweeps);
  if (failed(descended))
    return failure();
  return std::optional<Answer>(std::move(*descended));
}

bool SparseDeriver::Search::legal(unsigned skeleton,
                                  ArrayRef<JointLayout> layouts) {
  const Skeleton &built = entryOf(skeleton).skeleton;
  for (auto [segment, joint] : llvm::enumerate(layouts))
    if (!pricer.legal(unit, built, segment, joint, budget))
      return false;
  return true;
}

FailureOr<std::optional<Answer>>
SparseDeriver::Search::transplant(unsigned skeleton, Layouts layouts,
                                  ArrayRef<size_t> pivots) {
  if (!legal(skeleton, layouts))
    return std::optional<Answer>();
  FailureOr<Answer> current = start(skeleton, std::move(layouts));
  if (failed(current))
    return failure();
  for (size_t digit : pivots) {
    current = solveDigits(std::move(*current), {digit});
    if (failed(current))
      return failure();
  }
  return std::optional<Answer>(std::move(*current));
}

// Each segment draws joint layouts until one is legal within the budget, at
// most kRandomTries times. A draw labels each mask digit, with even odds, by
// a random star that fits it and isn't yet in the layout; the other digits
// stay unlabelled.
std::optional<Layouts>
SparseDeriver::Search::randomLayouts(unsigned skeleton, std::mt19937_64 &rng) {
  constexpr unsigned kRandomTries = 100;
  const SkeletonEntry &entry = entryOf(skeleton);
  Layouts layouts;
  for (unsigned segment = 0; segment < entry.stars.size(); ++segment) {
    std::optional<JointLayout> found;
    for (unsigned attempt = 0; attempt < kRandomTries && !found; ++attempt) {
      JointLayout joint(unit.maskDigits.size(), std::nullopt);
      for (size_t digit = 0; digit < joint.size(); ++digit) {
        SmallVector<Star> options;
        for (auto [star, info] : llvm::enumerate(entry.stars[segment]))
          if (fits(info, digit) && !llvm::is_contained(joint, Star(star)))
            options.push_back(star);
        if (options.empty() || rng() % 2 == 0)
          continue;
        joint[digit] = options[rng() % options.size()];
      }
      if (pricer.legal(unit, entry.skeleton, segment, joint, budget))
        found = std::move(joint);
    }
    if (!found)
      return std::nullopt;
    layouts.push_back(std::move(*found));
  }
  return layouts;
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

// The unit's operator key (the one buildSkeleton derives on).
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

// The rule-choice seeds of `key`: every choice of every rule that `key`
// keeps when decimated as a root at `threshold`, in the rule's own order,
// with every child at its base step, at most `cap`. Only the seeds are
// decimated: a skeleton's moves (derivationMoves) still range over every
// choice of `key`, which stays at stride 1.
SmallVector<SmallVector<StepChoice>> ruleChoiceSeeds(MLIRContext *context,
                                                     KeyId key,
                                                     unsigned threshold,
                                                     size_t cap) {
  const GrammarRegistry &registry = getGrammarRegistry(context);
  DerivationCache::Access access = getDerivationCache(context).use();
  KeyId decimated = access.expander.decimate(key, threshold);
  SmallVector<SmallVector<StepChoice>> seeds;
  for (auto [index, step] : llvm::enumerate(access.expander.steps(decimated))) {
    if (!step.rule)
      continue;
    if (seeds.size() == cap)
      break;
    SmallVector<StepChoice> &seed = seeds.emplace_back();
    seed.push_back(StepChoice{registry.getRule(*step.rule).name, step.ordinal});
    size_t children = access.expander.graph(StepRef{decimated, unsigned(index)})
                          .occurrences.size();
    seed.append(children, StepChoice{});
  }
  return seeds;
}

// The witness derivations of the frontier strings of the unit's key, refined
// to its contract's digits, that dominate the contract's string (the strings
// choosePlan tries), as steps of `key`. Witnesses without a step-for-step
// counterpart are counted in `work.witnessesUntranslated`.
//
// A contract that can't be read on a key of its own has none, and is counted
// in `work.contractsUnkeyed`: one whose boundaries cut an axis in different
// orders (3*2 against 2*3) refines no key, and one that holds an axis by
// different mesh digits on different boundaries has no string on it. The unit
// is then derived from its rule seeds alone. Fails, with an error at the
// unit's op, when the contract's digits refine its axes but don't line up
// with them, or when the key's frontier can't be looked up.
FailureOr<SmallVector<SmallVector<StepChoice>>>
frontierSeeds(const DerivationUnit &unit, KeyId key, DeriverWork &work) {
  Operation *op = unit.op;
  FailureOr<TypedDescription> described = describe(op);
  assert(succeeded(described) && "a derivation unit's op is described");
  FailureOr<RefinedAxes> refined =
      refineToContractDigits(described->description, unit.contract);
  if (failed(refined)) {
    ++work.contractsUnkeyed;
    return SmallVector<SmallVector<StepChoice>>{};
  }
  // Digits that refine the axes line up with them, so a failure here is a
  // fault and keeps its error; past it, contractString fails only for an axis
  // held by different mesh digits.
  if (failed(alignContractAxes(op, refined->description, unit.contract)))
    return failure();
  DerivationCache::Access access = getDerivationCache(op->getContext()).use();
  InternedKey refinedKey = internRootKey(access, op, refined->description);
  FailureOr<CanonicalString> string = failure();
  {
    ScopedDiagnosticHandler quiet(op->getContext(),
                                  [](Diagnostic &) { return success(); });
    string = contractString(op, refined->description, refinedKey.axisMap,
                            refinedKey.extents, unit.contract);
  }
  if (failed(string)) {
    ++work.contractsUnkeyed;
    return SmallVector<SmallVector<StepChoice>>{};
  }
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
      ++work.witnessesUntranslated;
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
  // Frozen batch digits are in the shape text, so the key needs none.
  return maskKey(
      shapeTextOf(unit, operatorKeyOf(unit)), unit.contract.mesh, cells,
      linkClassesOf(query.getMeshParams(), unit.contract.mesh), options.keys);
}

std::optional<unsigned> SparseDeriver::addSkeleton(Shape &shape,
                                                   const DerivationUnit &unit,
                                                   ArrayRef<StepChoice> choices,
                                                   bool seed) {
  std::string text = seedText(choices);
  if (auto found = shape.built.find(text); found != shape.built.end()) {
    // A move that is also a seed is ranked from now on.
    SkeletonEntry &entry = *shape.skeletons[found->second];
    if (seed && !entry.seed) {
      entry.seed = true;
      shape.seeds.push_back(found->second);
    }
    return found->second;
  }
  // A refused derivation (a boundary cut the segment-plan path doesn't
  // implement) isn't recorded, so it is tried again when proposed again.
  FailureOr<Skeleton> built = failure();
  {
    ScopedDiagnosticHandler quiet(unit.op->getContext(),
                                  [](Diagnostic &) { return success(); });
    built = buildSkeleton(unit, shape.mesh, choices);
  }
  if (failed(built))
    return std::nullopt;
  unsigned index = shape.skeletons.size();
  shape.built.emplace(std::move(text), index);
  shape.skeletons.push_back(describeSkeleton(std::move(*built), seed));
  if (seed)
    shape.seeds.push_back(index);
  return index;
}

FailureOr<SparseDeriver::Shape *>
SparseDeriver::shapeOf(const DerivationUnit &unit) {
  KeyId key = operatorKeyOf(unit);
  std::unique_ptr<Shape> &shape = shapes[shapeTextOf(unit, key)];
  MLIRContext *context = unit.op->getContext();
  // Seeds the segment-plan path refuses are counted in `seedsRefused`; the
  // other seeds still give plans.
  auto addSeeds = [&](ArrayRef<SmallVector<StepChoice>> seeds) {
    for (ArrayRef<StepChoice> choices : seeds)
      if (!addSkeleton(*shape, unit, choices, /*seed=*/true))
        ++own.seedsRefused;
  };
  if (!shape) {
    shape = std::make_unique<Shape>();
    shape->mesh = getAssignmentMesh(unit.op, unit.contract);
    SmallVector<SmallVector<StepChoice>> seeds;
    seeds.emplace_back(1, StepChoice{});
    llvm::append_range(seeds, ruleChoiceSeeds(context, key,
                                              getDecimationThreshold(unit.op),
                                              options.skeletonCap));
    addSeeds(seeds);
  }
  std::vector<int64_t> mask = maskKeyOf(unit).cells;
  if (!shape->masksSeeded.count(mask)) {
    FailureOr<SmallVector<SmallVector<StepChoice>>> witnesses =
        frontierSeeds(unit, key, own);
    if (failed(witnesses))
      return failure();
    addSeeds(*witnesses);
    shape->masksSeeded.insert(std::move(mask));
  }
  if (shape->skeletons.empty()) {
    // Every seed is refused, the base seed among them; building it again
    // reports its refusal as the unit's.
    (void)buildSkeleton(unit, shape->mesh, {StepChoice{}});
    return unit.op->emitError() << "not yet implemented: every skeleton of "
                                   "the unit is refused";
  }
  return shape.get();
}

std::optional<std::string> SparseDeriver::refusal(const DerivationUnit &unit) {
  // Only a shape seeded for the unit's mask has had every seed tried; a
  // failure before that (frontierSeeds) is a fault, not a refusal.
  auto found = shapes.find(shapeTextOf(unit, operatorKeyOf(unit)));
  if (found == shapes.end() || !found->second ||
      !found->second->masksSeeded.count(maskKeyOf(unit).cells) ||
      !found->second->skeletons.empty())
    return std::nullopt;
  // Every seed is refused, the base seed among them; its failure is reported
  // as the unit's.
  bool unexpressible = false;
  std::string reason;
  {
    ScopedDiagnosticHandler capture(unit.op->getContext(),
                                    [&](Diagnostic &diagnostic) {
                                      if (reason.empty())
                                        reason = diagnostic.str();
                                      return success();
                                    });
    (void)buildSkeleton(unit, found->second->mesh, {StepChoice{}}, {},
                        &unexpressible);
  }
  if (!unexpressible)
    return std::nullopt;
  return reason;
}

namespace {

bool isBaseStep(BottomUpExpander &expander, const Derivation &derivation) {
  return expander.step(derivation.step).isBase();
}

// Rule step `step` with every child at its base step.
Derivation withBaseChildren(BottomUpExpander &expander, StepRef step) {
  Derivation derivation{step, {}};
  for (const StepGraph::Occurrence &occurrence :
       expander.graph(step).occurrences)
    derivation.children.push_back(getBaseDerivation(occurrence.key));
  return derivation;
}

// Per occurrence of rule step `step`, the lowest occurrence of its tie
// class (itself when untied).
SmallVector<unsigned> tieRepresentatives(BottomUpExpander &expander,
                                         StepRef step) {
  SmallVector<unsigned> representative = llvm::to_vector(
      llvm::seq<unsigned>(0, expander.graph(step).occurrences.size()));
  for (ArrayRef<unsigned> tieClass : getStepTies(expander, step)) {
    unsigned lowest = *llvm::min_element(tieClass);
    for (unsigned occurrence : tieClass)
      representative[occurrence] = lowest;
  }
  return representative;
}

// Every one-step edit of `derivation`:
// - a base step becomes a rule step of its key with base children;
// - a rule step whose children are all base becomes the base step;
// - a rule step becomes another rule step of its key, keeping each child
//   whose occurrence at the same position has the same key, the others base.
// The occurrences of a tie class are edited together, since buildSkeleton
// needs tied occurrences to have equal derivations.
std::vector<Derivation> derivationMoves(BottomUpExpander &expander,
                                        const Derivation &derivation) {
  KeyId key = derivation.step.key;
  size_t numSteps = expander.steps(key).size();
  std::vector<Derivation> moves;
  if (isBaseStep(expander, derivation)) {
    // A key's first step is its base step.
    for (unsigned index = 1; index < numSteps; ++index)
      moves.push_back(withBaseChildren(expander, StepRef{key, index}));
    return moves;
  }
  if (llvm::all_of(derivation.children, [&](const Derivation &child) {
        return isBaseStep(expander, child);
      }))
    moves.push_back(getBaseDerivation(key));
  SmallVector<KeyId> childKeys = llvm::map_to_vector(
      expander.graph(derivation.step).occurrences,
      [](const StepGraph::Occurrence &occurrence) { return occurrence.key; });
  for (unsigned index = 1; index < numSteps; ++index) {
    if (index == derivation.step.index)
      continue;
    StepRef other{key, index};
    Derivation changed = withBaseChildren(expander, other);
    for (size_t position = 0; position < changed.children.size(); ++position)
      if (position < childKeys.size() &&
          childKeys[position] == changed.children[position].step.key)
        changed.children[position] = derivation.children[position];
    for (auto [position, representative] :
         llvm::enumerate(tieRepresentatives(expander, other)))
      changed.children[position] = changed.children[representative];
    moves.push_back(std::move(changed));
  }
  SmallVector<unsigned> representatives =
      tieRepresentatives(expander, derivation.step);
  for (auto [position, child] : llvm::enumerate(derivation.children)) {
    if (representatives[position] != position)
      continue;
    for (Derivation &edited : derivationMoves(expander, child)) {
      Derivation copy = derivation;
      for (auto [other, representative] : llvm::enumerate(representatives))
        if (representative == position)
          copy.children[other] = edited;
      moves.push_back(std::move(copy));
    }
  }
  return moves;
}

} // namespace

ArrayRef<unsigned> SparseDeriver::movesOf(Shape &shape,
                                          const DerivationUnit &unit,
                                          unsigned skeleton) {
  SkeletonEntry &entry = *shape.skeletons[skeleton];
  if (entry.moves)
    return *entry.moves;
  KeyId key = operatorKeyOf(unit);
  SmallVector<SmallVector<StepChoice>> spelled;
  {
    DerivationCache::Access access =
        getDerivationCache(unit.op->getContext()).use();
    FailureOr<Derivation> derivation = buildDerivation(
        access.expander, key, entry.skeleton.choices, unit.op->getLoc());
    assert(succeeded(derivation) && "a skeleton's choices spell a derivation");
    for (const Derivation &move :
         derivationMoves(access.expander, *derivation)) {
      SmallVector<StepChoice> &choices = spelled.emplace_back();
      LogicalResult translated =
          translateDerivation(access.expander, move, key, choices);
      assert(succeeded(translated) &&
             "a derivation of the key is spelled in its own steps");
      (void)translated;
    }
  }
  SmallVector<unsigned> moves;
  for (ArrayRef<StepChoice> choices : spelled) {
    std::optional<unsigned> index =
        addSkeleton(shape, unit, choices, /*seed=*/false);
    if (!index)
      ++own.movesRefused;
    else if (*index != skeleton && !llvm::is_contained(moves, *index))
      moves.push_back(*index);
  }
  entry.moves = std::move(moves);
  return *entry.moves;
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
  return search.descend(std::move(start), options.sweeps);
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
      FailureOr<Answer> answer =
          search.descend(std::move(*start), options.sweeps);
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

StringRef sourceName(Answer::Source source) {
  switch (source) {
  case Answer::Source::First:
    return "first";
  case Answer::Source::Skeleton:
    return "skeleton";
  case Answer::Source::Neighbour:
    return "neighbour";
  case Answer::Source::Move:
    return "move";
  case Answer::Source::Library:
    return "library";
  case Answer::Source::Offer:
    return "offer";
  case Answer::Source::Random:
    return "random";
  }
  llvm_unreachable("every source is named");
}

EpochOptions heavyEpochOptions() {
  EpochOptions options;
  options.everySkeleton = true;
  options.sweeps = 4;
  options.randomStarts = 5;
  options.library = 0;
  return options;
}

namespace {

// Per slot of a unit's mask key, its mask digit's cells on the inputs and on
// the outputs (packCell). Two units of one shape compare slot by slot.
using SlotCells = SmallVector<std::pair<int64_t, int64_t>>;

SlotCells slotCellsOf(const DerivationUnit &unit, const MaskKey &key) {
  size_t numInputs = unit.contract.inputs.size();
  size_t numOutputs = unit.contract.outputs.size();
  SlotCells cells;
  for (size_t digit : key.slotOf)
    cells.push_back({packCell(unit, digit, 0, numInputs),
                     packCell(unit, digit, numInputs, numOutputs)});
  return cells;
}

// The slots whose cells differ.
SmallVector<size_t> differingSlots(const SlotCells &first,
                                   const SlotCells &second) {
  SmallVector<size_t> slots;
  for (auto [slot, cells] : llvm::enumerate(llvm::zip_equal(first, second)))
    if (std::get<0>(cells) != std::get<1>(cells))
      slots.push_back(slot);
  return slots;
}

// Layouts in a unit's mask digit order, from layouts in its key's slots, and
// back.
Layouts fromSlots(ArrayRef<JointLayout> layouts, const MaskKey &key) {
  return remapDigits(layouts,
                     llvm::to_vector(llvm::seq<size_t>(0, key.slotOf.size())),
                     key.slotOf);
}
Layouts toSlots(ArrayRef<JointLayout> layouts, const MaskKey &key) {
  return remapDigits(layouts, key.slotOf,
                     llvm::to_vector(llvm::seq<size_t>(0, key.slotOf.size())));
}

const MaskKey &maskOf(const ArchiveKey &key) { return std::get<0>(key); }

} // namespace

ArchiveKey SparseArchive::keyOf(const DerivationUnit &unit,
                                const PathBudget &budget) {
  MaskKey mask = deriver.maskKeyOf(unit);
  cellsOf.try_emplace(mask, slotCellsOf(unit, mask));
  return {std::move(mask), budget.maxBytes, budget.maxReplicated};
}

SegmentPlan SparseArchive::planFor(const DerivationUnit &unit,
                                   const ArchiveEntry &entry) {
  return SegmentPlan{entry.plan.choices,
                     fromSlots(entry.plan.layouts, deriver.maskKeyOf(unit))};
}

FailureOr<const ArchiveEntry *>
SparseArchive::answer(const DerivationUnit &unit, const PathBudget &budget) {
  ArchiveKey key = keyOf(unit, budget);
  if (auto found = live.find(key); found != live.end())
    return found->second ? &*found->second : nullptr;
  FirstAnswerTrace trace;
  FailureOr<std::optional<Answer>> first =
      deriver.firstAnswer(unit, budget, &trace);
  if (failed(first))
    return failure();
  std::set<unsigned> &tried = started[key];
  for (const FirstAnswerTrace::Tried &skeleton : trace.tried)
    if (skeleton.defaultPrice)
      tried.insert(skeleton.skeleton);
  std::optional<ArchiveEntry> &stored = live[key];
  if (*first) {
    // A memoized first answer leaves the trace empty, so its own skeleton is
    // recorded as started here.
    tried.insert((*first)->skeleton);
    const Answer &found = **first;
    stored = ArchiveEntry{SegmentPlan{found.plan.choices,
                                      toSlots(found.plan.layouts, maskOf(key))},
                          found.skeleton,
                          found.priced.cost,
                          found.priced.peakBytes,
                          found.priced.peakReplication,
                          Answer::Source::First,
                          /*epoch=*/0};
  }
  return stored ? &*stored : nullptr;
}

void SparseArchive::freeze() { frozen = live; }

std::map<ArchiveKey, const ArchiveEntry *> SparseArchive::entries() const {
  std::map<ArchiveKey, const ArchiveEntry *> all;
  for (const auto &[key, entry] : live)
    all.emplace(key, entry ? &*entry : nullptr);
  return all;
}

// One epoch over its listed units, each improved in turn (see SparseArchive).
class SparseArchive::Epoch {
public:
  struct Listed {
    const DerivationUnit *unit;
    PathBudget budget;
    ArchiveKey key;
    SlotCells cells;
  };

  Epoch(SparseArchive &archive, const EpochOptions &options, EpochTrace *trace)
      : archive(archive), deriver(archive.deriver), options(options),
        trace(trace), rng(options.seed) {}

  SmallVector<Listed, 0> listed;
  // Per key, the cheapest price passed to keepIfCheaper; kept under a trace.
  std::map<ArchiveKey, double> cheapestOffered;

  // Improves listed unit `index`, then offers its best plan to the listed
  // units one cell away.
  LogicalResult improve(size_t index);

private:
  // `candidate` from `source`, priced (inf when refused), kept as `best` when
  // cheaper.
  void consider(std::optional<Answer> candidate, Answer::Source source);
  // Writes `answer`, a plan of `to` in its mask digit order, as `to`'s entry
  // when cheaper than it. The guard is needed: a unit's own best starts from
  // the snapshot, so it can be dearer than an offer kept earlier in the
  // epoch, and an offer is priced without a re-solve, so it can be dearer
  // than its target's entry.
  bool keepIfCheaper(const Listed &to, const Answer &answer);
  // A snapshot entry as seen from the unit being improved.
  struct Archived {
    const ArchiveKey *key;
    const ArchiveEntry *entry;
    // The entry's plan in the unit's mask digit order.
    Layouts layouts;
    // The unit's mask digits whose cells differ from the entry's key.
    SmallVector<size_t> pivots;
  };
  // The snapshot entries of the unit's shape other than its own.
  SmallVector<Archived, 0> archivedOfShape(const Listed &unit);
  LogicalResult tryTransplant(SparseDeriver::Search &search,
                              const Archived &archived, Answer::Source source);
  LogicalResult offer(const Listed &from, const Answer &best);

  SparseArchive &archive;
  SparseDeriver &deriver;
  const EpochOptions &options;
  EpochTrace *trace;
  std::mt19937_64 rng;
  // The unit being improved.
  std::optional<Answer> best;
  EpochTrace::Unit record;
  // The snapshot entries whose transplant the unit discarded.
  std::set<const ArchiveKey *> discarded;
};

void SparseArchive::Epoch::consider(std::optional<Answer> candidate,
                                    Answer::Source source) {
  ++record.candidates[size_t(source)];
  if (!candidate || std::isinf(candidate->priced.cost))
    return;
  if (best && !cheaper(candidate->priced.cost, best->priced.cost))
    return;
  ++record.improved[size_t(source)];
  candidate->source = source;
  best = std::move(candidate);
}

bool SparseArchive::Epoch::keepIfCheaper(const Listed &to,
                                         const Answer &answer) {
  if (trace) {
    auto [cheapest, inserted] =
        cheapestOffered.try_emplace(to.key, answer.priced.cost);
    if (!inserted)
      cheapest->second = std::min(cheapest->second, answer.priced.cost);
  }
  std::optional<ArchiveEntry> &stored = archive.live[to.key];
  if (stored && !cheaper(answer.priced.cost, stored->cost))
    return false;
  stored =
      ArchiveEntry{SegmentPlan{answer.plan.choices,
                               toSlots(answer.plan.layouts, maskOf(to.key))},
                   answer.skeleton,
                   answer.priced.cost,
                   answer.priced.peakBytes,
                   answer.priced.peakReplication,
                   answer.source,
                   archive.epochCount};
  return true;
}

SmallVector<SparseArchive::Epoch::Archived, 0>
SparseArchive::Epoch::archivedOfShape(const Listed &unit) {
  const MaskKey &mask = maskOf(unit.key);
  SmallVector<Archived, 0> archived;
  for (const auto &[key, entry] : archive.frozen) {
    // MaskKey's ordering ignores slotOf, which differs between units of one
    // key, so keys are compared by ordering alone.
    bool own = !(key < unit.key) && !(unit.key < key);
    if (!entry || own || maskOf(key).operatorShape != mask.operatorShape)
      continue;
    const SlotCells &cells = archive.cellsOf.at(maskOf(key));
    SmallVector<size_t> pivots;
    for (size_t slot : differingSlots(unit.cells, cells))
      pivots.push_back(mask.slotOf[slot]);
    archived.push_back(
        {&key, &*entry, fromSlots(entry->plan.layouts, mask), pivots});
  }
  return archived;
}

LogicalResult SparseArchive::Epoch::tryTransplant(SparseDeriver::Search &search,
                                                  const Archived &archived,
                                                  Answer::Source source) {
  if (trace)
    record.reads.push_back({source, *archived.key, archived.entry->plan});
  FailureOr<std::optional<Answer>> transplanted = search.transplant(
      archived.entry->skeleton, archived.layouts, archived.pivots);
  if (failed(transplanted))
    return failure();
  if (!*transplanted) {
    discarded.insert(archived.key);
    return success();
  }
  consider(std::move(*transplanted), source);
  return success();
}

LogicalResult SparseArchive::Epoch::improve(size_t index) {
  const Listed &unit = listed[index];
  DeriverWork before = deriver.work();
  record = EpochTrace::Unit();
  best.reset();
  discarded.clear();
  FailureOr<SparseDeriver::Shape *> shape = deriver.shapeOf(*unit.unit);
  if (failed(shape))
    return failure();
  SparseDeriver::Search search(deriver, *unit.unit, **shape, unit.budget);
  std::set<unsigned> &started = archive.started[unit.key];

  // Start from the snapshot's entry, else from the first answer, never from
  // an entry this epoch wrote.
  if (auto frozen = archive.frozen.find(unit.key);
      frozen != archive.frozen.end()) {
    if (const std::optional<ArchiveEntry> &entry = frozen->second) {
      best =
          Answer{SegmentPlan{entry->plan.choices,
                             fromSlots(entry->plan.layouts, maskOf(unit.key))},
                 entry->skeleton, PricedPlan{}, entry->source};
      best->priced.cost = entry->cost;
      best->priced.peakBytes = entry->peakBytes;
      best->priced.peakReplication = entry->peakReplication;
    }
  } else {
    FailureOr<std::optional<Answer>> first =
        deriver.firstAnswer(*unit.unit, unit.budget);
    if (failed(first))
      return failure();
    best = std::move(*first);
  }

  // Skeletons: the first `skeletons` ranked seeds not yet started that have
  // a default plan, or every seed under everySkeleton. Each seed visited
  // also gets `randomStarts` random starts.
  FailureOr<SmallVector<unsigned>> ranked = search.ranked();
  if (failed(ranked))
    return failure();
  size_t startedHere = 0;
  for (unsigned skeleton : *ranked) {
    if (!options.everySkeleton && startedHere == options.skeletons)
      break;
    if (!options.everySkeleton && started.count(skeleton))
      continue;
    FailureOr<std::optional<Answer>> descended =
        search.startFromDefault(skeleton, options.sweeps);
    if (failed(descended))
      return failure();
    if (*descended) {
      ++startedHere;
      started.insert(skeleton);
      consider(std::move(*descended), Answer::Source::Skeleton);
    }
    for (unsigned draw = 0; draw < options.randomStarts; ++draw) {
      std::optional<Layouts> layouts = search.randomLayouts(skeleton, rng);
      if (!layouts)
        continue;
      FailureOr<Answer> random = search.start(skeleton, std::move(*layouts));
      if (failed(random))
        return failure();
      random = search.descend(std::move(*random), options.sweeps);
      if (failed(random))
        return failure();
      consider(std::move(*random), Answer::Source::Random);
    }
  }

  // Neighbours: nearest, then cheapest, then in key order.
  SmallVector<Archived, 0> archived = archivedOfShape(unit);
  SmallVector<const Archived *> near;
  for (const Archived &candidate : archived)
    if (candidate.pivots.size() <= options.neighbourDistance)
      near.push_back(&candidate);
  record.neighboursFound = near.size();
  llvm::stable_sort(near, [](const Archived *lhs, const Archived *rhs) {
    return std::make_pair(lhs->pivots.size(), lhs->entry->cost) <
           std::make_pair(rhs->pivots.size(), rhs->entry->cost);
  });
  for (const Archived *neighbour :
       ArrayRef(near).take_front(options.neighbours))
    if (failed(tryTransplant(search, *neighbour, Answer::Source::Neighbour)))
      return failure();

  // Moves of the best plan's derivation, ranked by their default plan's
  // estimate.
  if (best) {
    SmallVector<unsigned> moves =
        llvm::to_vector(deriver.movesOf(**shape, *unit.unit, best->skeleton));
    SmallVector<std::pair<double, unsigned>> scored;
    for (unsigned skeleton : moves) {
      if (started.count(skeleton))
        continue;
      FailureOr<std::optional<Layouts>> layouts =
          search.defaultLayouts(skeleton);
      if (failed(layouts))
        return failure();
      if (!*layouts)
        continue;
      FailureOr<double> estimate = search.estimate(skeleton, **layouts);
      if (failed(estimate))
        return failure();
      scored.push_back({*estimate, skeleton});
    }
    llvm::stable_sort(scored,
                      [](auto lhs, auto rhs) { return lhs.first < rhs.first; });
    for (auto [estimate, skeleton] :
         ArrayRef(scored).take_front(options.moves)) {
      started.insert(skeleton);
      FailureOr<std::optional<Answer>> descended =
          search.startFromDefault(skeleton, options.sweeps);
      if (failed(descended))
        return failure();
      consider(std::move(*descended), Answer::Source::Move);
    }
  }

  // Library: of the distinct snapshot plans of the shape legal here, the
  // `library` with the lowest estimates.
  if (options.library > 0) {
    SmallVector<std::pair<double, const Archived *>> scored;
    std::set<std::pair<unsigned, Layouts>> seen;
    for (const Archived &candidate : archived) {
      if (!seen.insert({candidate.entry->skeleton, candidate.layouts}).second)
        continue;
      if (!search.legal(candidate.entry->skeleton, candidate.layouts)) {
        discarded.insert(candidate.key);
        continue;
      }
      FailureOr<double> estimate =
          search.estimate(candidate.entry->skeleton, candidate.layouts);
      if (failed(estimate))
        return failure();
      scored.push_back({*estimate, &candidate});
    }
    llvm::stable_sort(scored,
                      [](auto lhs, auto rhs) { return lhs.first < rhs.first; });
    for (auto [estimate, candidate] :
         ArrayRef(scored).take_front(options.library))
      if (failed(tryTransplant(search, *candidate, Answer::Source::Library)))
        return failure();
  }

  if (best) {
    keepIfCheaper(unit, *best);
    if (options.offers && failed(offer(unit, *best)))
      return failure();
  }
  record.transplantsDiscarded = discarded.size();
  record.work = deriver.work() - before;
  if (trace)
    trace->units.push_back(std::move(record));
  return success();
}

// `best`, a plan of `from`, priced at every other listed unit of its shape
// one cell away, and kept there when legal and cheaper.
LogicalResult SparseArchive::Epoch::offer(const Listed &from,
                                          const Answer &best) {
  Layouts inSlots = toSlots(best.plan.layouts, maskOf(from.key));
  for (const Listed &to : listed) {
    if (maskOf(to.key).operatorShape != maskOf(from.key).operatorShape ||
        differingSlots(from.cells, to.cells).size() != 1)
      continue;
    FailureOr<SparseDeriver::Shape *> shape = deriver.shapeOf(*to.unit);
    if (failed(shape))
      return failure();
    SparseDeriver::Search search(deriver, *to.unit, **shape, to.budget);
    Layouts layouts = fromSlots(inSlots, maskOf(to.key));
    if (!search.legal(best.skeleton, layouts))
      continue;
    ++record.candidates[size_t(Answer::Source::Offer)];
    FailureOr<Answer> priced = search.start(best.skeleton, std::move(layouts));
    if (failed(priced))
      return failure();
    priced->source = Answer::Source::Offer;
    if (keepIfCheaper(to, *priced)) {
      ++record.improved[size_t(Answer::Source::Offer)];
      if (trace)
        ++trace->offersKept;
    }
  }
  return success();
}

FailureOr<size_t> SparseArchive::epoch(
    ArrayRef<std::pair<const DerivationUnit *, PathBudget>> units,
    const EpochOptions &options, EpochTrace *trace) {
  ++epochCount;
  if (trace)
    *trace = EpochTrace();
  Epoch epoch(*this, options, trace);
  std::set<ArchiveKey> listedKeys;
  for (auto [unit, budget] : units) {
    ArchiveKey key = keyOf(*unit, budget);
    if (!listedKeys.insert(key).second)
      continue;
    if (failed(answer(*unit, budget)))
      return failure();
    SlotCells cells = cellsOf.at(maskOf(key));
    epoch.listed.push_back({unit, budget, std::move(key), std::move(cells)});
  }
  std::map<ArchiveKey, std::optional<double>> before;
  for (const Epoch::Listed &unit : epoch.listed)
    if (const std::optional<ArchiveEntry> &entry = live.at(unit.key))
      before[unit.key] = entry->cost;
    else
      before[unit.key] = std::nullopt;

  for (size_t index = 0; index < epoch.listed.size(); ++index)
    if (failed(epoch.improve(index)))
      return failure();

  size_t cheaperEntries = 0;
  for (auto [index, unit] : llvm::enumerate(epoch.listed)) {
    const std::optional<ArchiveEntry> &entry = live.at(unit.key);
    std::optional<double> was = before.at(unit.key);
    if (entry && (!was || cheaper(entry->cost, *was)))
      ++cheaperEntries;
    if (trace) {
      EpochTrace::Unit &record = trace->units[index];
      record.before = was;
      if (auto offered = epoch.cheapestOffered.find(unit.key);
          offered != epoch.cheapestOffered.end())
        record.cheapestOffered = offered->second;
      if (entry) {
        record.after = entry->cost;
        record.source = entry->source;
      }
    }
  }
  return cheaperEntries;
}

FailureOr<PricedPlan> priceSegmentPlanAfresh(KernelCostQuery &query,
                                             const DerivationUnit &unit,
                                             StringRef text,
                                             const PathBudget &budget,
                                             AtomKeyOptions keys) {
  auto emitError = [&] { return unit.op->emitError(); };
  // The derivation alone gives the skeleton, against which the layouts are
  // read.
  FailureOr<SegmentPlan> derivationOnly =
      parseSegmentPlan(text, nullptr, emitError);
  if (failed(derivationOnly))
    return failure();
  FailureOr<Skeleton> skeleton = buildSkeleton(
      unit, getAssignmentMesh(unit.op, unit.contract), derivationOnly->choices);
  if (failed(skeleton))
    return failure();
  FailureOr<SegmentPlan> parsed = parseSegmentPlan(text, &*skeleton, emitError);
  if (failed(parsed))
    return failure();
  AtomLedger ledger(query, keys);
  SegmentPricer pricer(query, ledger);
  return pricer.price(unit, *skeleton, parsed->layouts, budget);
}

} // namespace mlir::enzyme::distributed::lns
