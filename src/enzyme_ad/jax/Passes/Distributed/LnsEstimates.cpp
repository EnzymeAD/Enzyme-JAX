#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <tuple>

namespace mlir::enzyme::distributed::lns {

std::optional<GainLinks> parseGainLinks(llvm::StringRef text) {
  if (text == "median")
    return GainLinks::Median;
  if (text == "hinted")
    return GainLinks::Hinted;
  if (text == "optimistic")
    return GainLinks::Optimistic;
  if (text == "random")
    return GainLinks::Random;
  return std::nullopt;
}

llvm::StringRef gainLinksName(GainLinks links) {
  switch (links) {
  case GainLinks::Median:
    return "median";
  case GainLinks::Hinted:
    return "hinted";
  case GainLinks::Optimistic:
    return "optimistic";
  case GainLinks::Random:
    return "random";
  }
  llvm_unreachable("unknown gain links");
}

namespace {

// The link of `machine`'s mesh digit with the highest bandwidth, ties going to
// the lowest round latency; `otherwise` when it has no mesh digit.
Link fastestLinkOf(const Machine &machine, Link otherwise) {
  std::optional<Link> fastest;
  for (unsigned meshDigit : llvm::seq<unsigned>(machine.digitLevel.size())) {
    Link link = machine.link(meshDigit);
    if (!fastest ||
        std::make_tuple(-link.bandwidth, link.roundLatency) <
            std::make_tuple(-fastest->bandwidth, fastest->roundLatency))
      fastest = link;
  }
  return fastest.value_or(otherwise);
}

} // namespace

//===----------------------------------------------------------------------===//
// GainEstimator
//===----------------------------------------------------------------------===//

// A plan's reads at its first-fit binding. It takes the sources per call
// rather than holding them, and must not move once view() has run, since
// `bindings` reads the factors `decisions` holds.
struct GainEstimator::PlanRead {
  PlanRead(const EstimateSources &sources, Plan plan)
      : plan(std::move(plan)),
        firstFit(firstFitBinding(sources.program, this->plan)),
        placement(placementOf(sources.program, this->plan, firstFit)) {}

  // The leaf's bindings, written on first use.
  const LeafBindings &view(const EstimateSources &sources) {
    if (!bindings) {
      decisions =
          leafBindingsOf(sources.program, plan, firstFit, sources.factors);
      bindings = leafBindingsView(*decisions);
    }
    return *bindings;
  }

  Plan plan;
  Binding firstFit;
  Placement placement;
  // `bindings` reads the factors `decisions` holds.
  std::optional<AxisDecisions> decisions;
  std::optional<LeafBindings> bindings;
};

GainEstimator::GainEstimator(const EstimateSources &sources, Draft draft,
                             llvm::ArrayRef<bool> criticalSteps)
    : sources(sources), draft(std::move(draft)),
      criticalSteps(criticalSteps.begin(), criticalSteps.end()),
      roundLatency(medianRoundLatency(sources.machine)),
      machineMedianLink(sources.machine.medianLink()),
      fastestLink(fastestLinkOf(sources.machine, machineMedianLink)),
      kernelsBefore(sources.prepared.kernels.size()),
      edgesBefore(sources.prepared.edges.size()) {
  assert((criticalSteps.empty() ||
          criticalSteps.size() == sources.order.steps.size()) &&
         "a critical flag per step, or none");
  assert((sources.links == GainLinks::Random) == bool(sources.linkDraws) &&
         "random links draw from a generator, and only they do");
  before = std::make_unique<PlanRead>(this->sources, this->draft.plan);
}

GainEstimator::~GainEstimator() = default;

Link GainEstimator::linkOf(unsigned group) const {
  const Machine &machine = sources.machine;
  switch (sources.links) {
  case GainLinks::Median:
  case GainLinks::Hinted:
    if (group < draft.hints.size() && draft.hints[group])
      return machine.link(*draft.hints[group]);
    return machineMedianLink;
  case GainLinks::Optimistic:
    return fastestLink;
  case GainLinks::Random:
    // A share's group is bound to a mesh digit, so the machine has one.
    assert(!machine.digitLevel.empty() && "a share needs a mesh digit");
    return machine.link(
        uniform(*sources.linkDraws, 0, machine.digitLevel.size() - 1));
  }
  llvm_unreachable("unknown gain links");
}

double GainEstimator::commSeconds(const CommEvent &comm,
                                  llvm::ArrayRef<unsigned> binding) const {
  const Machine &machine = sources.machine;
  llvm::SmallVector<GroupShare> shares = groupShares(
      machine, comm, binding, [&](unsigned) { return roundLatency; });
  // A step on no group's mesh digit, such as a frozen argument's, keeps its
  // own links.
  if (shares.empty())
    return aloneSeconds(machine, Event{0, std::nullopt, comm});
  // The latency holds the launch and every round at the median round latency;
  // each group's rounds go back on its own link with its bytes.
  double seconds = comm.latency;
  for (const GroupShare &share : shares)
    seconds += shareSeconds(machine, linkOf(share.group), share) -
               share.rounds * roundLatency;
  return seconds;
}

double GainEstimator::chainSeconds(const std::vector<PrimitiveStep> &chain,
                                   llvm::ArrayRef<unsigned> binding) const {
  double seconds = 0;
  for (auto [chainIndex, primitive] : llvm::enumerate(chain))
    seconds += commSeconds(commEventOf(sources.machine, primitive, chainIndex),
                           binding);
  return seconds;
}

FailureOr<GainEstimator::Estimate>
GainEstimator::kernelEstimate(size_t index, PlanRead &read) {
  if (sources.prepared.kernels[index].op->hasAttr(kDerivationUnitAttrName))
    return unitEstimate(index, read);
  FailureOr<const KernelCore *> part;
  {
    ErrorCollector errors(sources.order.steps.back().op->getContext(),
                          "the kernel can't be read");
    part = sources.median.kernel(
        index, read.placement,
        [&]() -> const LeafBindings & { return read.view(sources); });
  }
  if (failed(part)) {
    if (sources.median.checkFailure())
      return failure();
    return Estimate{};
  }
  const KernelCost &cost = (*part)->cost;
  if (!cost.latency)
    return Estimate{};
  if (splitsPieces() && cost.pieces && cost.pieces->communicates())
    return Estimate{piecesEstimate(*cost.pieces, read.firstFit)};
  return Estimate{OpEstimate{*cost.latency, 0}};
}

FailureOr<GainEstimator::Estimate> GainEstimator::unitEstimate(size_t index,
                                                               PlanRead &read) {
  FailureOr<const KernelCore *> part;
  {
    ErrorCollector errors(sources.order.steps.back().op->getContext(),
                          "the unit can't be read");
    part = sources.median.kernel(
        index, read.placement,
        [&]() -> const LeafBindings & { return read.view(sources); });
  }
  if (failed(part)) {
    if (sources.median.checkFailure())
      return failure();
    return Estimate{};
  }
  // A unit has no latency when its fixed plan refuses it, when its sparse
  // budget fits no layout, or when its sparse pricing is at fault (the setup
  // keeps that for the search to fail on, PricingFaults::pricingFaults, read by
  // Evaluator::checkUnitPricing).
  const KernelCost &cost = (*part)->cost;
  if (!cost.latency)
    return Estimate{};
  assert(cost.unit && "a priced unit has its plan's terms");
  OpEstimate estimate{0, 0};
  for (const CostCache::UnitEntry::Term &term : cost.unit->terms) {
    if (isRelayout(term.kind)) {
      if (term.steps)
        estimate.exposed += chainSeconds(*term.steps, read.firstFit);
    } else if (splitsPieces() && term.pieces && term.pieces->communicates()) {
      OpEstimate pieces = piecesEstimate(*term.pieces, read.firstFit);
      estimate.kernel += pieces.kernel;
      estimate.exposed += pieces.exposed;
    } else {
      estimate.kernel += term.latency;
    }
  }
  return Estimate{estimate};
}

OpEstimate
GainEstimator::piecesEstimate(const CostCache::UnitEntry::Cut &cut,
                              llvm::ArrayRef<unsigned> binding) const {
  OpEstimate estimate{0, 0};
  for (const CostCache::UnitEntry::Piece &piece : cut.pieces) {
    if (piece.kind == CostCache::UnitEntry::Piece::Kind::Run)
      estimate.kernel += piece.latency;
    else if (piece.steps)
      estimate.exposed += chainSeconds(*piece.steps, binding);
  }
  return estimate;
}

FailureOr<GainEstimator::Estimate> GainEstimator::edgeEstimate(size_t index,
                                                               PlanRead &read) {
  FailureOr<const std::optional<EdgeCore> *> part;
  {
    ErrorCollector errors(sources.order.steps.back().op->getContext(),
                          "the edge can't be read");
    part = sources.median.edge(
        index, read.placement,
        [&]() -> const LeafBindings & { return read.view(sources); });
  }
  if (failed(part)) {
    if (sources.median.checkFailure())
      return failure();
    return Estimate{};
  }
  const std::optional<EdgeCore> &collective = **part;
  // An identity moves nothing.
  if (!collective)
    return Estimate{OpEstimate{0, 0}};
  if (!collective->cost)
    return Estimate{};
  return Estimate{
      OpEstimate{0, chainSeconds(*collective->steps, read.firstFit)}};
}

FailureOr<GainEstimator::Estimate> GainEstimator::kernelBefore(size_t index) {
  if (!kernelsBefore[index]) {
    FailureOr<Estimate> estimate = kernelEstimate(index, *before);
    if (failed(estimate))
      return failure();
    kernelsBefore[index] = *estimate;
  }
  return *kernelsBefore[index];
}

FailureOr<GainEstimator::Estimate> GainEstimator::edgeBefore(size_t index) {
  if (!edgesBefore[index]) {
    FailureOr<Estimate> estimate = edgeEstimate(index, *before);
    if (failed(estimate))
      return failure();
    edgesBefore[index] = *estimate;
  }
  return *edgesBefore[index];
}

unsigned GainEstimator::criticalCount(size_t index) const {
  llvm::ArrayRef<unsigned> steps = sources.axes.kernelSteps[index];
  if (criticalSteps.empty())
    return steps.size();
  return llvm::count_if(steps,
                        [&](unsigned step) { return criticalSteps[step]; });
}

FailureOr<GainTerms> GainEstimator::terms(Digit digit, unsigned group) {
  FailureOr<GainTerms> computed = uncountedTerms(digit, group);
  if (succeeded(computed) && sources.counts) {
    ++sources.counts->gains;
    if (!computed->priceable)
      ++sources.counts->unpriceable;
  }
  return computed;
}

FailureOr<GainTerms> GainEstimator::uncountedTerms(Digit digit,
                                                   unsigned group) {
  PlanRead after(sources, add(sources.program, draft.plan, digit, group));
  OpAxes::Touching touching = sources.axes.touching(digit.axis);
  GainTerms terms;
  for (unsigned kernel : touching.kernels) {
    FailureOr<Estimate> was = kernelBefore(kernel);
    if (failed(was))
      return failure();
    FailureOr<Estimate> now = kernelEstimate(kernel, after);
    if (failed(now))
      return failure();
    if (!*was || !*now) {
      terms.priceable = false;
      return terms;
    }
    terms.saved += ((*was)->kernel - (*now)->kernel) * criticalCount(kernel);
    terms.added += ((*now)->exposed - (*was)->exposed) *
                   sources.axes.kernelSteps[kernel].size();
  }
  // Edges have no criticality: only kernels' savings are weighted.
  for (unsigned edge : touching.edges) {
    FailureOr<Estimate> was = edgeBefore(edge);
    if (failed(was))
      return failure();
    FailureOr<Estimate> now = edgeEstimate(edge, after);
    if (failed(now))
      return failure();
    if (!*was || !*now) {
      terms.priceable = false;
      return terms;
    }
    terms.added += ((*now)->exposed - (*was)->exposed) *
                   sources.axes.edgeSteps[edge].size();
  }
  return terms;
}

FailureOr<double> GainEstimator::gain(Digit digit, unsigned group) {
  FailureOr<GainTerms> computed = terms(digit, group);
  if (failed(computed))
    return failure();
  return computed->gain();
}

FailureOr<llvm::SmallVector<std::pair<double, unsigned>>>
GainEstimator::bestGroups(Digit digit, llvm::ArrayRef<unsigned> groups) {
  llvm::SmallVector<std::pair<double, unsigned>> ranked;
  for (unsigned group : groups) {
    FailureOr<double> value = gain(digit, group);
    if (failed(value))
      return failure();
    ranked.push_back({*value, group});
  }
  llvm::stable_sort(ranked, [](const auto &a, const auto &b) {
    return std::make_tuple(-a.first, a.second) <
           std::make_tuple(-b.first, b.second);
  });
  return ranked;
}

FailureOr<Regret> regret(GainEstimator &estimator, Digit digit,
                         llvm::ArrayRef<unsigned> groups) {
  assert(!groups.empty() && "a regret compares a digit's groups");
  FailureOr<llvm::SmallVector<std::pair<double, unsigned>>> ranked =
      estimator.bestGroups(digit, groups);
  if (failed(ranked))
    return failure();
  auto [best, group] = ranked->front();
  // Unpriceable everywhere: -inf less -inf would be NaN.
  if (best == -std::numeric_limits<double>::infinity())
    return Regret{best, best, group};
  // An unpriceable runner-up counts as absent, as with one group.
  double second = ranked->size() > 1 && std::isfinite((*ranked)[1].first)
                      ? (*ranked)[1].first
                      : 0;
  return Regret{best - second, best, group};
}

FailureOr<llvm::SmallVector<double>>
placementGains(const EstimateSources &sources, const Draft &draft,
               llvm::ArrayRef<MemoryPlacement> placements) {
  std::optional<GainEstimator> shared;
  llvm::SmallVector<double> gains;
  for (const MemoryPlacement &placement : placements) {
    // The evictions made first, so that each placed digit is addable. An
    // emptied group is dropped with its hint, and the placement then starts a
    // new group.
    std::optional<GainEstimator> own;
    GainEstimator *estimator;
    unsigned group = placement.group;
    if (placement.evicted.empty()) {
      if (!shared)
        shared.emplace(sources, draft, llvm::ArrayRef<bool>{});
      estimator = &*shared;
    } else {
      llvm::SmallVector<ShardedDigit> evicted;
      for (unsigned axis : placement.evicted)
        evicted.push_back({axis, group});
      Draft base = draft;
      base.plan = drop(draft.plan, evicted);
      if (base.plan.groups.size() < draft.plan.groups.size()) {
        if (group < base.hints.size())
          base.hints.erase(base.hints.begin() + group);
        group = base.plan.groups.size();
      }
      own.emplace(sources, std::move(base), llvm::ArrayRef<bool>{});
      estimator = &*own;
    }
    double sum = 0;
    for (unsigned axis : placement.axes) {
      FailureOr<double> gain = estimator->gain({axis, placement.prime}, group);
      if (failed(gain))
        return failure();
      sum += *gain;
    }
    gains.push_back(sum);
  }
  return gains;
}

llvm::SmallVector<Digit> opportunityDigits(const DigitProgram &program,
                                           const Plan &plan) {
  std::map<std::pair<unsigned, uint64_t>, unsigned> sharded = counts(plan);
  llvm::SmallVector<Digit> digits;
  for (auto [axis, logical] : llvm::enumerate(program.axes)) {
    llvm::SmallVector<uint64_t> primes(logical.primes);
    llvm::sort(primes);
    primes.erase(llvm::unique(primes), primes.end());
    for (uint64_t prime : primes) {
      Digit digit{unsigned(axis), prime};
      auto found = sharded.find({digit.axis, prime});
      unsigned count = found == sharded.end() ? 0 : found->second;
      if (count >= program.digitCount(digit.axis, prime) ||
          !legalGroups(program, plan, digit).empty())
        continue;
      if (llvm::any_of(plan.groups, [&](const Group &group) {
            return group.prime == prime &&
                   !llvm::is_contained(group.axes, digit.axis);
          }))
        digits.push_back(digit);
    }
  }
  return digits;
}

FailureOr<Opportunity> opportunityCost(const EstimateSources &sources,
                                       const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding,
                                       llvm::ArrayRef<bool> criticalSteps,
                                       const DigitScores &net, Digit digit) {
  const DigitProgram &program = sources.program;
  std::optional<unsigned> cleared;
  llvm::SmallVector<ShardedDigit> blockers;
  double blockersNet = 0;
  for (auto [index, group] : llvm::enumerate(plan.groups)) {
    if (group.prime != digit.prime ||
        llvm::is_contained(group.axes, digit.axis))
      continue;
    llvm::SmallVector<ShardedDigit> members;
    double summed = 0;
    for (unsigned axis : group.axes)
      if (program.conflict(digit.axis, axis)) {
        members.push_back({axis, unsigned(index)});
        summed += net.at(members.back());
      }
    assert(!members.empty() &&
           "a blocked digit could otherwise join the group");
    if (!cleared || summed < blockersNet) {
      cleared = index;
      blockers = std::move(members);
      blockersNet = summed;
    }
  }
  assert(cleared && "an opportunity digit has a group to clear");

  Draft draft = takeOut(plan, binding, blockers);
  // Only the cleared group loses members. If it keeps one, every group keeps
  // its index and the digit joins it; if it empties, drop deletes it and the
  // digit starts a new group at the end.
  unsigned target = blockers.size() < plan.groups[*cleared].axes.size()
                        ? *cleared
                        : unsigned(draft.plan.groups.size());
  assert(llvm::is_contained(legalGroups(program, draft.plan, digit), target) &&
         "the digit may join the cleared group");

  GainEstimator estimator(sources, draft, criticalSteps);
  FailureOr<double> gained = estimator.gain(digit, target);
  if (failed(gained))
    return failure();
  return Opportunity{*gained - blockersNet, *cleared, std::move(blockers),
                     std::move(draft), target};
}

} // namespace mlir::enzyme::distributed::lns
