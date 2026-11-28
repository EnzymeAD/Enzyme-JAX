#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"

#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <tuple>

namespace mlir::enzyme::distributed::lns {

std::optional<UnitEstimates> parseUnitEstimates(llvm::StringRef text) {
  if (text == "charges")
    return UnitEstimates::Charges;
  if (text == "none")
    return UnitEstimates::None;
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// UnitChargeCache
//===----------------------------------------------------------------------===//

namespace {

// The charges of the unit `kernel` at the leaf bindings `view`: its contract
// read as KernelCostQuery::priceUnit reads it, refined to a flat-plan unit and
// read from `store`; none when the store finds it unreadable. Fails, with
// errors emitted, where any of those does. `programMesh` is the module's only
// PhysicalMesh.
FailureOr<std::optional<UnitCharges>>
readUnitCharges(DistributedKernelOp kernel, const LeafBindings &view,
                PhysicalMeshOp programMesh, ChargeStore &store) {
  FailureOr<KernelReading> reading =
      meshFromKernel(kernel, leafResolver(view), programMesh);
  if (failed(reading))
    return failure();
  // A unit is a singleton kernel: its body is the one op and the yield.
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
  if (failed(contract))
    return failure();
  FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, *contract);
  if (failed(unit))
    return failure();
  return store.read(*unit);
}

// How `stored` differs from `fresh`, field by field; empty when they are
// equal. The store's reads are functions of the unit, so equality is exact.
SmallVector<std::string>
describeChargesMismatch(const std::optional<UnitCharges> &storedRead,
                        const std::optional<UnitCharges> &freshRead) {
  SmallVector<std::string> mismatches;
  if (!storedRead || !freshRead) {
    if (bool(storedRead) != bool(freshRead))
      mismatches.push_back(storedRead ? "readable against unreadable"
                                      : "unreadable against readable");
    return mismatches;
  }
  const UnitCharges &stored = *storedRead;
  const UnitCharges &fresh = *freshRead;
  auto compare = [&](llvm::StringRef field, double was, double now) {
    if (was == now)
      return;
    std::string text;
    llvm::raw_string_ostream(text) << field << " " << llvm::format("%.17g", was)
                                   << " against " << llvm::format("%.17g", now);
    mismatches.push_back(std::move(text));
  };
  compare("kernel", stored.kernel, fresh.kernel);
  compare("unshared launches", stored.unsharedLaunches, fresh.unsharedLaunches);
  if (stored.digits.size() != fresh.digits.size()) {
    mismatches.push_back("mask digits " + std::to_string(stored.digits.size()) +
                         " against " + std::to_string(fresh.digits.size()));
    return mismatches;
  }
  for (auto [index, was, now] : llvm::enumerate(stored.digits, fresh.digits)) {
    std::string digit = "digit " + std::to_string(index) + " ";
    compare(digit + "mesh digit", was.meshDigit, now.meshDigit);
    if (was.cell != now.cell)
      mismatches.push_back(digit + "cell");
    compare(digit + "launches", was.charge.launches, now.charge.launches);
    compare(digit + "rounds", was.charge.rounds, now.charge.rounds);
    compare(digit + "bytes", was.charge.bytes, now.charge.bytes);
    compare(digit + "base", was.base, now.base);
  }
  return mismatches;
}

} // namespace

UnitChargeCache::UnitChargeCache(const PreparedProgram &prepared,
                                 const DigitProgram &program,
                                 const OpAxes &axes, PartCacheMode mode)
    : prepared(prepared), program(program), axes(axes), mode(mode),
      entries(prepared.kernels.size()) {}

FailureOr<const std::optional<UnitCharges> *>
UnitChargeCache::read(size_t index, const Placement &placement,
                      ChargeStore &store, PartCache::ViewGetter view) {
  lastCheckFailure.reset();
  DistributedKernelOp kernel = prepared.kernels[index].op;
  assert(kernel->hasAttr(kDerivationUnitAttrName) && "a unit kernel");
  const std::optional<UnitCharges> *failedRead = nullptr;
  if (mode == PartCacheMode::Off) {
    FailureOr<std::optional<UnitCharges>> fresh =
        readUnitCharges(kernel, view(), prepared.setup.mesh, store);
    if (failed(fresh))
      return failedRead;
    scratch = std::move(*fresh);
    return &scratch;
  }

  PlacementKey key = placementKey(axes.kernels[index], placement);
  std::map<PlacementKey, std::optional<UnitCharges>> &unitEntries =
      entries[index];
  if (auto found = unitEntries.find(key); found != unitEntries.end()) {
    ++hits;
    if (mode == PartCacheMode::Check) {
      FailureOr<std::optional<UnitCharges>> fresh =
          readUnitCharges(kernel, view(), prepared.setup.mesh, store);
      SmallVector<std::string> mismatches =
          failed(fresh) ? SmallVector<std::string>{"the fresh read failed"}
                        : describeChargesMismatch(found->second, *fresh);
      if (!mismatches.empty()) {
        lastCheckFailure =
            "part-cache=check: the cached charges of the unit at " +
            mlir::debugString(kernel->getLoc()) +
            " differ from a fresh read: " + llvm::join(mismatches, "; ");
        return failure();
      }
    }
    return &found->second;
  }
  const LeafBindings *readView = &view();
#ifndef NDEBUG
  // In on mode, only the key axes, so that a read of any other axis trips
  // leafResolver's assertion, as in PartCache.
  LeafBindings restricted;
  if (mode == PartCacheMode::On) {
    for (unsigned axis : axes.kernels[index]) {
      Value value = program.axes[axis].value;
      restricted[value] = readView->at(value);
    }
    readView = &restricted;
  }
#endif
  FailureOr<std::optional<UnitCharges>> fresh =
      readUnitCharges(kernel, *readView, prepared.setup.mesh, store);
  if (failed(fresh))
    return failedRead;
  return &unitEntries.emplace(std::move(key), std::move(*fresh)).first->second;
}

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
      roundLatency(sources.machine.digitLevel.empty()
                       ? 0
                       : medianRoundLatency(sources.machine)),
      machineMedianLink(
          sources.machine.digitLevel.empty()
              ? std::nullopt
              : std::optional<Link>(sources.machine.medianLink())),
      kernelsBefore(sources.prepared.kernels.size()),
      edgesBefore(sources.prepared.edges.size()) {
  assert((criticalSteps.empty() ||
          criticalSteps.size() == sources.order.steps.size()) &&
         "a critical flag per step, or none");
  before = std::make_unique<PlanRead>(this->sources, this->draft.plan);
}

GainEstimator::~GainEstimator() = default;

Link GainEstimator::linkOf(unsigned group) const {
  if (group < draft.hints.size() && draft.hints[group])
    return sources.machine.link(*draft.hints[group]);
  assert(machineMedianLink &&
         "a group without a hint needs a mesh digit's link");
  return *machineMedianLink;
}

Link GainEstimator::meshDigitLink(unsigned meshDigit,
                                  llvm::ArrayRef<unsigned> binding) const {
  const unsigned *bound = llvm::find(binding, meshDigit);
  if (bound == binding.end())
    return sources.machine.link(meshDigit);
  return linkOf(bound - binding.begin());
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
  FailureOr<const KernelPart *> part;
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
  if (!(*part)->cost.latency)
    return Estimate{};
  return Estimate{OpEstimate{*(*part)->cost.latency, 0}};
}

FailureOr<GainEstimator::Estimate> GainEstimator::unitEstimate(size_t index,
                                                               PlanRead &read) {
  if (sources.units == UnitPlans::Guide)
    return guideUnitEstimate(index, read);
  FailureOr<const KernelPart *> part;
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
  // keeps that for the search to fail on, TermPricer::pricingFaults, read by
  // Evaluator::checkUnitPricing).
  const KernelCost &cost = (*part)->cost;
  if (!cost.latency)
    return Estimate{};
  assert(cost.unit && "a priced unit has its plan's terms");
  OpEstimate estimate{0, 0};
  for (const CostCache::UnitEntry::Term &term : cost.unit->terms) {
    if (term.kind != "relayout")
      estimate.kernel += term.latency;
    else if (term.steps)
      estimate.exposed += chainSeconds(*term.steps, read.firstFit);
  }
  return Estimate{estimate};
}

FailureOr<GainEstimator::Estimate>
GainEstimator::guideUnitEstimate(size_t index, PlanRead &read) {
  assert(bool(sources.charges) == bool(sources.unitCharges) &&
         "a charge store comes with its memo");
  if (!sources.unitCharges)
    return Estimate{OpEstimate{0, 0}};
  FailureOr<const std::optional<UnitCharges> *> charges;
  {
    ErrorCollector errors(sources.order.steps.back().op->getContext(),
                          "the unit's charges can't be read");
    charges = sources.unitCharges->read(
        index, read.placement, *sources.charges,
        [&]() -> const LeafBindings & { return read.view(sources); });
  }
  if (failed(charges))
    return failure();
  if (!*charges)
    return Estimate{};
  const std::optional<UnitCharges> &unit = **charges;
  if (!unit)
    return Estimate{OpEstimate{0, 0, /*known=*/false}};
  double exposed = sources.charges->exposed(*unit, [&](unsigned meshDigit) {
    return meshDigitLink(meshDigit, read.firstFit);
  });
  return Estimate{OpEstimate{unit->kernel, exposed}};
}

FailureOr<GainEstimator::Estimate> GainEstimator::edgeEstimate(size_t index,
                                                               PlanRead &read) {
  FailureOr<const std::optional<CollectivePart> *> part;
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
  const std::optional<CollectivePart> &collective = **part;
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
    // A unit without an estimate on either side has no part in the gain.
    if (!(*was)->known || !(*now)->known)
      continue;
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
