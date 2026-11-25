#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <chrono>

#define DEBUG_TYPE "mask-frontier"

namespace mlir::enzyme::distributed::lns {

namespace {

std::string formatHeld(std::optional<Position> position) {
  return position ? std::to_string(*position) : "-";
}

// `unit` with its mask digits, and its ends with them, in the order of `key`'s
// canonical slots: mask digit w of the view is the unit's mask digit
// `key.slotOf[w]`.
//
// A solve breaks ties by mask digit index: Pool::ranked keeps the first
// cheapest placement, the alphabet is sorted, and the DP keeps the lower
// layout. On the view those ties break over slots, alike on every unit of the
// key, so a frontier doesn't depend on which unit solved it. Materializing a
// layout pairs each mask digit with its mesh digit, not its index, so a plan
// materialized on the view is its fromCanonicalSlots materialized on the
// unit.
FlatPlanUnit onCanonicalSlots(const FlatPlanUnit &unit,
                              const FrontierKey &key) {
  FlatPlanUnit view = unit;
  for (auto [slot, digit] : llvm::enumerate(key.slotOf)) {
    view.maskDigits[slot] = unit.maskDigits[digit];
    view.lin[slot] = unit.lin[digit];
    view.lout[slot] = unit.lout[digit];
  }
  return view;
}

} // namespace

FrontierKey frontierKeyOf(const FlatPlanUnit &unit, size_t cap) {
  // Per physical axis of extent 2 or more, in physical order: its line and
  // its mask digits, major-first.
  struct AxisPart {
    size_t axis;
    int64_t extent = 1;
    std::string digits;
    SmallVector<size_t> maskDigits;
  };
  SmallVector<AxisPart> parts;
  const TensorAssignment &input = unit.contract.inputs.front();
  // A term mesh's digits cover each physical axis whole, in axis order and
  // major-first within an axis.
  for (auto [meshDigit, digit] : llvm::enumerate(unit.contract.mesh.digits)) {
    if (digit.extent < 2)
      continue;
    if (parts.empty() || parts.back().axis != digit.axis)
      parts.push_back({digit.axis});
    AxisPart &part = parts.back();
    part.extent *= digit.extent;
    part.digits += " [" + std::to_string(digit.extent) + " stride " +
                   std::to_string(digit.stride);
    const size_t *mask = llvm::find(unit.maskDigits, meshDigit);
    if (mask != unit.maskDigits.end()) {
      size_t index = mask - unit.maskDigits.begin();
      part.maskDigits.push_back(index);
      part.digits += " mask in " + formatHeld(unit.lin[index]) + " out " +
                     formatHeld(unit.lout[index]) + "]";
      continue;
    }
    // getFlatPlanUnit leaves out of the mask, among digits of extent 2 or
    // more, exactly those holding a batch digit, the same on both ends.
    std::optional<DigitPlace> place = input.layout[meshDigit];
    assert(place && "a mesh digit outside the mask holds a batch digit");
    part.digits += " batch " + std::to_string(place->dimension) + "." +
                   std::to_string(place->digit) + "]";
  }
  SmallVector<std::string> lines;
  for (const AxisPart &part : parts)
    lines.push_back("axis " + std::to_string(part.extent) + ":" + part.digits);
  SmallVector<size_t> order =
      llvm::to_vector(llvm::seq<size_t>(0, parts.size()));
  llvm::stable_sort(order, [&](size_t first, size_t second) {
    return lines[first] < lines[second];
  });

  FrontierKey key;
  key.cap = cap;
  llvm::raw_string_ostream os(key.text);
  os << shapeKeyOf(unit).text;
  for (size_t index : order) {
    os << "\n" << lines[index];
    key.axisOf.push_back(parts[index].axis);
    llvm::append_range(key.slotOf, parts[index].maskDigits);
  }
  os << "\ncap " << cap;
  assert(key.slotOf.size() == unit.maskDigits.size() &&
         "every mask digit is on an axis of extent 2 or more");
  return key;
}

FlatPlan toCanonicalSlots(const FlatPlan &plan, const FrontierKey &key) {
  SmallVector<size_t> slotOfDigit(key.slotOf.size());
  for (auto [slot, digit] : llvm::enumerate(key.slotOf))
    slotOfDigit[digit] = slot;
  return placedOn(plan, slotOfDigit, key.slotOf.size());
}

FlatPlan fromCanonicalSlots(const FlatPlan &plan, const FrontierKey &key) {
  return placedOn(plan, key.slotOf, key.slotOf.size());
}

FailureOr<double> priceMember(const FrontierMember &member,
                              const MeshCostParams &params, Operation *op) {
  double price = member.kernels;
  for (const NormalizedCollective &form : member.relayouts) {
    FailureOr<double> relayout = priceForm(form, params, op);
    if (failed(relayout))
      return failure();
    price += *relayout;
  }
  return price;
}

FailureOr<const MaskFrontier *> MaskFrontiers::get(const FlatPlanUnit &unit,
                                                   const PathBudget &budget) {
  std::optional<size_t> cap = replicationCap(unit, budget.maxBytes);
  if (!cap)
    return static_cast<const MaskFrontier *>(nullptr);
  if (budget.maxReplicated)
    cap = std::min(*cap, *budget.maxReplicated);
  FrontierKey key = frontierKeyOf(unit, *cap);
  std::unique_ptr<MaskFrontier> &frontier = frontiers[key.text];
  if (!frontier) {
    FailureOr<std::unique_ptr<MaskFrontier>> built =
        build(unit, std::move(key));
    if (failed(built))
      return failure();
    frontier = std::move(*built);
  }
  assert((!budget.maxBytes || llvm::all_of(frontier->members,
                                           [&](const FrontierMember &member) {
                                             return member.peak.bytes <=
                                                    *budget.maxBytes;
                                           })) &&
         "a frontier's members fit every budget of its cap");
  return static_cast<const MaskFrontier *>(frontier.get());
}

FailureOr<std::unique_ptr<MaskFrontier>>
MaskFrontiers::build(const FlatPlanUnit &unit, FrontierKey key) {
  FailureOr<GuideStore *> store = GuideStore::get(unit, setup, storeOptions);
  if (failed(store))
    return failure();
  auto start = std::chrono::steady_clock::now();
  auto frontier = std::make_unique<MaskFrontier>();
  frontier->key = std::move(key);
  const FrontierKey &frontierKey = frontier->key;
  FlatPlanUnit solving = onCanonicalSlots(unit, frontierKey);

  // The settings on the key's anonymous axes, placed on the unit's.
  MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
  MeshCostParams median = atMedianLink(machine);
  SmallVector<std::string> settingKeys;
  auto addSetting = [&](MeshCostParams params) {
    std::string settingKey = meshParamsKey(params);
    if (llvm::is_contained(settingKeys, settingKey))
      return;
    settingKeys.push_back(std::move(settingKey));
    frontier->settings.push_back(std::move(params));
  };
  addSetting(median);
  for (size_t sample = 0; sample < options.samples; ++sample)
    addSetting(drawLinks(
        machine, frontierKey.text + "\nsample " + std::to_string(sample),
        frontierKey.axisOf, median));

  auto alphabetStart = std::chrono::steady_clock::now();
  PathPricing &medianPricing = pricingAt(setup, median);
  FailureOr<GuideAlphabet> alphabet =
      (*store)->alphabet(solving, medianPricing, frontierKey.cap);
  if (failed(alphabet))
    return failure();
  double alphabetSeconds = secondsSince(alphabetStart);
  auto tablesStart = std::chrono::steady_clock::now();
  FailureOr<PathTables> tables = PathTables::build(
      solving, alphabet->layouts, PathBudget{std::nullopt, frontierKey.cap},
      medianPricing);
  if (failed(tables))
    return failure();
  frontier->alphabetSize = tables->alphabet.size();
  LLVM_DEBUG(
      llvm::dbgs() << "mask frontier: alphabet of " << alphabet->layouts.size()
                   << " layouts (" << tables->alphabet.size() << " within cap "
                   << frontierKey.cap << ") in " << alphabetSeconds
                   << " s, tables in " << secondsSince(tablesStart) << " s\n");

  for (auto [index, params] : llvm::enumerate(frontier->settings)) {
    auto solveStart = std::chrono::steady_clock::now();
    PathPricing &pricing = pricingAt(setup, params);
    FailureOr<Solution> solution = solvePath(solving, *tables, pricing);
    if (failed(solution))
      return failure();
    ++statistics.solves;
    statistics.statesSolved += solution->states;
    LLVM_DEBUG(llvm::dbgs()
               << "mask frontier: setting " << index << " solved in "
               << secondsSince(solveStart) << " s\n");
    if (!solution->placed)
      continue;
    const FlatPlan &plan = solution->plan;
    if (llvm::any_of(frontier->members, [&](const FrontierMember &member) {
          return samePlan(member.plan, plan);
        }))
      continue;

    FrontierMember member;
    member.plan = plan;
    member.setting = index;
    member.peak = planPeak(solving, plan);
    member.states = solution->states;
    Point from(unit.numPositions.size(), 0);
    for (const FlatPlan::Run &run : plan.runs) {
      const Point *fromPoint = llvm::find(tables->points, from);
      const Point *toPoint = llvm::find(tables->points, run.end);
      const LatticeMove *move =
          llvm::find_if(tables->moves, [&](const LatticeMove &candidate) {
            return candidate.from ==
                       size_t(fromPoint - tables->points.begin()) &&
                   candidate.to == size_t(toPoint - tables->points.begin());
          });
      const Layout *layout = llvm::find(tables->alphabet, run.layout);
      assert(move != tables->moves.end() && layout != tables->alphabet.end() &&
             "a solved plan's runs are moves at layouts of its tables");
      member.kernels += tables->runs[move - tables->moves.begin()]
                                    [layout - tables->alphabet.begin()];
      from = run.end;
    }
    auto addForm = [&](FailureOr<PathPricing::Form> form) {
      if (failed(form))
        return false;
      if (**form)
        member.relayouts.push_back(***form);
      return true;
    };
    if (!addForm(pricing.enterForm(solving, plan.runs.front().layout)))
      return failure();
    for (auto [previous, next] :
         llvm::zip(plan.runs, llvm::drop_begin(plan.runs)))
      if (!addForm(pricing.changeForm(solving, previous.layout, next.layout)))
        return failure();
    if (!addForm(pricing.leaveForm(solving, plan.runs.back().layout)))
      return failure();

    FailureOr<double> summaryPrice = priceMember(member, params, unit.op);
    if (failed(summaryPrice))
      return failure();
    if (!pricesAgree(*summaryPrice, solution->cost))
      return unit.op->emitError()
             << "the frontier member " << formatPlan(plan) << " costs "
             << llvm::formatv("{0:f6}", solution->cost) << " solved but "
             << llvm::formatv("{0:f6}", *summaryPrice) << " from its summary";
    frontier->members.push_back(std::move(member));
  }
  ++statistics.frontiers;
  double seconds = secondsSince(start);
  statistics.buildSeconds += seconds;
  LLVM_DEBUG(llvm::dbgs() << "mask frontier: built with "
                          << frontier->settings.size() << " settings and "
                          << frontier->members.size() << " members in "
                          << seconds << " s\n");
  return frontier;
}

} // namespace mlir::enzyme::distributed::lns
