#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SetupStates.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Timer.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <tuple>
#include <vector>

#define DEBUG_TYPE "guide-store"

namespace mlir::enzyme::distributed::lns {

namespace {

Type elementTypeOf(const FlatPlanUnit &unit) {
  return cast<ShapedType>(unit.op->getOperand(0).getType()).getElementType();
}

void sortUnique(SmallVector<Layout> &layouts) {
  llvm::sort(layouts);
  layouts.erase(std::unique(layouts.begin(), layouts.end()), layouts.end());
}

// getFlatPlanUnit of an all-prime contract (one already refined by it), which
// it must keep unchanged, so that the released unit and the stand-ins are the
// contracts built here.
FlatPlanUnit refineAgain(Operation *op, const TermAssignment &contract) {
  FailureOr<FlatPlanUnit> unit = getFlatPlanUnit(op, contract);
  assert(succeeded(unit) &&
         "a flat-plan unit's contract with other holdings of its mask digits "
         "is one");
  assert(printTermAssignment(op->getContext(), unit->contract) ==
             printTermAssignment(op->getContext(), contract) &&
         "refining an all-prime contract again keeps it");
  return std::move(*unit);
}

// Adds `params`'s meshParamsKey to `keys` unless it is there already. Returns
// whether it was added.
bool addDistinct(SmallVector<std::string> &keys, const MeshCostParams &params) {
  std::string key = meshParamsKey(params);
  if (llvm::is_contained(keys, key))
    return false;
  keys.push_back(std::move(key));
  return true;
}

} // namespace

ShapeKey shapeKeyOf(const FlatPlanUnit &released) {
  ShapeKey shape;
  shape.key = released.key.id;
  shape.elementType = elementTypeOf(released);
  for (const distributed::MeshDigit &digit : released.contract.mesh.digits)
    shape.meshExtents.push_back(digit.extent);
  for (const TensorAssignment &tensor : llvm::concat<const TensorAssignment>(
           released.contract.inputs, released.contract.outputs))
    shape.boundaryExtents.push_back(tensor.dims);
  llvm::raw_string_ostream os(shape.text);
  {
    DerivationCache::Access derivation =
        getDerivationCache(released.op->getContext()).use();
    derivation.expander.key(shape.key).print(os);
  }
  os << "\nelement " << shape.elementType << "\nmesh ";
  llvm::interleave(shape.meshExtents, os, " ");
  for (ArrayRef<SmallVector<int64_t>> dims : shape.boundaryExtents) {
    os << "\nboundary";
    for (ArrayRef<int64_t> extents : dims) {
      os << " [";
      llvm::interleave(extents, os, " ");
      os << "]";
    }
  }
  return shape;
}

FlatPlanUnit releasedUnit(const FlatPlanUnit &unit) {
  // getFlatPlanUnit leaves out of the mask exactly the mesh digits of extent
  // below 2 and those holding a batch digit (the same on both ends).
  TermAssignment contract = unit.contract;
  for (TensorAssignment &tensor :
       llvm::concat<TensorAssignment>(contract.inputs, contract.outputs)) {
    for (auto [meshDigit, digit] : llvm::enumerate(contract.mesh.digits))
      if (digit.extent >= 2 && !llvm::is_contained(unit.maskDigits, meshDigit))
        tensor.layout[meshDigit] = std::nullopt;
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  }
  return refineAgain(unit.op, contract);
}

FlatPlanUnit standIn(const FlatPlanUnit &released, size_t degree,
                     const Layout &lin, const Layout &lout) {
  size_t top = released.maskDigits.size();
  assert(degree <= top && lin.size() == degree && lout.size() == degree &&
         "a stand-in's ends are on its first `degree` mask digits");
  Layout fullIn = lin, fullOut = lout;
  fullIn.resize(top, std::nullopt);
  fullOut.resize(top, std::nullopt);
  TermAssignment contract = released.contract;
  contract.inputs.front() = boundaryAt(released, /*isOutput=*/false, fullIn);
  contract.outputs.front() = boundaryAt(released, /*isOutput=*/true, fullOut);
  FlatPlanUnit unit = refineAgain(released.op, contract);
  assert(unit.maskDigits == released.maskDigits &&
         "a released unit at other ends has the same mask");
  // The cut mesh digits hold nothing on the contract, so every boundary of a
  // plan holds them as the contract does: replicated.
  unit.maskDigits.resize(degree);
  unit.lin.resize(degree);
  unit.lout.resize(degree);
  assert(unit.lin == lin && unit.lout == lout &&
         "the stand-in's contract holds its ends");
  return unit;
}

SmallVector<std::pair<Layout, Layout>> familyMasks(const FlatPlanUnit &released,
                                                   size_t degree) {
  size_t numPositions = released.getNumPositions();
  size_t filled = std::min(degree, numPositions / 2);
  auto fill = [&](bool high, size_t index) -> Position {
    return high ? numPositions - 1 - index : index;
  };
  SmallVector<std::pair<Layout, Layout>> masks;
  for (bool inHigh : {false, true})
    for (bool outHigh : {false, true}) {
      SmallVector<std::pair<Position, Position>> pairs;
      for (size_t index = 0; index < filled; ++index)
        pairs.push_back({fill(inHigh, index), fill(outHigh, index)});
      llvm::sort(pairs);
      std::pair<Layout, Layout> mask{Layout(degree, std::nullopt),
                                     Layout(degree, std::nullopt)};
      for (auto [digit, pair] : llvm::enumerate(pairs)) {
        mask.first[digit] = pair.first;
        mask.second[digit] = pair.second;
      }
      if (!llvm::is_contained(masks, mask))
        masks.push_back(std::move(mask));
    }
  return masks;
}

SmallVector<Layout> endHybrids(ArrayRef<Layout> alphabet, const Layout &lin,
                               const Layout &lout) {
  SmallVector<Layout> hybrids = llvm::to_vector(alphabet);
  for (const Layout &layout : alphabet)
    for (const Layout *end : {&lin, &lout})
      for (size_t digit = 0; digit < layout.size(); ++digit) {
        std::optional<Position> target = (*end)[digit];
        Layout &hybrid = hybrids.emplace_back(layout);
        if (target)
          std::replace(hybrid.begin(), hybrid.end(), target, layout[digit]);
        hybrid[digit] = target;
      }
  sortUnique(hybrids);
  return hybrids;
}

SmallVector<Layout> seedAlphabet(const Layout &lin, const Layout &lout,
                                 size_t numPositions) {
  SmallVector<Layout> hybrids = endHybrids({lin, lout}, lin, lout);
  SmallVector<Layout> seed = hybrids;
  llvm::append_range(seed, oneDigitChanges(hybrids, numPositions));
  llvm::erase_if(seed,
                 [](const Layout &layout) { return replicatedCount(layout); });
  sortUnique(seed);
  return seed;
}

SmallVector<MeshCostParams> linkSettings(const CostSetup &setup,
                                         const ShapeKey &shape, size_t degree,
                                         const Layout &lin, const Layout &lout,
                                         size_t samples) {
  MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
  SmallVector<MeshCostParams> settings;
  SmallVector<std::string> keys;
  auto add = [&](MeshCostParams params) {
    if (addDistinct(keys, params))
      settings.push_back(std::move(params));
  };

  add(atMedianLink(machine));
  for (size_t sample = 0; sample < samples; ++sample)
    add(drawLinks(machine, shape.text + "\ndegree " + std::to_string(degree) +
                               "\nin " + formatLayout(lin) + " out " +
                               formatLayout(lout) + "\nsample " +
                               std::to_string(sample)));
  return settings;
}

MeshCostParams drawLinks(const MeshCostParams &machine, StringRef seedText) {
  SmallVector<size_t> axes = llvm::to_vector(llvm::make_filter_range(
      llvm::seq<size_t>(0, machine.numAxes()),
      [&](size_t axis) { return machine.axisExtents[axis] >= 2; }));
  return drawLinks(machine, seedText, axes, machine);
}

MeshCostParams drawLinks(const MeshCostParams &machine, StringRef seedText,
                         ArrayRef<size_t> axes, const MeshCostParams &base) {
  // The machine's prime mesh digits, each by its physical axis, so an axis
  // with more digits is drawn more often.
  SmallVector<size_t> digitAxes;
  for (size_t axis = 0; axis < machine.numAxes(); ++axis)
    for ([[maybe_unused]] uint64_t prime :
         getPrimeFactors(machine.axisExtents[axis]))
      digitAxes.push_back(axis);
  // llvm::hash_value isn't stable across runs; the digest is.
  uint64_t seed;
  [[maybe_unused]] bool malformed =
      StringRef(sha256Hex(seedText)).take_front(16).getAsInteger(16, seed);
  assert(!malformed && "a SHA-256 digest is hex");
  std::mt19937_64 random(seed);
  MeshCostParams drawn = base;
  for (size_t axis : axes) {
    // A plain modulus rather than std::uniform_int_distribution, whose
    // output differs between standard libraries.
    size_t from = digitAxes[random() % digitAxes.size()];
    drawn.bandwidth[axis] = machine.bandwidth[from];
    drawn.roundLatency[axis] = machine.roundLatency[from];
  }
  return drawn;
}

SmallVector<MeshCostParams> onStandInAxes(ArrayRef<MeshCostParams> settings,
                                          const FlatPlanUnit &standIn,
                                          const MeshCostParams &median) {
  SmallVector<bool> carries(median.numAxes(), false);
  for (size_t meshDigit : standIn.maskDigits)
    carries[standIn.contract.mesh.digits[meshDigit].axis] = true;
  SmallVector<MeshCostParams> merged;
  SmallVector<std::string> keys;
  for (MeshCostParams params : settings) {
    for (size_t axis = 0; axis < params.numAxes(); ++axis)
      if (!carries[axis]) {
        params.bandwidth[axis] = median.bandwidth[axis];
        params.roundLatency[axis] = median.roundLatency[axis];
      }
    if (addDistinct(keys, params))
      merged.push_back(std::move(params));
  }
  return merged;
}

namespace {

// A PathPricing on a clone of the setup's mesh, in a module it owns. The
// module is declared first so it outlives the pricing.
struct OwnedPathPricing {
  OwnedPathPricing(const CostSetup &setup, const MeshCostParams &params,
                   std::shared_ptr<TermPricer> termPricer,
                   std::shared_ptr<RelayoutForms> forms,
                   std::shared_ptr<RunColumnCache> runColumns,
                   RelayoutKey relayoutKey, TermKey termKey)
      : module(ModuleOp::create(
            UnknownLoc::get(PhysicalMeshOp(setup.mesh).getContext()))),
        pricing(cloneInto(*module, setup), params, std::move(termPricer),
                std::move(forms), std::move(runColumns), relayoutKey, termKey) {
  }

  static CostSetup cloneInto(ModuleOp module, const CostSetup &setup) {
    OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
    CostSetup owned = setup;
    owned.mesh = cast<PhysicalMeshOp>(builder.clone(*setup.mesh));
    return owned;
  }

  OwningOpRef<ModuleOp> module;
  PathPricing pricing;
};

// `setup`'s RunColumnCache under `termKey`, which every pricingAt pricing of
// the setup under it shares: run prices are link-free. TermKey::Check has a
// cache of its own, since a column priced under another mode compared none
// of its terms. The probes it keeps own their IR.
std::shared_ptr<RunColumnCache> runColumnsOf(const CostSetup &setup,
                                             TermKey termKey) {
  std::string key = "run columns\n" + termPricerKey(setup);
  if (termKey == TermKey::Check)
    key += "\nterm key check";
  return std::static_pointer_cast<RunColumnCache>(
      getSetupStates(PhysicalMeshOp(setup.mesh).getContext())
          .getOrCreate(key, []() -> std::shared_ptr<void> {
            return std::make_shared<RunColumnCache>();
          }));
}

} // namespace

RunColumnCache::Counts runColumnCounts(const CostSetup &setup,
                                       TermKey termKey) {
  return runColumnsOf(setup, termKey)->counts();
}

PathPricing &pricingAt(const CostSetup &setup, const MeshCostParams &params,
                       RelayoutKey relayoutKey, TermKey termKey) {
  std::string setupKey = termPricerKey(setup);
  std::string key = "path pricing\n" + setupKey + "\nsetting " +
                    meshParamsKey(params) + "\nrelayout key " +
                    std::to_string(static_cast<int>(relayoutKey)) +
                    " term key " + std::to_string(static_cast<int>(termKey));
  SetupStates &states = getSetupStates(PhysicalMeshOp(setup.mesh).getContext());
  // Taken before getOrCreate, which holds the lock getTermPricer takes.
  std::shared_ptr<TermPricer> termPricer =
      getTermPricer(setup, /*dumpKernelModulesTo=*/"");
  // The forms hold no IR, so the settings' pricings share them although each
  // prices on its own clone of the mesh.
  std::shared_ptr<RelayoutForms> forms =
      std::static_pointer_cast<RelayoutForms>(states.getOrCreate(
          "relayout forms\n" + setupKey, []() -> std::shared_ptr<void> {
            return std::make_shared<RelayoutForms>();
          }));
  std::shared_ptr<RunColumnCache> runColumns = runColumnsOf(setup, termKey);
  std::shared_ptr<void> state =
      states.getOrCreate(key, [&]() -> std::shared_ptr<void> {
        return std::make_shared<OwnedPathPricing>(
            setup, params, termPricer, forms, runColumns, relayoutKey, termKey);
      });
  return static_cast<OwnedPathPricing *>(state.get())->pricing;
}

namespace {

// The most mask digits a pool ranks members over: at most 6! = 720
// placements each.
constexpr size_t kMaxRankedDegree = 6;

// Fails, with an error at `unit`'s op, when `degree` is above
// kMaxRankedDegree.
LogicalResult checkRankedDegree(const FlatPlanUnit &unit, size_t degree) {
  if (degree <= kMaxRankedDegree)
    return success();
  return unit.op->emitError()
         << "a guide store ranks its members over at most " << kMaxRankedDegree
         << " mask digits; the unit has " << degree;
}

// Every injective map of `slots` slots into `digits` digits, each listing
// the digit of every slot, in lexicographic order (with equal counts, every
// permutation from the identity).
SmallVector<SmallVector<size_t>> injectiveMaps(size_t slots, size_t digits) {
  SmallVector<SmallVector<size_t>> maps;
  SmallVector<size_t> map;
  SmallVector<bool> used(digits, false);
  std::function<void()> extend = [&]() {
    if (map.size() == slots) {
      maps.push_back(map);
      return;
    }
    for (size_t digit = 0; digit < digits; ++digit) {
      if (used[digit])
        continue;
      used[digit] = true;
      map.push_back(digit);
      extend();
      map.pop_back();
      used[digit] = false;
    }
  };
  extend();
  return maps;
}

bool runLess(const FlatPlan::Run &first, const FlatPlan::Run &second) {
  return std::tie(first.end, first.layout) <
         std::tie(second.end, second.layout);
}

// Sets a pricing's scratch verification for the guard's life, then restores
// it, so other users of the shared pricing keep their own.
class ScratchVerificationGuard {
public:
  ScratchVerificationGuard(PathPricing &pricing, bool verify)
      : query(pricing.query), previous(query.getScratchVerification()) {
    query.setScratchVerification(verify);
  }
  ~ScratchVerificationGuard() { query.setScratchVerification(previous); }

private:
  KernelCostQuery &query;
  bool previous;
};

} // namespace

FlatPlan placedOn(const FlatPlan &plan, ArrayRef<size_t> slots,
                  size_t numDigits) {
  FlatPlan moved;
  for (const FlatPlan::Run &run : plan.runs) {
    FlatPlan::Run &placed =
        moved.runs.emplace_back(FlatPlan::Run{run.end, Layout(numDigits)});
    for (auto [slot, position] : llvm::enumerate(run.layout))
      placed.layout[slots[slot]] = position;
  }
  return moved;
}

bool samePlan(const FlatPlan &first, const FlatPlan &second) {
  return llvm::equal(first.runs, second.runs,
                     [](const FlatPlan::Run &a, const FlatPlan::Run &b) {
                       return a.end == b.end && a.layout == b.layout;
                     });
}

double secondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

double processSeconds() {
  return llvm::TimeRecord::getCurrentTime(/*Start=*/false).getProcessTime();
}

FlatPlan canonicalPlan(const FlatPlan &plan) {
  size_t degree = plan.runs.front().layout.size();
  FlatPlan least = plan;
  for (ArrayRef<size_t> slots : injectiveMaps(degree, degree)) {
    FlatPlan candidate = placedOn(plan, slots, degree);
    if (std::lexicographical_compare(candidate.runs.begin(),
                                     candidate.runs.end(), least.runs.begin(),
                                     least.runs.end(), runLess))
      least = std::move(candidate);
  }
  return least;
}

bool Pool::admit(const FlatPlan &plan) {
  assert(llvm::all_of(plan.runs,
                      [&](const FlatPlan::Run &run) {
                        return run.layout.size() == degree;
                      }) &&
         "a member's layouts have one entry per slot");
  FlatPlan canonical = canonicalPlan(plan);
  if (llvm::any_of(members, [&](const FlatPlan &member) {
        return samePlan(member, canonical);
      }))
    return false;
  members.push_back(std::move(canonical));
  return true;
}

FlatPlan Pool::placed(size_t member, ArrayRef<size_t> slots,
                      size_t numDigits) const {
  assert(slots.size() == degree && numDigits >= degree &&
         "each slot is placed on its own mask digit");
  return placedOn(members[member], slots, numDigits);
}

FailureOr<SmallVector<RankedMember>> Pool::ranked(const FlatPlanUnit &unit,
                                                  PathPricing &pricing,
                                                  size_t top,
                                                  TableReuse tables) const {
  size_t numDigits = unit.maskDigits.size();
  assert(numDigits >= degree &&
         "members are placed on a unit of their degree or more");
  if (failed(checkRankedDegree(unit, numDigits)))
    return failure();
  SmallVector<SmallVector<size_t>> placements =
      injectiveMaps(degree, numDigits);
  FlatPlanPricer pricer(unit, pricing, tables);
  SmallVector<RankedMember> ranking;
  for (size_t member = 0; member < members.size(); ++member) {
    RankedMember &best = ranking.emplace_back(RankedMember{
        std::numeric_limits<double>::infinity(), member, placements.front()});
    for (ArrayRef<size_t> slots : placements) {
      FailureOr<double> price = pricer.price(placed(member, slots, numDigits));
      if (failed(price))
        return failure();
      if (*price < best.price) {
        best.price = *price;
        best.slots = llvm::to_vector(slots);
      }
    }
  }
  llvm::stable_sort(ranking, [](const RankedMember &a, const RankedMember &b) {
    return a.price < b.price;
  });
  if (ranking.size() > top)
    ranking.resize(top);
  return ranking;
}

FailureOr<SmallVector<Layout>> ownAlphabet(const Pool &pool,
                                           const FlatPlanUnit &unit,
                                           PathPricing &pricing, size_t top,
                                           TableReuse tables) {
  assert(pool.getDegree() == unit.maskDigits.size() &&
         "the own alphabet comes from the unit's degree's pool");
  FailureOr<SmallVector<RankedMember>> ranking =
      pool.ranked(unit, pricing, top, tables);
  if (failed(ranking))
    return failure();
  SmallVector<Layout> layouts{unit.lin, unit.lout};
  for (const RankedMember &ranked : *ranking) {
    FlatPlan placed = pool.placed(ranked.member, ranked.slots);
    for (FlatPlan::Run &run : placed.runs)
      layouts.push_back(std::move(run.layout));
  }
  return endHybrids(layouts, unit.lin, unit.lout);
}

FlatPlan projectPlan(const FlatPlan &plan, ArrayRef<size_t> keep) {
  assert(std::adjacent_find(keep.begin(), keep.end(),
                            std::greater_equal<size_t>()) == keep.end() &&
         "kept slots ascend");
  FlatPlan projected;
  for (const FlatPlan::Run &run : plan.runs) {
    Layout layout;
    for (size_t slot : keep)
      layout.push_back(run.layout[slot]);
    if (!projected.runs.empty() && projected.runs.back().layout == layout)
      projected.runs.back().end = run.end;
    else
      projected.runs.push_back({run.end, std::move(layout)});
  }
  return projected;
}

Pool projectedPool(const Pool &top, size_t degree) {
  size_t slots = top.getDegree();
  assert(degree >= 1 && degree <= slots &&
         "a projection keeps some of the pool's slots");
  Pool pool(degree);
  for (const FlatPlan &member : top.getMembers()) {
    // Every ascending choice of `degree` of the slots, in lexicographic order.
    SmallVector<size_t> keep = llvm::to_vector(llvm::seq<size_t>(0, degree));
    while (true) {
      pool.admit(projectPlan(member, keep));
      // The last entry that can still grow grows, and those after it follow.
      size_t entry = degree;
      while (entry > 0 && keep[entry - 1] == slots - degree + entry - 1)
        --entry;
      if (entry == 0)
        break;
      ++keep[entry - 1];
      for (size_t next = entry; next < degree; ++next)
        keep[next] = keep[next - 1] + 1;
    }
  }
  return pool;
}

namespace {

// What one family mask of a degree is solved on: its stand-in and its link
// settings on the stand-in's axes.
struct MaskSolves {
  Layout lin, lout;
  FlatPlanUnit standIn;
  SmallVector<MeshCostParams> settings;
};

// The family masks of one degree, and the distinct settings over all of
// them, in first-seen order.
struct DegreeSolves {
  std::vector<MaskSolves> masks;
  std::vector<MeshCostParams> settings;
};

DegreeSolves degreeSolves(const FlatPlanUnit &released, const CostSetup &setup,
                          const ShapeKey &shape, size_t degree,
                          size_t samples) {
  MeshCostParams median =
      atMedianLink(meshCostParamsFromPhysicalMesh(setup.mesh));
  DegreeSolves solves;
  SmallVector<std::string> settingKeys;
  for (auto &[lin, lout] : familyMasks(released, degree)) {
    FlatPlanUnit stand = standIn(released, degree, lin, lout);
    SmallVector<MeshCostParams> drawn =
        linkSettings(setup, shape, degree, lin, lout, samples);
    SmallVector<MeshCostParams> settings = onStandInAxes(drawn, stand, median);
    LLVM_DEBUG(llvm::dbgs()
               << "guide store: degree " << degree << " in "
               << formatLayout(lin) << " out " << formatLayout(lout)
               << ": settings " << drawn.size() << ", on the stand-in's axes "
               << settings.size() << "\n");
    for (const MeshCostParams &params : settings)
      if (addDistinct(settingKeys, params))
        solves.settings.push_back(params);
    solves.masks.push_back({lin, lout, std::move(stand), std::move(settings)});
  }
  return solves;
}

// One refinement round of `build`'s pool: per mask, per setting, the mask's
// stand-in is solved with no mask digit replicated, over its seed alphabet
// (`fromSeed`) or its own alphabet from the pool as it stands, and widened
// (widenPath). The plan found is offered to the pool; an admitted one is
// recorded as round `round` in `build.roundOf`. Fails when ranking or a solve
// fails.
LogicalResult refinementRound(PoolBuild &build, ArrayRef<MaskSolves> masks,
                              const CostSetup &setup,
                              const StoreOptions &options, size_t round,
                              bool fromSeed) {
  [[maybe_unused]] size_t degree = build.pool.getDegree();
  for (const MaskSolves &mask : masks)
    for (auto [index, params] : llvm::enumerate(mask.settings)) {
      auto start = std::chrono::steady_clock::now();
      PathPricing &pricing =
          pricingAt(setup, params, options.relayoutKey, options.termKey);
      ScratchVerificationGuard guard(pricing, options.verifyScratch);
      SmallVector<Layout> alphabet;
      if (fromSeed) {
        alphabet =
            seedAlphabet(mask.lin, mask.lout, mask.standIn.getNumPositions());
      } else {
        FailureOr<SmallVector<Layout>> own =
            ownAlphabet(build.pool, mask.standIn, pricing, options.topMembers,
                        options.tables);
        if (failed(own))
          return failure();
        alphabet = std::move(*own);
      }
      [[maybe_unused]] double rankSeconds = secondsSince(start);
      // Members replicate no mask digit.
      FailureOr<Widened> widened = widenPath(
          mask.standIn, alphabet, pricing,
          PathBudget{std::nullopt, /*maxReplicated=*/0}, options.widenRounds,
          /*first=*/std::nullopt, options.prune, options.tables);
      if (failed(widened))
        return failure();
      ++build.solves;
      bool admitted = !widened->solution.plan.runs.empty() &&
                      build.pool.admit(widened->solution.plan);
      if (admitted)
        build.roundOf.push_back(round);
      LLVM_DEBUG(llvm::dbgs()
                 << "guide store: degree " << degree << " round " << round
                 << " in " << formatLayout(mask.lin) << " out "
                 << formatLayout(mask.lout) << " setting " << index
                 << ": layouts " << widened->layouts << " rounds "
                 << widened->rounds << (admitted ? " admitted" : "")
                 << ", rank " << rankSeconds << " s, total "
                 << secondsSince(start) << " s\n");
    }
  return success();
}

} // namespace

FailureOr<PoolBuild> buildTopPool(const FlatPlanUnit &released,
                                  const CostSetup &setup,
                                  const StoreOptions &options) {
  [[maybe_unused]] auto buildStart = std::chrono::steady_clock::now();
  ShapeKey shape = shapeKeyOf(released);
  size_t top = released.maskDigits.size();
  // Later rounds rank the pool, so a degree they can't rank is refused before
  // the first solve.
  if (failed(checkRankedDegree(released, top)))
    return failure();

  DegreeSolves solves =
      degreeSolves(released, setup, shape, top, options.samples);
  PoolBuild build{Pool(top)};
  build.settings = std::move(solves.settings);
  for (size_t round = 1; round <= options.rounds; ++round)
    if (failed(refinementRound(build, solves.masks, setup, options, round,
                               /*fromSeed=*/round == 1)))
      return failure();
  LLVM_DEBUG(llvm::dbgs() << "guide store: top pool of "
                          << build.pool.getMembers().size() << " members, "
                          << build.solves << " solves at "
                          << build.settings.size() << " settings in "
                          << secondsSince(buildStart) << " s\n");
  return build;
}

FailureOr<PoolsBuild> buildPools(const FlatPlanUnit &released,
                                 const CostSetup &setup,
                                 const StoreOptions &options) {
  FailureOr<PoolBuild> topBuild = buildTopPool(released, setup, options);
  if (failed(topBuild))
    return failure();
  ShapeKey shape = shapeKeyOf(released);
  size_t top = released.maskDigits.size();

  // From the degree below the top down to 1.
  std::vector<PoolBuild> lower;
  for (size_t degree : llvm::reverse(llvm::seq<size_t>(1, top))) {
    [[maybe_unused]] auto start = std::chrono::steady_clock::now();
    PoolBuild &build =
        lower.emplace_back(PoolBuild{projectedPool(topBuild->pool, degree)});
    build.projected = build.pool.getMembers().size();
    build.roundOf.assign(build.projected, 0);
    if (degree >= 2) {
      DegreeSolves solves =
          degreeSolves(released, setup, shape, degree, options.samples);
      build.settings = std::move(solves.settings);
      if (failed(refinementRound(build, solves.masks, setup, options,
                                 /*round=*/1, /*fromSeed=*/false)))
        return failure();
    }
    LLVM_DEBUG(llvm::dbgs()
               << "guide store: degree " << degree << " pool of "
               << build.pool.getMembers().size() << " members, "
               << build.projected << " projected, " << build.solves
               << " solves at " << build.settings.size() << " settings in "
               << secondsSince(start) << " s\n");
  }

  PoolsBuild pools;
  for (PoolBuild &build : llvm::reverse(lower))
    pools.degrees.push_back(std::move(build));
  pools.degrees.push_back(std::move(*topBuild));
  return pools;
}

FailureOr<SmallVector<EmbeddedMember>> embedded(const Pool &lower,
                                                const FlatPlanUnit &unit,
                                                PathPricing &pricing,
                                                size_t top, TableReuse tables) {
  assert(lower.getDegree() < unit.maskDigits.size() &&
         "a lower degree's members are embedded on a unit of a higher one");
  return lower.ranked(unit, pricing, top, tables);
}

SmallVector<Layout> embeddedLayouts(const Pool &lower,
                                    ArrayRef<EmbeddedMember> members,
                                    size_t numDigits) {
  SmallVector<Layout> layouts;
  for (const EmbeddedMember &member : members)
    for (FlatPlan::Run &run :
         lower.placed(member.member, member.slots, numDigits).runs)
      layouts.push_back(std::move(run.layout));
  sortUnique(layouts);
  return layouts;
}

SmallVector<Layout> gatheredEnds(const Layout &lin, const Layout &lout,
                                 size_t cap) {
  SmallVector<Layout> gathered;
  for (const Layout *end : {&lin, &lout}) {
    size_t numDigits = end->size();
    assert(numDigits < 64 && "a mask's subsets fit a 64-bit set");
    // Every nonempty subset of the mask digits as a bit set.
    for (uint64_t subset = 1; subset < (uint64_t{1} << numDigits); ++subset) {
      if (static_cast<size_t>(llvm::popcount(subset)) > cap)
        continue;
      Layout replicated = *end;
      for (size_t digit = 0; digit < numDigits; ++digit)
        if (subset & (uint64_t{1} << digit))
          replicated[digit] = std::nullopt;
      gathered.push_back(std::move(replicated));
    }
  }
  sortUnique(gathered);
  return gathered;
}

FailureOr<GuideAlphabet> guideAlphabet(const PoolsBuild &pools,
                                       const FlatPlanUnit &unit,
                                       PathPricing &pricing, size_t cap,
                                       const StoreOptions &options) {
  size_t degree = unit.maskDigits.size();
  assert(degree <= pools.degrees.size() &&
         "a unit's mask digits are some of its released unit's");
  GuideAlphabet alphabet;
  if (degree == 0) {
    // everyLayout's one layout of an empty mask.
    alphabet.layouts.push_back(Layout());
    alphabet.own = 1;
    return alphabet;
  }

  FailureOr<SmallVector<Layout>> own =
      ownAlphabet(pools.degrees[degree - 1].pool, unit, pricing,
                  options.topMembers, options.tables);
  if (failed(own))
    return failure();
  alphabet.own = own->size();
  alphabet.layouts = std::move(*own);
  if (cap >= 1) {
    for (size_t lower = degree > cap ? degree - cap : 1; lower < degree;
         ++lower) {
      const Pool &pool = pools.degrees[lower - 1].pool;
      FailureOr<SmallVector<EmbeddedMember>> members =
          embedded(pool, unit, pricing, options.embedded, options.tables);
      if (failed(members))
        return failure();
      SmallVector<Layout> layouts = embeddedLayouts(pool, *members, degree);
      alphabet.embeddedPerDegree.push_back({lower, layouts.size()});
      llvm::append_range(alphabet.layouts, layouts);
    }
    SmallVector<Layout> gathered = gatheredEnds(unit.lin, unit.lout, cap);
    alphabet.gathered = gathered.size();
    llvm::append_range(alphabet.layouts, gathered);
  }
  sortUnique(alphabet.layouts);
  return alphabet;
}

std::optional<int64_t> leastBytes(const FlatPlanUnit &unit, size_t replicated) {
  size_t degree = unit.maskDigits.size();
  assert(replicated <= degree && "a layout replicates some of its mask digits");
  if (degree - replicated > unit.getNumPositions())
    return std::nullopt;
  // Mask digits by extent, smallest first: holding nothing on the smallest
  // divides the tile least.
  SmallVector<size_t> byExtent = llvm::to_vector(llvm::seq<size_t>(0, degree));
  llvm::stable_sort(byExtent, [&](size_t first, size_t second) {
    return unit.contract.mesh.digits[unit.maskDigits[first]].extent <
           unit.contract.mesh.digits[unit.maskDigits[second]].extent;
  });
  Layout layout(degree, std::nullopt);
  Position next = 0;
  for (size_t digit : ArrayRef(byExtent).drop_front(replicated))
    layout[digit] = next++;
  return layoutBytes(unit, layout);
}

int64_t unreplicatedTile(const FlatPlanUnit &unit) {
  for (size_t replicated = 0;; ++replicated)
    if (std::optional<int64_t> bytes = leastBytes(unit, replicated))
      return *bytes;
}

PathBudget tileBudget(const FlatPlanUnit &unit, int doublings) {
  assert(doublings >= -62 && doublings <= 62 &&
         "a tile's doublings keep every shift of an int64 defined");
  int64_t tile = unreplicatedTile(unit);
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  PathBudget budget;
  if (doublings < 0)
    budget.maxBytes = tile >> -doublings;
  else if (tile > (most >> doublings))
    budget.maxBytes = most;
  else
    budget.maxBytes = tile << doublings;
  return budget;
}

FailureOr<size_t>
widenUntilPlanned(const FlatPlanUnit &unit, PathBudget &budget,
                  function_ref<FailureOr<bool>(const PathBudget &)> price) {
  assert(budget.maxBytes && !budget.maxReplicated &&
         "a widened budget limits bytes alone");
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  for (size_t widenings = 0;; ++widenings) {
    FailureOr<bool> planned = price(budget);
    if (failed(planned))
      return failure();
    if (*planned)
      return widenings;
    std::optional<size_t> cap = replicationCap(unit, budget.maxBytes);
    if (cap && *cap == unit.maskDigits.size())
      return unit.op->emitError()
             << "the unit has no plan even within a budget of "
             << *budget.maxBytes << " bytes per device, where declining fits";
    budget.maxBytes = *budget.maxBytes > most / 2 ? most : *budget.maxBytes * 2;
  }
}

std::optional<size_t> replicationCap(const FlatPlanUnit &unit,
                                     std::optional<int64_t> maxBytes) {
  size_t degree = unit.maskDigits.size();
  if (!maxBytes)
    return degree;
  std::optional<size_t> cap;
  for (size_t replicated = 0; replicated <= degree; ++replicated) {
    std::optional<int64_t> bytes = leastBytes(unit, replicated);
    if (bytes && *bytes <= *maxBytes)
      cap = replicated;
  }
  return cap;
}

std::string checkModesKey(const StoreOptions &options) {
  if (options.prune != PathPrune::Check &&
      options.relayoutKey != RelayoutKey::Check &&
      options.tables != TableReuse::Check && options.termKey != TermKey::Check)
    return "";
  return "\ncheck modes prune " +
         std::to_string(static_cast<int>(options.prune)) + " relayout key " +
         std::to_string(static_cast<int>(options.relayoutKey)) + " tables " +
         std::to_string(static_cast<int>(options.tables)) + " term key " +
         std::to_string(static_cast<int>(options.termKey));
}

namespace {

// A store's place in SetupStates. It is made empty under the SetupStates
// lock and the store is built under its own mutex, since a build's pricingAt
// and getTermPricer calls take the SetupStates lock, which isn't recursive.
struct StoreSlot {
  std::mutex mutex;
  std::unique_ptr<GuideStore> store;
};

} // namespace

FailureOr<GuideStore *> GuideStore::get(const FlatPlanUnit &unit,
                                        const CostSetup &setup,
                                        const StoreOptions &options) {
  FlatPlanUnit released = releasedUnit(unit);
  ShapeKey shape = shapeKeyOf(released);
  // The options that change a store's pools or prices, and the Check modes;
  // verifyScratch and the other modes change only the build's time, so a
  // store keeps the ones it was built with.
  std::string key = "guide store\n" + termPricerKey(setup) + "\n" + shape.text +
                    "\noptions rounds " + std::to_string(options.rounds) +
                    " samples " + std::to_string(options.samples) + " widen " +
                    std::to_string(options.widenRounds) + " top " +
                    std::to_string(options.topMembers) + " embedded " +
                    std::to_string(options.embedded) + " level two " +
                    std::to_string(options.levelTwoRounds) +
                    checkModesKey(options);
  std::shared_ptr<void> state =
      getSetupStates(unit.op->getContext())
          .getOrCreate(key, []() -> std::shared_ptr<void> {
            return std::make_shared<StoreSlot>();
          });
  StoreSlot &slot = *static_cast<StoreSlot *>(state.get());
  std::lock_guard<std::mutex> lock(slot.mutex);
  if (!slot.store) {
    FailureOr<PoolsBuild> pools = buildPools(released, setup, options);
    if (failed(pools))
      return failure();
    slot.store = std::make_unique<GuideStore>(std::move(shape), options,
                                              std::move(*pools));
  }
  return slot.store.get();
}

FailureOr<GuideAlphabet> GuideStore::alphabet(const FlatPlanUnit &unit,
                                              PathPricing &pricing,
                                              size_t cap) const {
  return guideAlphabet(pools, unit, pricing, cap, options);
}

FailureOr<Priced> GuideStore::price(const FlatPlanUnit &unit,
                                    PathPricing &pricing,
                                    const PathBudget &budget,
                                    unsigned level) const {
  assert(level <= 2 && "a price's effort level is 0, 1 or 2");
  size_t degree = unit.maskDigits.size();
  assert(degree <= pools.degrees.size() &&
         "a unit's mask digits are some of its released unit's");
  Priced priced;
  priced.level = level;
  priced.cost = std::numeric_limits<double>::infinity();
  std::optional<size_t> cap = replicationCap(unit, budget.maxBytes);
  if (!cap)
    return priced;
  if (budget.maxReplicated)
    cap = std::min(*cap, *budget.maxReplicated);
  PathBudget capped{budget.maxBytes, *cap};

  // Keeps `plan` when it is strictly cheaper than the plan kept so far.
  auto offer = [&](const FlatPlan &plan, double cost) {
    if (!plan.runs.empty() && cost < priced.cost) {
      priced.plan = plan;
      priced.cost = cost;
    }
  };
  auto start = std::chrono::steady_clock::now();
  // The last solve's solution, if any.
  std::optional<Solution> solution;
  if (degree == 0) {
    // everyLayout's one layout of an empty mask; there is no member to place.
    FailureOr<Solution> solved = solvePath(unit, {Layout()}, pricing, capped,
                                           options.prune, options.tables);
    if (failed(solved))
      return failure();
    solution = std::move(*solved);
  } else {
    const Pool &pool = pools.degrees[degree - 1].pool;
    FailureOr<SmallVector<RankedMember>> cheapest =
        pool.ranked(unit, pricing, /*top=*/1, options.tables);
    if (failed(cheapest))
      return failure();
    // Members replicate nothing, so the cheapest fits any budget with a cap.
    if (!cheapest->empty())
      offer(pool.placed(cheapest->front().member, cheapest->front().slots),
            cheapest->front().price);
    if (level >= 1) {
      FailureOr<GuideAlphabet> guide = alphabet(unit, pricing, *cap);
      if (failed(guide))
        return failure();
      [[maybe_unused]] double alphabetSeconds = secondsSince(start);
      [[maybe_unused]] auto solveStart = std::chrono::steady_clock::now();
      FailureOr<Solution> solved = solvePath(
          unit, guide->layouts, pricing, capped, options.prune, options.tables);
      if (failed(solved))
        return failure();
      LLVM_DEBUG(llvm::dbgs()
                 << "guide store: price degree " << degree << " cap " << *cap
                 << " level " << level << ": alphabet of "
                 << guide->layouts.size() << " layouts in " << alphabetSeconds
                 << " s, solve in " << secondsSince(solveStart) << " s\n");
      if (level == 2) {
        [[maybe_unused]] auto widenStart = std::chrono::steady_clock::now();
        FailureOr<Widened> widened = widenPath(
            unit, guide->layouts, pricing, capped, options.levelTwoRounds,
            std::move(*solved), options.prune, options.tables);
        if (failed(widened))
          return failure();
        LLVM_DEBUG(llvm::dbgs()
                   << "guide store: price degree " << degree << " widened "
                   << widened->rounds << " rounds to " << widened->layouts
                   << " layouts in " << secondsSince(widenStart) << " s\n");
        solved = std::move(widened->solution);
      }
      solution = std::move(*solved);
    }
  }
  if (solution) {
    priced.states = solution->states;
    offer(solution->plan, solution->cost);
  }
  if (priced.plan) {
    PlanPeak peak = planPeak(unit, *priced.plan);
    priced.peakReplication = peak.replication;
    priced.peakBytes = peak.bytes;
  }
  LLVM_DEBUG(llvm::dbgs() << "guide store: price degree " << degree << " level "
                          << level << " in " << secondsSince(start) << " s\n");
  return priced;
}

FailureOr<std::vector<CostCache::UnitEntry::Term>>
solvedPlanTerms(const FlatPlanUnit &unit, const FlatPlan &plan,
                PathPricing &pricing, const MeshCostParams &params,
                TableReuse tables) {
  FlatPlanPricer runPricer(unit, pricing, tables);
  FailureOr<SmallVector<double>> runKernels = runPricer.runPrices(plan);
  if (failed(runKernels))
    return failure();
  FailureOr<PlanSummary> summary =
      planSummary(unit, plan, std::move(*runKernels), pricing);
  if (failed(summary))
    return failure();
  return summaryTerms(unit, plan, *summary, params);
}

} // namespace mlir::enzyme::distributed::lns
