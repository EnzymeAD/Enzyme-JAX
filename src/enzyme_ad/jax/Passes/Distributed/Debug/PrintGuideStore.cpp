#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsCharges.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>

#define DEBUG_TYPE "print-guide-store"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTGUIDESTOREPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

// A family mask of a unit and the indices of its distinct link settings
// among the unit's.
struct FamilyMask {
  size_t degree;
  Layout lin, lout;
  SmallVector<size_t> settings;
};

struct PrintGuideStorePass
    : public impl::PrintGuideStorePassBase<PrintGuideStorePass> {
  using PrintGuideStorePassBase::PrintGuideStorePassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    shapes.clear();
    shapePools.clear();
    if (stage != "family" && stage != "pool" && stage != "degrees" &&
        stage != "alphabet" && stage != "price" && stage != "frontier" &&
        stage != "charges") {
      moduleOp.emitError() << "unknown `stage` '" << stage
                           << "': expected `family`, `pool`, `degrees`, "
                              "`alphabet`, `price`, `frontier` or `charges`";
      return signalPassFailure();
    }
    std::optional<PathPrune> parsedPrune = parsePathPrune(prune);
    if (!parsedPrune) {
      moduleOp.emitError() << "unknown `prune` '" << prune
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathPrune = *parsedPrune;
    std::optional<RelayoutKey> parsedRelayoutKey =
        parseRelayoutKey(relayoutKey);
    if (!parsedRelayoutKey) {
      moduleOp.emitError() << "unknown `relayout-key` '" << relayoutKey
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathRelayoutKey = *parsedRelayoutKey;
    std::optional<TableReuse> parsedTables = parseTableReuse(tables);
    if (!parsedTables) {
      moduleOp.emitError() << "unknown `tables` '" << tables
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathTables = *parsedTables;
    std::optional<TermKey> parsedTermKey = parseTermKey(termKey);
    if (!parsedTermKey) {
      moduleOp.emitError() << "unknown `term-key` '" << termKey
                           << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    pathTermKey = *parsedTermKey;
    if ((stage == "frontier" || stage == "charges") && frontierSamples > 3) {
      moduleOp.emitError() << "`frontier-samples` "
                           << frontierSamples.getValue() << " is above 3";
      return signalPassFailure();
    }
    std::optional<int> doublings;
    if (stage == "price" || stage == "frontier" || stage == "charges") {
      if (stage == "price" && level > 2) {
        moduleOp.emitError()
            << "unknown `level` " << level.getValue() << ": expected 0, 1 or 2";
        return signalPassFailure();
      }
      if (order != "forward" && order != "reverse") {
        moduleOp.emitError() << "unknown `order` '" << order
                             << "': expected `forward` or `reverse`";
        return signalPassFailure();
      }
      if (!tileDoublings.empty()) {
        int parsed;
        if (StringRef(tileDoublings).getAsInteger(10, parsed)) {
          moduleOp.emitError()
              << "`tile-doublings` '" << tileDoublings << "' is not an integer";
          return signalPassFailure();
        }
        // A bound that keeps every shift of an int64 tile defined.
        if (parsed < -62 || parsed > 62) {
          moduleOp.emitError()
              << "`tile-doublings` " << parsed << " is outside -62 to 62";
          return signalPassFailure();
        }
        doublings = parsed;
      }
    }

    SmallVector<DistributedKernelOp> units;
    moduleOp->walk([&](DistributedKernelOp kernel) {
      if (kernel->hasAttr(kDerivationUnitAttrName))
        units.push_back(kernel);
    });
    if (units.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(moduleOp);
    if (failed(setup))
      return signalPassFailure();

    if (stage == "price") {
      if (failed(printPrices(units, *setup, doublings)))
        signalPassFailure();
      return;
    }
    if (stage == "frontier") {
      if (failed(printFrontiers(units, *setup, doublings)))
        signalPassFailure();
      return;
    }
    if (stage == "charges") {
      if (failed(printCharges(moduleOp, units, *setup, doublings)))
        signalPassFailure();
      return;
    }

    bool ok = true;
    for (DistributedKernelOp unit : units) {
      FailureOr<FlatPlanUnit> flatUnit = readUnit(unit);
      ok &= succeeded(flatUnit) &&
            succeeded(stage == "family" ? printFamily(unit, *flatUnit, *setup)
                      : stage == "pool" ? printPool(unit, *flatUnit, *setup)
                      : stage == "degrees"
                          ? printDegrees(unit, *flatUnit, *setup)
                          : printAlphabet(unit, *flatUnit, *setup));
    }
    if (!ok)
      signalPassFailure();
  }

  FailureOr<FlatPlanUnit> readUnit(DistributedKernelOp kernel) {
    FailureOr<KernelReading> reading = meshFromKernel(kernel);
    if (failed(reading))
      return failure();
    Operation *op = &kernel.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
    if (failed(contract))
      return failure();
    return getFlatPlanUnit(op, *contract);
  }

  // The shape's index, numbering shapes in first-seen order.
  size_t shapeIndex(const lns::ShapeKey &shape) {
    const auto *found = llvm::find(shapes, shape);
    if (found != shapes.end())
      return found - shapes.begin();
    shapes.push_back(shape);
    return shapes.size() - 1;
  }

  LogicalResult printFamily(DistributedKernelOp kernel,
                            const FlatPlanUnit &unit, const CostSetup &setup) {
    FlatPlanUnit released = lns::releasedUnit(unit);
    lns::ShapeKey shape = lns::shapeKeyOf(released);
    size_t top = released.maskDigits.size();

    SmallVector<MeshCostParams> settings;
    SmallVector<std::string> settingKeys;
    SmallVector<FamilyMask> masks;
    for (size_t degree = 1; degree <= top; ++degree)
      for (auto &[lin, lout] : lns::familyMasks(released, degree)) {
        FamilyMask &mask = masks.emplace_back(FamilyMask{degree, lin, lout});
        for (MeshCostParams &params :
             lns::linkSettings(setup, shape, degree, lin, lout, samples)) {
          std::string key = meshParamsKey(params);
          const auto *found = llvm::find(settingKeys, key);
          mask.settings.push_back(found - settingKeys.begin());
          if (found == settingKeys.end()) {
            settingKeys.push_back(std::move(key));
            settings.push_back(std::move(params));
          }
        }
      }

    // The remark is emitted once every solve has succeeded, so an error
    // from one doesn't interleave with it.
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "guide store: shape " << shapeIndex(shape) << " degree " << top
       << " positions " << formatPoint(released.numPositions) << " settings "
       << settings.size();
    if (links)
      for (auto [index, params] : llvm::enumerate(settings))
        printSetting(os, "  ", index, params);
    for (const FamilyMask &mask : masks) {
      std::string ends = std::to_string(mask.degree) + " in " +
                         formatLayout(mask.lin) + " out " +
                         formatLayout(mask.lout);
      os << "\n  family " << ends << " settings " << mask.settings.size();
      if (!solve)
        continue;
      FlatPlanUnit stand =
          lns::standIn(released, mask.degree, mask.lin, mask.lout);
      SmallVector<Layout> seed =
          lns::seedAlphabet(mask.lin, mask.lout, stand.getNumPositions());
      for (size_t setting : mask.settings) {
        lns::PathPricing &pricing = lns::pricingAt(
            setup, settings[setting], pathRelayoutKey, pathTermKey);
        [[maybe_unused]] auto start = std::chrono::steady_clock::now();
        // A family solve refines over injective layouts only, as the
        // guide store's refinement rounds do.
        FailureOr<lns::Widened> widened = lns::widenPath(
            stand, seed, pricing,
            lns::PathBudget{std::nullopt, /*maxReplicated=*/0}, widenRounds,
            /*first=*/std::nullopt, pathPrune, pathTables);
        if (failed(widened))
          return failure();
        LLVM_DEBUG(llvm::dbgs()
                   << "refine " << ends << " setting " << setting << ": "
                   << std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start)
                          .count()
                   << " s\n");
        os << "\n  refine " << ends << " setting " << setting << ": ";
        if (!widened->solution.placed) {
          os << "no plan";
          continue;
        }
        os << "layouts " << widened->layouts << " rounds " << widened->rounds
           << " cost " << formatLatency(widened->firstCost) << " -> "
           << formatLatency(widened->solution.cost);
      }
    }
    kernel.emitRemark() << text;
    return success();
  }

  // `setting <index>: bandwidth [...] latency [...]` on a new line after
  // `indent`.
  static void printSetting(llvm::raw_ostream &os, StringRef indent,
                           size_t index, const MeshCostParams &params) {
    os << "\n" << indent << "setting " << index << ": bandwidth [";
    llvm::interleave(
        params.bandwidth, os,
        [&](double bandwidth) { os << llvm::formatv("{0:f3}", bandwidth); },
        " ");
    os << "] latency [";
    llvm::interleave(params.roundLatency, os, " ");
    os << "]";
  }

  lns::StoreOptions storeOptions() const {
    lns::StoreOptions options;
    options.embedded = embedded;
    options.rounds = rounds;
    options.samples = samples;
    options.widenRounds = widenRounds;
    options.verifyScratch = verifyScratch;
    options.prune = pathPrune;
    options.relayoutKey = pathRelayoutKey;
    options.tables = pathTables;
    options.termKey = pathTermKey;
    return options;
  }

  // The top-degree pool of the unit's shape: its member count after each
  // round, then printMembers.
  LogicalResult printPool(DistributedKernelOp kernel, const FlatPlanUnit &unit,
                          const CostSetup &setup) {
    FlatPlanUnit released = lns::releasedUnit(unit);
    lns::ShapeKey shape = lns::shapeKeyOf(released);
    size_t top = released.maskDigits.size();
    FailureOr<lns::PoolBuild> build =
        lns::buildTopPool(released, setup, storeOptions());
    if (failed(build))
      return failure();

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "guide store: shape " << shapeIndex(shape) << " degree " << top
       << " positions " << formatPoint(released.numPositions) << " settings "
       << build->settings.size() << " solves " << build->solves;
    for (size_t round = 1; round <= rounds; ++round)
      os << "\n  round " << round << ": members "
         << llvm::count_if(build->roundOf,
                           [&](size_t joined) { return joined <= round; });
    if (failed(printMembers(os, "  ", released, shape, setup, *build)))
      return failure();
    kernel.emitRemark() << text;
    return success();
  }

  // Every degree's pool of the unit's shape, from the top down, each under a
  // header with its build's counts and, with `links`, the settings its
  // refinement ran at (printMembers).
  LogicalResult printDegrees(DistributedKernelOp kernel,
                             const FlatPlanUnit &unit, const CostSetup &setup) {
    FlatPlanUnit released = lns::releasedUnit(unit);
    lns::ShapeKey shape = lns::shapeKeyOf(released);
    size_t top = released.maskDigits.size();
    FailureOr<lns::PoolsBuild> build =
        lns::buildPools(released, setup, storeOptions());
    if (failed(build))
      return failure();

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "guide store: shape " << shapeIndex(shape) << " degree " << top
       << " positions " << formatPoint(released.numPositions);
    for (size_t degree = top; degree >= 1; --degree) {
      const lns::PoolBuild &pool = build->degrees[degree - 1];
      os << "\n  degree " << degree << " projected " << pool.projected
         << " members " << pool.pool.getMembers().size() << " settings "
         << pool.settings.size() << " solves " << pool.solves;
      if (links)
        for (auto [index, params] : llvm::enumerate(pool.settings))
          printSetting(os, "    ", index, params);
      if (failed(printMembers(os, "    ", released, shape, setup, pool)))
        return failure();
    }
    kernel.emitRemark() << text;
    return success();
  }

  // Prints `build`'s pool, every line after `indent`:
  // - each member with the round that admitted it;
  // - how many of the members, offered again at every slot permutation to a
  //   copy of the pool, join it (none should);
  // - every member ranked on the degree's first family mask at the median
  //   link, re-priced through its materialized plan at its ranked placement
  //   and at every other, with the scratch IR verified.
  LogicalResult printMembers(llvm::raw_ostream &os, StringRef indent,
                             const FlatPlanUnit &released,
                             const lns::ShapeKey &shape, const CostSetup &setup,
                             const lns::PoolBuild &build) {
    const lns::Pool &pool = build.pool;
    size_t degree = pool.getDegree();
    for (auto [index, member] : llvm::enumerate(pool.getMembers()))
      os << "\n"
         << indent << "member " << index << " round " << build.roundOf[index]
         << ": " << lns::formatPlan(member);

    // Every member at every slot permutation offered again, to a copy of the
    // pool: none may join, since each equals a member up to a permutation.
    lns::Pool offered = pool;
    size_t tried = 0, readmitted = 0;
    for (size_t member = 0; member < pool.getMembers().size(); ++member) {
      SmallVector<size_t> slots = llvm::to_vector(llvm::seq<size_t>(0, degree));
      do {
        ++tried;
        readmitted += offered.admit(pool.placed(member, slots));
      } while (std::next_permutation(slots.begin(), slots.end()));
    }
    os << "\n" << indent << "readmitted " << readmitted << " of " << tried;

    auto [lin, lout] = lns::familyMasks(released, degree).front();
    FlatPlanUnit stand = lns::standIn(released, degree, lin, lout);
    lns::PathPricing &pricing = lns::pricingAt(
        setup, lns::linkSettings(setup, shape, degree, lin, lout, 0).front(),
        pathRelayoutKey, pathTermKey);
    assert(pricing.query.getScratchVerification() &&
           "the build restores the scratch verification");
    FailureOr<SmallVector<lns::RankedMember>> ranking =
        pool.ranked(stand, pricing, pool.getMembers().size(), pathTables);
    if (failed(ranking))
      return failure();
    // A placement's price term by term.
    auto reprice = [&](size_t member,
                       ArrayRef<size_t> slots) -> FailureOr<double> {
      FailureOr<PlacedFlatPlan> materialized =
          materializeFlatPlan(stand, pool.placed(member, slots));
      if (failed(materialized))
        return failure();
      FailureOr<lns::FlatPlanPrice> price =
          lns::priceFlatPlan(pricing.query, *materialized);
      if (failed(price))
        return failure();
      return price->total;
    };
    for (auto [rank, ranked] : llvm::enumerate(*ranking)) {
      FailureOr<double> price = reprice(ranked.member, ranked.slots);
      if (failed(price))
        return failure();
      if (!lns::pricesAgree(ranked.price, *price))
        return stand.op->emitError()
               << "member " << ranked.member << " placed on in "
               << formatLayout(lin) << " out " << formatLayout(lout)
               << " costs " << llvm::formatv("{0:f6}", ranked.price)
               << " ranked but " << llvm::formatv("{0:f6}", *price)
               << " term by term";
      os << "\n"
         << indent << "ranked " << rank << " member " << ranked.member
         << " slots [";
      llvm::interleave(ranked.slots, os, " ");
      os << "] cost " << formatLatency(ranked.price) << " reprice "
         << formatLatency(*price);
      // Every placement of the member, re-priced the same way, so a test can
      // check that the ranking kept the cheapest.
      SmallVector<size_t> slots = llvm::to_vector(llvm::seq<size_t>(0, degree));
      do {
        FailureOr<double> placementPrice = reprice(ranked.member, slots);
        if (failed(placementPrice))
          return failure();
        os << "\n" << indent << "  placement [";
        llvm::interleave(slots, os, " ");
        os << "] reprice " << formatLatency(*placementPrice);
      } while (std::next_permutation(slots.begin(), slots.end()));
    }
    return success();
  }

  // Prints the unit's guide alphabet at the median link within `cap` (the
  // unit's degree when negative), from its shape's pools, built once per
  // shape:
  // - its size, its parts' sizes and its ends;
  // - every embedded member with its map, its ranked cost and its materialized
  //   plan priced again (a disagreement is an error);
  // - under each embedded member, every injective map of its slots into the
  //   unit's mask digits, enumerated here and priced the same way;
  // - every layout with the first part that gave it, in the order own,
  //   embedded (lower degree first), gathered.
  // The parts are computed again here to label the layouts; it is an error if
  // their sizes disagree with the alphabet's.
  LogicalResult printAlphabet(DistributedKernelOp kernel,
                              const FlatPlanUnit &unit,
                              const CostSetup &setup) {
    FlatPlanUnit released = lns::releasedUnit(unit);
    lns::ShapeKey shape = lns::shapeKeyOf(released);
    size_t index = shapeIndex(shape);
    size_t degree = unit.maskDigits.size();
    size_t unitCap = cap < 0 ? degree : static_cast<size_t>(cap);
    lns::StoreOptions options = storeOptions();
    lns::PathPricing &pricing = lns::pricingAt(
        setup, lns::atMedianLink(meshCostParamsFromPhysicalMesh(setup.mesh)),
        pathRelayoutKey, pathTermKey);

    // A unit with an empty mask reads no pool, so none is built for it.
    lns::PoolsBuild emptyPools;
    const lns::PoolsBuild *pools = &emptyPools;
    if (degree > 0) {
      if (shapePools.size() <= index)
        shapePools.resize(index + 1);
      if (!shapePools[index]) {
        FailureOr<lns::PoolsBuild> build =
            lns::buildPools(released, setup, options);
        if (failed(build))
          return failure();
        shapePools[index] = std::move(*build);
      }
      pools = &*shapePools[index];
    }
    FailureOr<lns::GuideAlphabet> alphabet =
        lns::guideAlphabet(*pools, unit, pricing, unitCap, options);
    if (failed(alphabet))
      return failure();

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "guide store: shape " << index << " degree " << degree << " cap "
       << unitCap << " layouts " << alphabet->layouts.size() << " own "
       << alphabet->own << " gathered " << alphabet->gathered << " in "
       << formatLayout(unit.lin) << " out " << formatLayout(unit.lout);

    // Each layout's part, the first to give it in the order printed.
    std::map<Layout, std::string> partOf;
    auto record = [&](ArrayRef<Layout> layouts, StringRef part) {
      for (const Layout &layout : layouts)
        partOf.insert({layout, part.str()});
    };
    // A part computed again here whose size disagrees with the alphabet's.
    auto mismatch = [&](StringRef part, size_t counted, size_t again) {
      return unit.op->emitError()
             << "the guide alphabet counts " << counted << " " << part
             << " layouts but they are " << again << " computed again";
    };
    if (degree == 0) {
      record(alphabet->layouts, "own");
    } else {
      FailureOr<SmallVector<Layout>> own =
          lns::ownAlphabet(pools->degrees[degree - 1].pool, unit, pricing,
                           options.topMembers, pathTables);
      if (failed(own))
        return failure();
      if (own->size() != alphabet->own)
        return mismatch("own", alphabet->own, own->size());
      record(*own, "own");
    }
    // A materialized plan's price term by term.
    auto reprice = [&](const FlatPlan &plan) -> FailureOr<double> {
      FailureOr<PlacedFlatPlan> materialized = materializeFlatPlan(unit, plan);
      if (failed(materialized))
        return failure();
      FailureOr<lns::FlatPlanPrice> price =
          lns::priceFlatPlan(pricing.query, *materialized);
      if (failed(price))
        return failure();
      return price->total;
    };
    for (auto [lower, count] : alphabet->embeddedPerDegree) {
      os << "\n  embedded " << lower << ": layouts " << count;
      const lns::Pool &pool = pools->degrees[lower - 1].pool;
      FailureOr<SmallVector<lns::EmbeddedMember>> members =
          lns::embedded(pool, unit, pricing, options.embedded, pathTables);
      if (failed(members))
        return failure();
      for (const lns::EmbeddedMember &member : *members) {
        FailureOr<double> price =
            reprice(pool.placed(member.member, member.slots, degree));
        if (failed(price))
          return failure();
        if (!lns::pricesAgree(member.price, *price))
          return unit.op->emitError()
                 << "member " << member.member << " of degree " << lower
                 << " embedded costs " << llvm::formatv("{0:f6}", member.price)
                 << " ranked but " << llvm::formatv("{0:f6}", *price)
                 << " term by term";
        os << "\n  embedded " << lower << " member " << member.member
           << " digits [";
        llvm::interleave(member.slots, os, " ");
        os << "] cost " << formatLatency(member.price) << " reprice "
           << formatLatency(*price);
        // Every injective map of the member's slots, as the distinct
        // `lower`-digit prefixes of the permutations of the unit's mask
        // digits, so a test can check that the ranking kept the cheapest.
        SmallVector<size_t> digits =
            llvm::to_vector(llvm::seq<size_t>(0, degree));
        SmallVector<size_t> previous;
        do {
          ArrayRef<size_t> slots = ArrayRef(digits).take_front(lower);
          if (slots == ArrayRef(previous))
            continue;
          previous.assign(slots.begin(), slots.end());
          FailureOr<double> placementPrice =
              reprice(pool.placed(member.member, slots, degree));
          if (failed(placementPrice))
            return failure();
          os << "\n    placement [";
          llvm::interleave(slots, os, " ");
          os << "] reprice " << formatLatency(*placementPrice);
        } while (std::next_permutation(digits.begin(), digits.end()));
      }
      SmallVector<Layout> layouts =
          lns::embeddedLayouts(pool, *members, degree);
      if (layouts.size() != count)
        return mismatch("embedded " + std::to_string(lower), count,
                        layouts.size());
      record(layouts, "embedded " + std::to_string(lower));
    }
    if (alphabet->gathered) {
      SmallVector<Layout> gathered =
          lns::gatheredEnds(unit.lin, unit.lout, unitCap);
      if (gathered.size() != alphabet->gathered)
        return mismatch("gathered", alphabet->gathered, gathered.size());
      record(gathered, "gathered");
    }
    for (const Layout &layout : alphabet->layouts) {
      auto found = partOf.find(layout);
      assert(found != partOf.end() && "every layout comes from a part");
      os << "\n  layout " << formatLayout(layout) << " " << found->second;
    }
    kernel.emitRemark() << text;
    return success();
  }

  // The unit's unreplicated tile times 2^`doublings` in bytes; no budget when
  // unset.
  static lns::PathBudget budgetOf(const FlatPlanUnit &unit,
                                  std::optional<int> doublings) {
    if (!doublings)
      return lns::PathBudget{};
    return lns::tileBudget(unit, *doublings);
  }

  // Builds each unit's mask frontier (lns::MaskFrontiers::get) within its
  // tile times 2^`doublings`, in `order`, and prints per unit, in module
  // order, its frontier's index (keys numbered in module order), whether
  // this unit built it and the solves the request ran. On a build it adds
  // the key's text, with `links` the settings, and each member with its
  // summary priced at its own setting and its plan materialized on this unit
  // and priced again term by term there; a disagreement is an error.
  //
  // Then every unit is priced from its frontier (MaskFrontiers::price, with
  // its check) at the median link, or with `own-links` at the mesh's own
  // links. With `frontier-references`, two references follow at the same
  // links, outside the frontiers so their counters don't see them: solvePath
  // over the frontier's alphabet on the unit within the budget, which no
  // member's price can lie below (an error otherwise), and the guide store's
  // level 1.
  LogicalResult printFrontiers(ArrayRef<DistributedKernelOp> kernels,
                               const CostSetup &setup,
                               std::optional<int> doublings) {
    SmallVector<PhysicalCommAxisType> physicalAxes =
        getPhysicalAxes(setup.mesh);
    std::vector<FlatPlanUnit> units;
    SmallVector<lns::PathBudget> budgets;
    SmallVector<std::optional<size_t>> keyIndices;
    SmallVector<std::optional<lns::FrontierKey>> keys;
    SmallVector<std::string> keyTexts;
    for (DistributedKernelOp kernel : kernels) {
      FailureOr<FlatPlanUnit> unit = readUnit(kernel);
      if (failed(unit))
        return failure();
      lns::PathBudget budget = budgetOf(*unit, doublings);
      std::optional<size_t> cap = lns::replicationCap(*unit, budget.maxBytes);
      std::optional<size_t> keyIndex;
      std::optional<lns::FrontierKey> key;
      if (cap) {
        key = lns::frontierKeyOf(*unit, *cap, physicalAxes);
        const auto *found = llvm::find(keyTexts, key->text);
        keyIndex = found - keyTexts.begin();
        if (found == keyTexts.end())
          keyTexts.push_back(key->text);
      }
      keys.push_back(std::move(key));
      budgets.push_back(budget);
      keyIndices.push_back(keyIndex);
      units.push_back(std::move(*unit));
    }

    MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
    MeshCostParams askedLinks = ownLinks ? machine : lns::atMedianLink(machine);
    lns::FrontierOptions frontierOptions;
    frontierOptions.samples = frontierSamples;
    frontierOptions.check = true;
    lns::MaskFrontiers frontiers(setup, storeOptions(), frontierOptions);
    SmallVector<std::string> texts(units.size());
    SmallVector<size_t> indices =
        llvm::to_vector(llvm::seq<size_t>(0, units.size()));
    if (order == "reverse")
      std::reverse(indices.begin(), indices.end());
    for (size_t index : indices) {
      const FlatPlanUnit &unit = units[index];
      const lns::PathBudget &budget = budgets[index];
      size_t built = frontiers.stats().frontiers;
      size_t solves = frontiers.stats().solves;
      FailureOr<const lns::MaskFrontier *> frontier =
          frontiers.get(unit, budget);
      if (failed(frontier))
        return failure();
      llvm::raw_string_ostream os(texts[index]);
      os << "guide store: frontier ";
      if (!*frontier) {
        os << "none budget " << *budget.maxBytes << " cap none solves 0";
        if (failed(printPrice(os, frontiers, setup, unit, budget, askedLinks,
                              nullptr, std::nullopt)))
          return failure();
        continue;
      }
      const lns::MaskFrontier &found = **frontier;
      bool builds = frontiers.stats().frontiers > built;
      os << *keyIndices[index] << " built " << builds << " budget "
         << (budget.maxBytes ? std::to_string(*budget.maxBytes) : "none")
         << " cap " << found.key.cap << " solves "
         << frontiers.stats().solves - solves;
      auto priceUnit = [&] {
        return printPrice(os, frontiers, setup, unit, budget, askedLinks,
                          &found, keys[index]);
      };
      if (!builds) {
        if (failed(priceUnit()))
          return failure();
        continue;
      }
      os << " settings " << found.settings.size() << " layouts "
         << found.alphabet.size() << " members " << found.members.size();
      for (StringRef line : llvm::split(found.key.text, '\n'))
        os << "\n  key " << line;
      // Each setting on the key's anonymous axes, so that frontiers solved
      // on units with other axes print alike.
      if (links)
        for (auto [setting, params] : llvm::enumerate(found.settings)) {
          std::vector<uint64_t> extents;
          std::vector<double> bandwidth;
          std::vector<int64_t> latency;
          for (size_t axis : found.key.axisOf) {
            extents.push_back(params.axisExtents[axis]);
            bandwidth.push_back(params.bandwidth[axis]);
            latency.push_back(params.roundLatency[axis]);
          }
          MeshCostParams anonymous(std::move(extents), std::move(bandwidth),
                                   std::move(latency), params.launchLatency);
          printSetting(os, "  ", setting, anonymous);
        }
      for (auto [memberIndex, member] : llvm::enumerate(found.members)) {
        const MeshCostParams &params = found.settings[member.setting];
        FailureOr<double> cost = lns::priceMember(member, params, unit.op);
        if (failed(cost))
          return failure();
        FlatPlan plan = lns::fromCanonicalSlots(member.plan, found.key);
        FailureOr<PlacedFlatPlan> materialized =
            materializeFlatPlan(unit, plan);
        if (failed(materialized))
          return failure();
        FailureOr<lns::FlatPlanPrice> reprice = lns::priceFlatPlan(
            lns::pricingAt(setup, params, pathRelayoutKey, pathTermKey).query,
            *materialized);
        if (failed(reprice))
          return failure();
        if (!lns::pricesAgree(*cost, reprice->total))
          return unit.op->emitError()
                 << "the frontier member " << lns::formatPlan(member.plan)
                 << " costs " << llvm::formatv("{0:f6}", *cost)
                 << " from its summary but "
                 << llvm::formatv("{0:f6}", reprice->total) << " term by term";
        os << "\n  member " << memberIndex << " setting " << member.setting
           << " cost " << formatLatency(*cost) << " reprice "
           << formatLatency(reprice->total) << " kernels "
           << formatLatency(member.kernels) << " relayouts "
           << member.relayouts.size() << " replication "
           << member.peak.replication << " bytes " << member.peak.bytes
           << " states " << member.states << " plan "
           << lns::formatPlan(member.plan);
      }
      if (failed(priceUnit()))
        return failure();
    }
    for (auto [kernel, text] : llvm::zip_equal(kernels, texts))
      DistributedKernelOp(kernel).emitRemark() << text;
    return success();
  }

  // Prints `unit`'s price from `frontiers` within `budget` at `links`, and
  // with a frontier (`key` the unit's own) and `frontier-references` the two
  // references at `links`; then the frontiers' counters.
  LogicalResult printPrice(llvm::raw_ostream &os, lns::MaskFrontiers &frontiers,
                           const CostSetup &setup, const FlatPlanUnit &unit,
                           const lns::PathBudget &budget,
                           const MeshCostParams &links,
                           const lns::MaskFrontier *frontier,
                           const std::optional<lns::FrontierKey> &key) {
    FailureOr<lns::FrontierPrice> price = frontiers.price(unit, budget, links);
    if (failed(price))
      return failure();
    os << "\n  price ";
    if (price->plan)
      os << "member " << *price->member << " cost "
         << formatLatency(price->cost) << " reprice "
         << formatLatency(*price->reprice) << " replication "
         << price->peak.replication << " bytes " << price->peak.bytes
         << " plan " << lns::formatPlan(*price->plan);
    else
      os << "no plan";
    if (frontier && frontierReferences) {
      lns::PathPricing &pricing =
          lns::pricingAt(setup, links, pathRelayoutKey, pathTermKey);
      FailureOr<lns::Solution> solution =
          lns::solvePath(lns::onCanonicalSlots(unit, *key), frontier->alphabet,
                         pricing, budget, pathPrune, pathTables);
      if (failed(solution))
        return failure();
      os << "\n  solve "
         << (solution->placed ? formatLatency(solution->cost) : "no plan");
      if (price->plan && !solution->placed)
        return unit.op->emitError()
               << "the frontier prices the unit at "
               << llvm::formatv("{0:f6}", price->cost)
               << " but a full solve over its alphabet finds no plan";
      if (!price->plan && solution->placed)
        return unit.op->emitError()
               << "the frontier prices no plan for the unit but a full solve "
                  "over its alphabet finds one at "
               << llvm::formatv("{0:f6}", solution->cost);
      if (price->plan && price->cost < solution->cost &&
          !lns::pricesAgree(price->cost, solution->cost))
        return unit.op->emitError()
               << "the frontier prices the unit at "
               << llvm::formatv("{0:f6}", price->cost)
               << ", below a full solve over its alphabet at "
               << llvm::formatv("{0:f6}", solution->cost);
      FailureOr<lns::GuideStore *> store =
          lns::GuideStore::get(unit, setup, storeOptions());
      if (failed(store))
        return failure();
      FailureOr<lns::Priced> levelOne =
          (*store)->price(unit, pricing, budget, /*level=*/1);
      if (failed(levelOne))
        return failure();
      os << "\n  level1 "
         << (levelOne->plan ? formatLatency(levelOne->cost) : "no plan");
    }
    lns::FrontierStats stats = frontiers.stats();
    os << "\n  totals solves " << stats.solves << " prices " << stats.prices
       << " memo-hits " << stats.memoHits << " checks " << stats.checks
       << " run-keys " << stats.runColumns.runKeys << " columns-priced "
       << stats.runColumns.columnsPriced << " columns-reused "
       << stats.runColumns.columnsReused;
    return success();
  }

  // Prices every unit's mask from its shape's guide store, at every level up
  // to `level`, each from its own price call, within each unit's unreplicated
  // tile times 2^`doublings` (no budget when unset). Units are priced in
  // `order` but their remarks are emitted in module order, and shapes are
  // numbered in module order, so the two orders print the same unless a price
  // depends on which unit built its store. Every plan is materialized and
  // priced again term by term; a disagreement is an error.
  LogicalResult printPrices(ArrayRef<DistributedKernelOp> kernels,
                            const CostSetup &setup,
                            std::optional<int> doublings) {
    std::vector<FlatPlanUnit> units;
    SmallVector<size_t> shapeIndices;
    for (DistributedKernelOp kernel : kernels) {
      FailureOr<FlatPlanUnit> unit = readUnit(kernel);
      if (failed(unit))
        return failure();
      shapeIndices.push_back(
          shapeIndex(lns::shapeKeyOf(lns::releasedUnit(*unit))));
      units.push_back(std::move(*unit));
    }
    MeshCostParams machine = meshCostParamsFromPhysicalMesh(setup.mesh);
    lns::PathPricing &pricing =
        lns::pricingAt(setup, ownLinks ? machine : lns::atMedianLink(machine),
                       pathRelayoutKey, pathTermKey);
    lns::StoreOptions options = storeOptions();

    SmallVector<std::string> texts(units.size());
    SmallVector<size_t> indices =
        llvm::to_vector(llvm::seq<size_t>(0, units.size()));
    if (order == "reverse")
      std::reverse(indices.begin(), indices.end());
    for (size_t index : indices) {
      const FlatPlanUnit &unit = units[index];
      FailureOr<lns::GuideStore *> store =
          lns::GuideStore::get(unit, setup, options);
      if (failed(store))
        return failure();
      int64_t tile = lns::unreplicatedTile(unit);
      lns::PathBudget budget = budgetOf(unit, doublings);
      std::optional<size_t> cap = lns::replicationCap(unit, budget.maxBytes);

      llvm::raw_string_ostream os(texts[index]);
      os << "guide store: shape " << shapeIndices[index] << " degree "
         << unit.maskDigits.size() << " tile " << tile << " budget "
         << (budget.maxBytes ? std::to_string(*budget.maxBytes) : "none")
         << " cap " << (cap ? std::to_string(*cap) : "none");
      for (unsigned priceLevel = 0; priceLevel <= level; ++priceLevel) {
        FailureOr<lns::Priced> priced =
            (*store)->price(unit, pricing, budget, priceLevel);
        if (failed(priced))
          return failure();
        os << "\n  level " << priceLevel;
        if (!priced->plan) {
          os << " no plan";
          continue;
        }
        FailureOr<PlacedFlatPlan> materialized =
            materializeFlatPlan(unit, *priced->plan);
        if (failed(materialized))
          return failure();
        FailureOr<lns::FlatPlanPrice> reprice =
            lns::priceFlatPlan(pricing.query, *materialized);
        if (failed(reprice))
          return failure();
        if (!lns::pricesAgree(priced->cost, reprice->total))
          return unit.op->emitError()
                 << "the level " << priceLevel << " plan "
                 << lns::formatPlan(*priced->plan) << " costs "
                 << llvm::formatv("{0:f6}", priced->cost) << " priced but "
                 << llvm::formatv("{0:f6}", reprice->total) << " term by term";
        os << " cost " << formatLatency(priced->cost) << " reprice "
           << formatLatency(reprice->total) << " replication "
           << priced->peakReplication << " bytes " << priced->peakBytes
           << " states " << priced->states << " plan "
           << lns::formatPlan(*priced->plan);
      }
    }
    for (auto [kernel, text] : llvm::zip_equal(kernels, texts))
      DistributedKernelOp(kernel).emitRemark() << text;
    return success();
  }

  // A charge's value: six significant digits, so small per-byte rates keep
  // their precision.
  static auto formatValue(double value) { return llvm::format("%.6g", value); }

  // A mask digit's cell, `<input>-><output>`, `-` for nothing held.
  static std::string formatCell(const lns::Cell &cell) {
    auto entry = [](std::optional<Position> position) {
      return position ? std::to_string(*position) : std::string("-");
    };
    return entry(cell.first) + "->" + entry(cell.second);
  }

  static void printCharge(llvm::raw_ostream &os, const lns::Charge &charge,
                          StringRef bytesName) {
    os << " launches " << formatValue(charge.launches) << " rounds "
       << formatValue(charge.rounds) << " " << bytesName << " "
       << formatValue(charge.bytes);
  }

  // Reads each unit through one charge store (lns::ChargeStore) on the
  // search's machine, in `order`, and prints per unit, in module order:
  // - its (shape, degree)'s witnesses on the first unit read of it;
  // - the base cases on the first unit whose reading or cells used them: the
  //   witnessed cells' for F, then the unit's unwitnessed cells';
  // - its cells and its estimate on the median link, or with `own-links` on
  //   each mask digit's own;
  // - with `frontier-references`, its mask frontier's price at the same links
  //   within its tile times 2^`doublings` (0 when unset).
  // A totals remark on the module gives the store's counters.
  LogicalResult printCharges(ModuleOp moduleOp,
                             ArrayRef<DistributedKernelOp> kernels,
                             const CostSetup &setup,
                             std::optional<int> doublings) {
    std::vector<FlatPlanUnit> units;
    SmallVector<lns::ShapeKey> unitShapes;
    for (DistributedKernelOp kernel : kernels) {
      FailureOr<FlatPlanUnit> unit = readUnit(kernel);
      if (failed(unit))
        return failure();
      lns::ShapeKey shape = lns::shapeKeyOf(lns::releasedUnit(*unit));
      shapeIndex(shape);
      unitShapes.push_back(std::move(shape));
      units.push_back(std::move(*unit));
    }
    FailureOr<lns::DigitProgram> program = lns::DigitProgram::build(moduleOp);
    if (failed(program))
      return failure();
    lns::Machine machine = lns::Machine::build(
        *findUniquePhysicalMesh(moduleOp), *program, lns::MachineOptions{});
    // Base cases widen as far as the search's default unit budget, or
    // `tile-doublings` when given.
    lns::ChargeStore store(
        setup, machine, storeOptions(),
        doublings.value_or(GuideUnitOptions{}.budgetDoublings));
    MeshCostParams params = meshCostParamsFromPhysicalMesh(setup.mesh);
    MeshCostParams links = ownLinks ? params : lns::atMedianLink(params);
    lns::FrontierOptions frontierOptions;
    frontierOptions.samples = frontierSamples;
    frontierOptions.check = true;
    lns::MaskFrontiers frontiers(setup, storeOptions(), frontierOptions);

    std::set<std::pair<std::string, size_t>> printedDegrees;
    std::set<std::pair<std::string, lns::Cell>> printedBases;
    SmallVector<std::string> texts(units.size());
    SmallVector<size_t> indices =
        llvm::to_vector(llvm::seq<size_t>(0, units.size()));
    if (order == "reverse")
      std::reverse(indices.begin(), indices.end());
    for (size_t index : indices) {
      const FlatPlanUnit &unit = units[index];
      const std::string &shape = unitShapes[index].text;
      size_t degree = unit.maskDigits.size();
      FailureOr<std::optional<lns::UnitCharges>> charges = store.read(unit);
      if (failed(charges))
        return failure();
      llvm::raw_string_ostream os(texts[index]);
      os << "guide store: charges shape " << shapeIndex(unitShapes[index])
         << " degree " << degree << " tile " << lns::unreplicatedTile(unit);
      const lns::ChargeStore::DegreeReading *degreeRead =
          store.degreeReading(shape, degree);
      if (!degreeRead) {
        os << " unreadable";
        continue;
      }
      const lns::ChargeStore::DegreeReading &read = *degreeRead;
      const lns::Reading &reading = read.reading;
      os << " witnesses " << read.witnesses.size() << " factor "
         << formatValue(reading.factor) << " kernel-per-tile-byte "
         << formatValue(reading.kernelPerTileByte);

      SmallVector<lns::Cell> usedBases;
      if (printedDegrees.insert({shape, degree}).second)
        for (const lns::Witness &witness : read.witnesses) {
          os << "\n  witness " << formatLayout(witness.lin) << " -> "
             << formatLayout(witness.lout) << " tile " << witness.tile
             << " kernel "
             << formatLatency(witness.kernelPerTileByte * witness.tile)
             << " relayouts " << formatLatency(witness.relayoutSeconds)
             << " unshared-launches " << formatValue(witness.unsharedLaunches);
          for (auto [digit, charge] : llvm::enumerate(witness.digits)) {
            lns::Cell cell{witness.lin[digit], witness.lout[digit]};
            os << "\n    digit " << digit << " cell " << formatCell(cell);
            printCharge(os, charge, "bytes-per-tile-byte");
            usedBases.push_back(cell);
          }
        }
      if (*charges)
        for (const lns::UnitCharges::Digit &digit : (*charges)->digits)
          if (digit.base)
            usedBases.push_back(digit.cell);
      for (const lns::Cell &cell : usedBases) {
        if (!printedBases.insert({shape, cell}).second)
          continue;
        const lns::Witness *base = store.baseCase(shape, cell);
        os << "\n  base " << formatCell(cell);
        // A cell with no base case even widened.
        if (!base) {
          os << " no plan";
          continue;
        }
        os << " tile " << base->tile;
        if (base->doublings)
          os << " doublings " << base->doublings;
        os << " relayouts " << formatLatency(base->relayoutSeconds);
        printCharge(os, base->digits.front(), "bytes-per-tile-byte");
      }

      // A cell with no base case even widened leaves the unit without an
      // estimate.
      if (!*charges) {
        os << "\n  unreadable";
        continue;
      }
      for (auto [digitIndex, digit] : llvm::enumerate((*charges)->digits)) {
        os << "\n  cell " << digitIndex << " " << formatCell(digit.cell) << " "
           << (digit.base ? "base" : "seen");
        printCharge(os, digit.charge, "bytes");
        os << " link class " << machine.digitLevel[digit.meshDigit];
      }
      double exposed =
          store.exposed(**charges, [&](unsigned meshDigit) -> lns::Link {
            return ownLinks ? machine.link(meshDigit) : machine.medianLink();
          });
      os << "\n  estimate kernel " << formatLatency((*charges)->kernel)
         << " exposed " << formatLatency(exposed);
      if (frontierReferences) {
        FailureOr<lns::FrontierPrice> price = frontiers.price(
            unit, lns::tileBudget(unit, doublings.value_or(0)), links);
        if (failed(price))
          return failure();
        os << "\n  frontier "
           << (price->plan ? formatLatency(price->cost) : "no plan");
      }
    }
    for (auto [kernel, text] : llvm::zip_equal(kernels, texts))
      DistributedKernelOp(kernel).emitRemark() << text;
    const lns::ChargeStats &stats = store.stats();
    moduleOp.emitRemark() << "guide store: charges totals readings "
                          << stats.readings << " witnesses " << stats.witnesses
                          << " base-cases " << stats.baseCases << " solves "
                          << stats.solves << " reads " << stats.reads
                          << " seeds-without-plan " << stats.seedsWithoutPlan
                          << " unreadable " << stats.unreadable;
    DEBUG_WITH_TYPE("charge-store",
                    llvm::dbgs() << "charge store: built in "
                                 << stats.buildSeconds << " s, guide stores in "
                                 << stats.storeSeconds << " s\n");
    return success();
  }

  SmallVector<lns::ShapeKey> shapes;
  // Per shape index, its pools once a unit of that shape has built them.
  std::vector<std::optional<lns::PoolsBuild>> shapePools;
  // The `prune`, `relayout-key`, `tables` and `term-key` options, parsed.
  PathPrune pathPrune = PathPrune::On;
  RelayoutKey pathRelayoutKey = RelayoutKey::On;
  TableReuse pathTables = TableReuse::On;
  TermKey pathTermKey = TermKey::On;
};

} // namespace

} // namespace mlir::enzyme::distributed
