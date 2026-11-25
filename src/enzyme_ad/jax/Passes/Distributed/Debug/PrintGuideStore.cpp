#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <chrono>
#include <cmath>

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
    if (stage != "family" && stage != "pool" && stage != "degrees") {
      moduleOp.emitError() << "unknown `stage` '" << stage
                           << "': expected `family`, `pool` or `degrees`";
      return signalPassFailure();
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

    bool ok = true;
    for (DistributedKernelOp unit : units) {
      FailureOr<FlatPlanUnit> flatUnit = readUnit(unit);
      ok &=
          succeeded(flatUnit) &&
          succeeded(stage == "family" ? printFamily(unit, *flatUnit, *setup)
                    : stage == "pool" ? printPool(unit, *flatUnit, *setup)
                                      : printDegrees(unit, *flatUnit, *setup));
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
        lns::PathPricing &pricing = lns::pricingAt(setup, settings[setting]);
        auto start = std::chrono::steady_clock::now();
        // A family solve refines over injective layouts only, as the
        // guide store's refinement rounds do.
        FailureOr<lns::Widened> widened = lns::widenPath(
            stand, seed, pricing,
            lns::PathBudget{std::nullopt, /*maxReplicated=*/0}, widenRounds);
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
    options.rounds = rounds;
    options.samples = samples;
    options.widenRounds = widenRounds;
    options.verifyScratch = verifyScratch;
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
        setup, lns::linkSettings(setup, shape, degree, lin, lout, 0).front());
    assert(pricing.query.getScratchVerification() &&
           "the build restores the scratch verification");
    FailureOr<SmallVector<lns::RankedMember>> ranking =
        pool.ranked(stand, pricing, pool.getMembers().size());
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

  SmallVector<lns::ShapeKey> shapes;
};

} // namespace

} // namespace mlir::enzyme::distributed
