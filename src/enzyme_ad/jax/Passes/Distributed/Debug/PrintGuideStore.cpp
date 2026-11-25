#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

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
    if (stage != "family") {
      moduleOp.emitError() << "unknown `stage` '" << stage
                           << "': expected `family`";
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
      ok &= succeeded(flatUnit) &&
            succeeded(printFamily(unit, *flatUnit, *setup));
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
      for (auto [index, params] : llvm::enumerate(settings)) {
        os << "\n  setting " << index << ": bandwidth [";
        llvm::interleave(
            params.bandwidth, os,
            [&](double bandwidth) { os << llvm::formatv("{0:f3}", bandwidth); },
            " ");
        os << "] latency [";
        llvm::interleave(params.roundLatency, os, " ");
        os << "]";
      }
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

  SmallVector<lns::ShapeKey> shapes;
};

} // namespace

} // namespace mlir::enzyme::distributed
