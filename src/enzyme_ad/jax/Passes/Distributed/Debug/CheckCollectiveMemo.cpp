#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveMemo.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_CHECKCOLLECTIVEMEMOPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct CheckCollectiveMemoPass
    : public impl::CheckCollectiveMemoPassBase<CheckCollectiveMemoPass> {
  using CheckCollectiveMemoPassBase::CheckCollectiveMemoPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(module);
    if (failed(physicalMesh)) {
      // findUniquePhysicalMesh already emitted a diagnostic.
      signalPassFailure();
      return;
    }
    SmallVector<PhysicalCommAxisType> meshAxisTypes;
    for (Attribute axisAttr : physicalMesh->getAxesAttr())
      meshAxisTypes.push_back(
          cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue()));
    MeshCostParams params = meshCostParamsFromPhysicalMesh(*physicalMesh);
    CollectiveMemo memo(getCostCache(module.getContext()),
                        physicalMesh->getDeviceTarget().str());

    module.walk([&](DistributedCollectiveOp collective) {
      std::string failureReason;
      std::optional<CollectivePlan> collectivePlan =
          planCollective(collective, meshAxisTypes, params, failureReason);
      if (!collectivePlan) {
        ++numUnplannable;
        collective->emitRemark()
            << "check-collective-memo: no plan (" << failureReason << ")";
        return;
      }
      const NormalizedCollective &normalized = collectivePlan->normalized;
      int64_t planned = collectivePlan->totalDuration();

      Mask mask = maskFromNormalized(normalized);
      CostBinding binding = bindingOf(normalized, params);
      bool greedyClass = isGreedyClass(mask);
      std::optional<int64_t> priced =
          memo.price(mask, binding, normalized.payloadBytes);
      ++numChecked;
      ++(greedyClass ? numGreedyClass : numFrontierClass);
      if (!priced) {
        ++numMismatches;
        collective->emitRemark()
            << "check-collective-memo: mismatch, the memo has no price for a "
               "plan of "
            << planned << " ns";
        return;
      }
      double error = planned == 0
                         ? (*priced == 0 ? 0.0 : 1.0)
                         : static_cast<double>(*priced - planned) / planned;
      bool mismatch = std::abs(error) > tolerance;
      numMismatches += mismatch;
      if (!mismatch && !reportAll)
        return;
      std::string errorText;
      llvm::raw_string_ostream(errorText) << llvm::format("%.6f", error);
      collective->emitRemark()
          << "check-collective-memo: " << (mismatch ? "mismatch " : "")
          << "key=" << canonical(mask)
          << " class=" << (greedyClass ? "greedy" : "frontier")
          << " plan=" << planned << " memo=" << *priced
          << " relative-error=" << errorText;
    });

    const CollectiveMemo::Stats &stats = memo.stats();
    numMemoHits += stats.hits;
    numMemoBuilds += stats.builds;
    numBuiltPlans += stats.builtPlans;
    largestFrontier.updateMax(stats.largestFrontier);
    markAllAnalysesPreserved();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
