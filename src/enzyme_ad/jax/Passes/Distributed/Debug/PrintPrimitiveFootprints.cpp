#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"

#include <algorithm>
#include <cmath>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTPRIMITIVEFOOTPRINTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The kinds whose atoms may span axes and are not priced as one progression.
bool isPerAtomKind(llvm::StringRef kind) {
  return kind == "collective-permute" || kind == "swap" ||
         kind == "local-slice";
}

struct PrintPrimitiveFootprintsPass
    : public impl::PrintPrimitiveFootprintsPassBase<
          PrintPrimitiveFootprintsPass> {
  using PrintPrimitiveFootprintsPassBase::PrintPrimitiveFootprintsPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (axes.size() != extents.size()) {
      module.emitError("axes and extents must have the same length");
      return signalPassFailure();
    }

    if (axes.empty()) {
      module.emitError("at least one atom is required");
      return signalPassFailure();
    }
    for (size_t i = 0; i < axes.size(); ++i)
      if (axes[i] < 0 || extents[i] < 1) {
        module.emitError("axes must be non-negative and extents positive");
        return signalPassFailure();
      }

    if (!strides.empty() && strides.size() != axes.size()) {
      module.emitError("strides needs one entry per atom");
      return signalPassFailure();
    }
    if (llvm::any_of(strides, [](int64_t stride) { return stride < 1; })) {
      module.emitError("strides must be positive");
      return signalPassFailure();
    }

    // The mesh's axes: as many as the first per-axis list given has, else
    // enough for the atoms.
    size_t numAxes = !bandwidths.empty()    ? bandwidths.size()
                     : !axisExtents.empty() ? axisExtents.size()
                                            : topologies.size();
    std::vector<StepAtom> atoms;
    for (size_t i = 0; i < axes.size(); ++i) {
      uint64_t stride = strides.empty() ? 1 : strides[i];
      atoms.push_back({static_cast<size_t>(axes[i]), i,
                       static_cast<uint64_t>(extents[i]), stride});
      if (bandwidths.empty() && axisExtents.empty() && topologies.empty())
        numAxes = std::max(numAxes, static_cast<size_t>(axes[i]) + 1);
    }
    if ((!bandwidths.empty() && bandwidths.size() != numAxes) ||
        (!axisExtents.empty() && axisExtents.size() != numAxes) ||
        (!topologies.empty() && topologies.size() != numAxes)) {
      module.emitError(
          "bandwidths, axis-extents and topologies need one entry per axis");
      return signalPassFailure();
    }
    if (!isPerAtomKind(kind))
      for (const StepAtom &atom : atoms)
        if (atom.axis != atoms.front().axis) {
          module.emitError("'") << kind << "' atoms must share one axis";
          return signalPassFailure();
        }
    for (const StepAtom &atom : atoms)
      if (atom.axis >= numAxes) {
        module.emitError("atom axis outside the mesh");
        return signalPassFailure();
      }

    // An axis whose extent is not given is just large enough for its widest
    // atom, the largest stride * extent.
    std::vector<uint64_t> meshExtents(numAxes, 1);
    if (!axisExtents.empty())
      meshExtents.assign(axisExtents.begin(), axisExtents.end());
    else
      for (const StepAtom &atom : atoms)
        meshExtents[atom.axis] =
            std::max(meshExtents[atom.axis], atom.stride * atom.extent);
    for (const StepAtom &atom : atoms)
      if (atom.stride * atom.extent > meshExtents[atom.axis]) {
        module.emitError("atom stride * extent exceeds its axis's extent");
        return signalPassFailure();
      }
    MeshCostParams params(
        std::move(meshExtents),
        bandwidths.empty()
            ? std::vector<double>(numAxes, MeshCostParams::kDefaultBandwidth)
            : std::vector<double>(bandwidths.begin(), bandwidths.end()),
        std::vector<int64_t>(numAxes, std::llround(latency)),
        MeshCostParams::kDefaultLaunchLatency);
    for (auto [axis, name] : llvm::enumerate(topologies)) {
      std::optional<AxisTopology> topology = parseAxisTopology(name);
      if (!topology) {
        module.emitError("unknown topology '") << name << "'";
        return signalPassFailure();
      }
      params.topology[axis] = *topology;
    }
    // A ring or line footprint prices its atoms as one progression (R2).
    if (!isPerAtomKind(kind) &&
        params.topology[atoms.front().axis] != AxisTopology::Switch &&
        !isContiguousRun(atoms)) {
      module.emitError("atoms on a ring or line axis must form a contiguous "
                       "run of strides");
      return signalPassFailure();
    }

    PrimitiveStep step;
    if (kind == "all-reduce") {
      step = allReduceFootprint(atoms, payloadBytes, params);
    } else if (kind == "reduce-scatter") {
      step = reduceScatterFootprint(atoms, payloadBytes, params);
    } else if (kind == "all-gather") {
      step = allGatherFootprint(atoms, payloadBytes, params);
    } else if (kind == "all-to-all") {
      step = allToAllFootprint(atoms, payloadBytes, params);
    } else if (kind == "collective-permute") {
      if (changedFractions.size() != atoms.size()) {
        module.emitError(
            "collective-permute needs one changed fraction per atom");
        return signalPassFailure();
      }
      step = permuteFootprint(
          atoms,
          std::vector<double>(changedFractions.begin(), changedFractions.end()),
          payloadBytes, params);
    } else if (kind == "swap") {
      step = swapFootprint(atoms, payloadBytes, params);
    } else if (kind == "local-slice") {
      step = localSliceFootprint(atoms, payloadBytes, payloadBytes, params);
    } else {
      module.emitError("unknown primitive kind '") << kind << "'";
      return signalPassFailure();
    }
    module.emitRemark() << describeStep(step)
                        << "algorithm: " << toString(step.algorithm);
    markAllAnalysesPreserved();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
