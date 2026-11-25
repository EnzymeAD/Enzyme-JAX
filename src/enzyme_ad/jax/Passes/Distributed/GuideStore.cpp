#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SetupStates.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>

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
    std::string key = meshParamsKey(params);
    if (llvm::is_contained(keys, key))
      return;
    keys.push_back(std::move(key));
    settings.push_back(std::move(params));
  };

  Link median = medianLink(machine);
  MeshCostParams atMedian = machine;
  llvm::fill(atMedian.bandwidth, median.bandwidth);
  llvm::fill(atMedian.roundLatency, std::llround(median.roundLatency));
  add(std::move(atMedian));

  // The machine's prime mesh digits, each by its physical axis, so an axis
  // with more digits is drawn more often.
  SmallVector<size_t> digitAxes;
  for (size_t axis = 0; axis < machine.numAxes(); ++axis)
    for ([[maybe_unused]] uint64_t prime :
         getPrimeFactors(machine.axisExtents[axis]))
      digitAxes.push_back(axis);
  for (size_t sample = 0; sample < samples; ++sample) {
    // llvm::hash_value isn't stable across runs; the digest is.
    std::string seedText = shape.text + "\ndegree " + std::to_string(degree) +
                           "\nin " + formatLayout(lin) + " out " +
                           formatLayout(lout) + "\nsample " +
                           std::to_string(sample);
    uint64_t seed;
    [[maybe_unused]] bool malformed =
        StringRef(sha256Hex(seedText)).take_front(16).getAsInteger(16, seed);
    assert(!malformed && "a SHA-256 digest is hex");
    std::mt19937_64 random(seed);
    MeshCostParams drawn = machine;
    for (size_t axis = 0; axis < machine.numAxes(); ++axis) {
      if (machine.axisExtents[axis] < 2)
        continue;
      // A plain modulus rather than std::uniform_int_distribution, whose
      // output differs between standard libraries.
      size_t from = digitAxes[random() % digitAxes.size()];
      drawn.bandwidth[axis] = machine.bandwidth[from];
      drawn.roundLatency[axis] = machine.roundLatency[from];
    }
    add(std::move(drawn));
  }
  return settings;
}

namespace {

// A PathPricing on a clone of the setup's mesh, in a module it owns. The
// module is declared first so it outlives the pricing.
struct OwnedPathPricing {
  OwnedPathPricing(const CostSetup &setup, const MeshCostParams &params,
                   std::shared_ptr<TermPricer> termPricer)
      : module(ModuleOp::create(
            UnknownLoc::get(PhysicalMeshOp(setup.mesh).getContext()))),
        pricing(cloneInto(*module, setup), params, std::move(termPricer)) {}

  static CostSetup cloneInto(ModuleOp module, const CostSetup &setup) {
    OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
    CostSetup owned = setup;
    owned.mesh = cast<PhysicalMeshOp>(builder.clone(*setup.mesh));
    return owned;
  }

  OwningOpRef<ModuleOp> module;
  PathPricing pricing;
};

} // namespace

PathPricing &pricingAt(const CostSetup &setup, const MeshCostParams &params) {
  std::string key = "path pricing\n" + termPricerKey(setup) + "\nsetting " +
                    meshParamsKey(params);
  // Taken before getOrCreate, which holds the lock getTermPricer takes.
  std::shared_ptr<TermPricer> termPricer =
      getTermPricer(setup, /*dumpKernelModulesTo=*/"");
  std::shared_ptr<void> state =
      getSetupStates(PhysicalMeshOp(setup.mesh).getContext())
          .getOrCreate(key, [&]() -> std::shared_ptr<void> {
            return std::make_shared<OwnedPathPricing>(setup, params,
                                                      termPricer);
          });
  return static_cast<OwnedPathPricing *>(state.get())->pricing;
}

} // namespace mlir::enzyme::distributed::lns
