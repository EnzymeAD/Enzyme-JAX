#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"

#include "llvm/ADT/StringMap.h"

#include <map>
#include <tuple>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_FREEZECONTRACTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// One declared digit placed on the physical mesh: `extent` positions of
// physical axis `physicalAxis`, `stride` apart within that axis.
struct PhysicalDigit {
  unsigned physicalAxis;
  uint64_t extent;
  uint64_t stride;
};

// A value's pinned digits: per dimension, major-first.
using Layout = SmallVector<SmallVector<PhysicalDigit>>;

// The stretch [low, high) of its Shardy axis that an axis reference covers,
// in strides within that axis. A sub-axis "x":(m)k is the k-sized digit of
// x's major-first reshape whose more major digits have product m (its
// pre-size).
std::pair<uint64_t, uint64_t> getCoveredStretch(mlir::sdy::AxisRefAttr ref,
                                                uint64_t axisExtent) {
  mlir::sdy::SubAxisInfoAttr subAxis = ref.getSubAxisInfo();
  if (!subAxis)
    return {1, axisExtent};
  uint64_t high = axisExtent / subAxis.getPreSize();
  return {high / subAxis.getSize(), high};
}

// Maps `sharding`, declared on a value of type `type`, onto physical axes of
// extents `physicalExtents` that number `physicalDeviceCount` devices
// row-major. Returns each dimension's digits major-first, or emits a
// diagnostic through `emitError` and fails.
//
// Shardy numbers a mesh's devices row-major over its axes too, so both meshes
// are factorings of one device id:
// - each Shardy axis is cut at the borders of the parts the sharding names,
//   so each part is a run of atoms (applyCutsSorted);
// - the atoms, major-first over all axes, are aligned with the physical axes
//   (alignExtents);
// - a part pins the aligned pieces of its atoms, and fails if one of them is
//   an indivisible mixed-radix unit.
// A fully replicated sharding names no mesh axis, so its mesh is not read.
FailureOr<Layout> mapShardingOntoPhysicalMesh(
    mlir::sdy::TensorShardingAttr sharding, RankedTensorType type,
    ArrayRef<uint64_t> physicalExtents, uint64_t physicalDeviceCount,
    Operation *symbolScope, function_ref<InFlightDiagnostic()> emitError) {
  auto reject = [&](const Twine &reason) {
    emitError() << reason;
    return failure();
  };
  if (!type.hasStaticShape())
    return reject("a frozen value needs a static shape");
  for (auto [dimension, dimensionSharding] :
       llvm::enumerate(sharding.getDimShardings()))
    if (!dimensionSharding.getIsClosed())
      return reject("dimension " + Twine(dimension) +
                    " is open (unconstrained); an open dimension in a "
                    "declared sharding is not supported yet");
  if (!sharding.getUnreducedAxes().empty())
    return reject("unreduced_axes are not supported");
  Layout layout(type.getRank());
  if (sharding.isFullyReplicated())
    return layout;

  mlir::sdy::MeshAttr mesh = sharding.getMesh(symbolScope);
  if (!mesh.getDeviceIds().empty())
    return reject("a Shardy mesh with explicit device_ids is not supported");
  if (static_cast<uint64_t>(mesh.getTotalSize()) != physicalDeviceCount)
    return reject("the Shardy mesh has " + Twine(mesh.getTotalSize()) +
                  " devices but the PhysicalMesh has " +
                  Twine(physicalDeviceCount));

  llvm::StringMap<unsigned> axisIndexOf;
  for (auto [index, meshAxis] : llvm::enumerate(mesh.getAxes()))
    axisIndexOf[meshAxis.getName()] = index;
  auto stretchOf = [&](mlir::sdy::AxisRefAttr ref) {
    return getCoveredStretch(ref, mesh.getAxisSize(ref.getName()));
  };

  SmallVector<SmallVector<uint64_t>> cutsOf(mesh.getAxes().size());
  for (mlir::sdy::DimensionShardingAttr dimensionSharding :
       sharding.getDimShardings())
    for (mlir::sdy::AxisRefAttr ref : dimensionSharding.getAxes()) {
      auto [low, high] = stretchOf(ref);
      cutsOf[axisIndexOf.lookup(ref.getName())].append({low, high});
    }
  // Atoms of every Shardy axis, and where each axis's atoms start in the
  // concatenation that is aligned with the physical axes.
  SmallVector<SmallVector<axis::AxisAtom>> atomsOf;
  SmallVector<size_t> firstAtomOf;
  SmallVector<uint64_t> atomExtents;
  for (auto [meshAxis, cuts] : llvm::zip_equal(mesh.getAxes(), cutsOf)) {
    FailureOr<SmallVector<axis::AxisAtom>> atoms =
        axis::applyCutsSorted(meshAxis.getSize(), cuts);
    if (failed(atoms))
      return reject("the parts of Shardy axis \"" + meshAxis.getName() +
                    "\" in the sharding do not nest");
    firstAtomOf.push_back(atomExtents.size());
    for (axis::AxisAtom atom : *atoms)
      atomExtents.push_back(atom.extent);
    atomsOf.push_back(std::move(*atoms));
  }
  // The pieces of each atom, major-first. An indivisible piece is null.
  SmallVector<SmallVector<std::optional<PhysicalDigit>>> piecesOf(
      atomExtents.size());
  for (const axis::ExtentPiece &piece :
       axis::alignExtents(atomExtents, physicalExtents)) {
    for (const axis::SplitExtentSlice &atomSlice : piece.lhs) {
      std::optional<PhysicalDigit> digit;
      if (piece.aligned())
        digit = {static_cast<unsigned>(piece.rhs.front().extentIdx),
                 atomSlice.subExtent, piece.rhs.front().stride};
      piecesOf[atomSlice.extentIdx].push_back(digit);
    }
  }

  for (auto [dimension, dimensionSharding] :
       llvm::enumerate(sharding.getDimShardings())) {
    uint64_t shardedExtent = 1;
    for (mlir::sdy::AxisRefAttr ref : dimensionSharding.getAxes()) {
      unsigned axisIndex = axisIndexOf.lookup(ref.getName());
      auto [low, high] = stretchOf(ref);
      axis::AtomRange atoms =
          axis::getFactorAtomRange(atomsOf[axisIndex], high / low, low);
      size_t first = firstAtomOf[axisIndex] + atoms.first;
      for (size_t atom = first; atom < first + atoms.count; ++atom)
        for (std::optional<PhysicalDigit> digit : piecesOf[atom]) {
          if (!digit)
            return reject("dimension " + Twine(dimension) +
                          " is sharded by a part of Shardy axis \"" +
                          ref.getName() +
                          "\" that is not a digit of one physical axis");
          layout[dimension].push_back(*digit);
          shardedExtent *= digit->extent;
        }
    }
    if (type.getDimSize(dimension) % shardedExtent != 0)
      return reject("dimension " + Twine(dimension) + " of size " +
                    Twine(type.getDimSize(dimension)) +
                    " is not divisible by its sharding of " +
                    Twine(shardedExtent));
  }
  return layout;
}

// Builds the axis metadata of the pins at a single insertion point at the
// start of main's body: one GetPhysicalMeshAxes, one axis.factor per distinct
// physical digit (shared between pins) and fresh device-local axes.
class PinBuilder {
public:
  PinBuilder(OpBuilder &builder, Location loc, PhysicalMeshOp physicalMesh)
      : builder(builder),
        physicalAxes(
            buildGetPhysicalMeshAxes(builder, loc, physicalMesh).getAxes()) {}

  // The partitioning axes of a value of `type` laid out as `layout`: per
  // dimension its digits major-first, then one device-local factor for the
  // rest. New ops take `loc`, the location of the pinned value.
  SmallVector<Value> buildGroups(RankedTensorType type, const Layout &layout,
                                 Location loc) {
    SmallVector<Value> groups;
    for (auto [dimensionSize, dimensionDigits] :
         llvm::zip_equal(type.getShape(), layout)) {
      SmallVector<Value> factors;
      uint64_t localExtent = dimensionSize;
      for (const PhysicalDigit &digit : dimensionDigits) {
        factors.push_back(getPhysicalFactor(digit, loc));
        localExtent /= digit.extent;
      }
      if (localExtent > 1) {
        auto local = builder.create<DeviceLocalAxisOp>(loc, localExtent);
        factors.push_back(axis::viewAxisAsFactor(local, builder, loc));
      }
      groups.push_back(axis::viewFactorsAsProduct(factors, builder, loc));
    }
    return groups;
  }

private:
  Value getPhysicalFactor(const PhysicalDigit &digit, Location loc) {
    Value &factor = physicalFactors[std::make_tuple(
        digit.physicalAxis, digit.extent, digit.stride)];
    if (!factor)
      factor = builder.create<axis::AxisFactorOp>(
          loc, physicalAxes[digit.physicalAxis], digit.extent, digit.stride);
    return factor;
  }

  OpBuilder &builder;
  ValueRange physicalAxes;
  std::map<std::tuple<unsigned, uint64_t, uint64_t>, Value> physicalFactors;
};

// Pins main's declared argument and result layouts behind reshard points;
// see FreezeContractsPass in Passes.td.
struct FreezeContractsPass
    : public impl::FreezeContractsPassBase<FreezeContractsPass> {
  using FreezeContractsPassBase::FreezeContractsPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    // A module without a single func.func main is left for ConvertMain to
    // reject.
    FindMainFunctionAnalysis mainAnalysis(moduleOp);
    if (!mainAnalysis.isValid())
      return;
    func::FuncOp main = mainAnalysis.getMainFuncOp();
    if (!main || main.isExternal())
      return;

    // The declared sharding of each value; null without one, and for a
    // scalar, which has no layout to keep.
    auto declaredShardings =
        [](TypeRange types, function_ref<DictionaryAttr(unsigned)> attrsOf) {
          SmallVector<mlir::sdy::TensorShardingAttr> shardings;
          for (auto [index, type] : llvm::enumerate(types)) {
            DictionaryAttr attrs = attrsOf(index);
            auto tensorType = dyn_cast<RankedTensorType>(type);
            shardings.push_back(
                attrs && tensorType && tensorType.getRank() > 0
                    ? attrs.getAs<mlir::sdy::TensorShardingAttr>(
                          mlir::sdy::kShardingAttr)
                    : nullptr);
          }
          return shardings;
        };
    SmallVector<mlir::sdy::TensorShardingAttr> argumentShardings =
        declaredShardings(main.getArgumentTypes(), [&](unsigned index) {
          return main.getArgAttrDict(index);
        });
    SmallVector<mlir::sdy::TensorShardingAttr> resultShardings =
        declaredShardings(main.getResultTypes(), [&](unsigned index) {
          return main.getResultAttrDict(index);
        });
    auto isDeclared = [](mlir::sdy::TensorShardingAttr sharding) {
      return static_cast<bool>(sharding);
    };
    if (llvm::none_of(argumentShardings, isDeclared) &&
        llvm::none_of(resultShardings, isDeclared))
      return;

    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(moduleOp);
    if (failed(physicalMesh))
      return signalPassFailure();
    SmallVector<PhysicalCommAxisType> physicalAxes;
    SmallVector<uint64_t> physicalExtents;
    for (Attribute axisAttr : physicalMesh->getAxes()) {
      physicalAxes.push_back(
          cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue()));
      physicalExtents.push_back(physicalAxes.back().getExtent());
    }
    // Only a sharding that names a mesh axis is mapped onto the physical axes,
    // which must then number devices row-major in declaration order. Extent-1
    // axes hold no digit and have any id stride.
    auto namesMeshAxis = [](mlir::sdy::TensorShardingAttr sharding) {
      return sharding && !sharding.isFullyReplicated();
    };
    uint64_t physicalDeviceCount = 0;
    if (llvm::any_of(argumentShardings, namesMeshAxis) ||
        llvm::any_of(resultShardings, namesMeshAxis)) {
      SmallVector<uint64_t> extents, idStrides;
      for (PhysicalCommAxisType physicalAxis : physicalAxes) {
        if (physicalAxis.getExtent() == 1)
          continue;
        extents.push_back(physicalAxis.getExtent());
        idStrides.push_back(physicalAxis.getIdStride());
      }
      if (idStrides != axis::digitStrides(extents)) {
        physicalMesh->emitError()
            << "freezing a declared sharding needs physical axes whose id "
               "strides number devices row-major in declaration order";
        return signalPassFailure();
      }
      physicalDeviceCount = getDenseDeviceCount(physicalAxes);
    }

    // Every declared layout is mapped before the IR changes, so a rejection
    // leaves main as it was.
    auto mapDeclared =
        [&](ArrayRef<mlir::sdy::TensorShardingAttr> shardings, TypeRange types,
            StringRef kind) -> FailureOr<SmallVector<std::optional<Layout>>> {
      SmallVector<std::optional<Layout>> layouts(shardings.size());
      for (auto [index, sharding, type] : llvm::enumerate(shardings, types)) {
        if (!sharding)
          continue;
        FailureOr<Layout> layout = mapShardingOntoPhysicalMesh(
            sharding, cast<RankedTensorType>(type), physicalExtents,
            physicalDeviceCount, main, [&] {
              InFlightDiagnostic diagnostic = main.emitError();
              diagnostic << "cannot freeze the declared sharding of " << kind
                         << " " << index << ": ";
              return diagnostic;
            });
        if (failed(layout))
          return failure();
        layouts[index] = std::move(*layout);
      }
      return layouts;
    };
    FailureOr<SmallVector<std::optional<Layout>>> argumentLayouts =
        mapDeclared(argumentShardings, main.getArgumentTypes(), "argument");
    if (failed(argumentLayouts))
      return signalPassFailure();
    FailureOr<SmallVector<std::optional<Layout>>> resultLayouts =
        mapDeclared(resultShardings, main.getResultTypes(), "result");
    if (failed(resultLayouts))
      return signalPassFailure();

    Block &entry = main.getBody().front();
    OpBuilder builder = OpBuilder::atBlockBegin(&entry);
    PinBuilder pins(builder, main.getLoc(), *physicalMesh);

    // Argument: %arg -> anchor -> reshard point -> every former use.
    for (auto [argument, layout] :
         llvm::zip_equal(main.getArguments(), *argumentLayouts)) {
      if (!layout)
        continue;
      auto type = cast<RankedTensorType>(argument.getType());
      Location loc = argument.getLoc();
      SmallVector<Value> groups = pins.buildGroups(type, *layout, loc);
      auto anchor =
          builder.create<AnchorPartitioningOp>(loc, type, argument, groups);
      Value body =
          buildReshardPointBreakingEveryDimension(builder, loc, anchor);
      argument.replaceAllUsesExcept(body, anchor);
    }

    // Result: value -> reshard point -> anchor -> return.
    auto returnOp = cast<func::ReturnOp>(entry.getTerminator());
    Location loc = returnOp.getLoc();
    SmallVector<std::optional<SmallVector<Value>>> resultGroups;
    for (auto [type, layout] :
         llvm::zip_equal(main.getResultTypes(), *resultLayouts)) {
      resultGroups.emplace_back();
      if (layout)
        resultGroups.back() =
            pins.buildGroups(cast<RankedTensorType>(type), *layout, loc);
    }
    OpBuilder returnBuilder(returnOp);
    for (auto [operand, groups] :
         llvm::zip_equal(returnOp->getOpOperands(), resultGroups)) {
      if (!groups)
        continue;
      Value broken = buildReshardPointBreakingEveryDimension(returnBuilder, loc,
                                                             operand.get());
      auto anchor = returnBuilder.create<AnchorPartitioningOp>(
          loc, broken.getType(), broken, *groups);
      operand.set(anchor);
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
