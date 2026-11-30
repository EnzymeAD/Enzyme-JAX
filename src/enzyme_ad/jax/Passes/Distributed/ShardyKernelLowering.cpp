#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"
#include "shardy/dialect/sdy/transforms/import/passes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

namespace {
using FactorsPerDim = llvm::SmallVector<
    llvm::SmallVector<mlir::TypedValue<axis::AxisFactorType>>>;

// A kernel's external interface is already in the local / maximally-sharded
// form. The temporary func.func we build for Shardy should therefore mirror the
// kernel ABI instead of inventing a second, synthetic ABI. Shardy itself is
// global-shape oriented, but it will work off the *same* tensor metadata we
// already carry on the kernel block arguments and yield values.
static bool isShardableFactor(mlir::TypedValue<axis::AxisFactorType> factor) {
  auto provenance = axis::getFactorProvenanceAxis(factor);
  assert(succeeded(provenance) &&
         "Expected factor to have a valid provenance axis");

  // Only physical mesh axes are shardable. Logical, replication and
  // device-local axes never participate in sharding lowering.
  return !isa<LogicalMeshAxisType, DeviceLocalAxisType, ReplicationAxisType>(
      (*provenance).getType());
}

static void
splitPartitioningAxesByShardability(DistributedKernelOp kernelOp,
                                    FactorsPerDim &shardableParts,
                                    FactorsPerDim &nonShardableParts) {
  shardableParts.clear();
  nonShardableParts.clear();

  for (auto [dim, partitioning] :
       llvm::enumerate(kernelOp.getPartitioningAxes())) {
    (void)dim;
    auto &shardable = shardableParts.emplace_back();
    auto &nonShardable = nonShardableParts.emplace_back();

    auto factorGroup =
        mlir::cast<mlir::TypedValue<axis::FactorGroupType>>(partitioning);
    auto factors = axis::getProductProvenanceFactors(factorGroup);
    if (failed(factors)) {
      continue;
    }

    for (mlir::TypedValue<axis::AxisFactorType> factor : *factors) {
      if (isShardableFactor(factor)) {
        shardable.push_back(factor);
      } else {
        nonShardable.push_back(factor);
      }
    }
  }
}

// The Shardy mesh a kernel is lowered against, plus how each of the kernel's
// partitioning-axis slots maps onto that mesh's axes.
//
// When every shardable factor comes from one physical mesh, the Shardy mesh is
// that physical mesh: each physical axis is split into "atoms" (Shardy axes)
// so that every factor is a whole number of atoms, and the device id Shardy
// sees (stablehlo.partition_id) is the real, row-major device id. Axes no
// factor uses stay in the mesh as replication, which Shardy leaves implicit.
// A slot then maps to the atoms of its shardable factors, major-first, which
// is also the order Shardy computes a dimension's tile index in.
//
// Otherwise (no shardable factor, or a mesh whose device ids aren't row-major)
// each slot is a single synthetic axis sized by its shardable parallelism.
struct KernelMesh {
  llvm::SmallVector<mlir::sdy::MeshAxisAttr> axes;
  llvm::SmallVector<llvm::SmallVector<mlir::sdy::AxisRefAttr>> slotAxes;

  bool isShardable(int64_t slot) const { return !slotAxes[slot].empty(); }
};

static KernelMesh
buildSyntheticKernelMesh(MLIRContext *ctx,
                         const FactorsPerDim &shardableParts) {
  KernelMesh mesh;
  for (auto [slot, factors] : llvm::enumerate(shardableParts)) {
    int64_t parallelism = 1;
    for (auto factor : factors) {
      parallelism *= axis::getFactorExtent(factor);
    }
    std::string name = ("a" + llvm::Twine(slot)).str();
    mesh.axes.push_back(mlir::sdy::MeshAxisAttr::get(ctx, name, parallelism));
    mesh.slotAxes.emplace_back();
    if (!factors.empty()) {
      mesh.slotAxes.back().push_back(mlir::sdy::AxisRefAttr::get(ctx, name));
    }
  }
  return mesh;
}

// Returns std::nullopt if the shardable factors aren't all physical factors of
// one mesh whose device ids are row-major over its axes (the numbering Shardy
// assumes), or if two factors overlap on one physical axis. `programMesh` is
// as for resolvePhysicalMesh.
static std::optional<KernelMesh>
buildPhysicalKernelMesh(DistributedKernelOp kernelOp,
                        const FactorsPerDim &shardableParts,
                        PhysicalMeshOp programMesh) {
  MLIRContext *ctx = kernelOp.getContext();
  PhysicalMeshOp meshOp;
  // Physical axis index -> the shardable factors on it.
  llvm::DenseMap<int64_t,
                 llvm::SmallVector<mlir::TypedValue<axis::AxisFactorType>>>
      factorsByAxis;
  for (const auto &factors : shardableParts) {
    for (auto factor : factors) {
      if (axis::getFactorExtent(factor) == 1) {
        continue;
      }
      auto provenance = axis::getFactorProvenanceAxis(factor);
      auto axisResult = dyn_cast<OpResult>(Value(*provenance));
      auto getAxes =
          axisResult ? dyn_cast<GetPhysicalMeshAxesOp>(axisResult.getOwner())
                     : GetPhysicalMeshAxesOp();
      if (!getAxes) {
        return std::nullopt;
      }
      FailureOr<PhysicalMeshOp> factorMesh = resolvePhysicalMesh(
          getAxes, getAxes.getPhysicalMeshAttr(), programMesh);
      if (failed(factorMesh) || (meshOp && *factorMesh != meshOp)) {
        return std::nullopt;
      }
      meshOp = *factorMesh;
      factorsByAxis[axisResult.getResultNumber()].push_back(factor);
    }
  }
  if (!meshOp) {
    return std::nullopt;
  }

  llvm::SmallVector<PhysicalCommAxisType> physicalAxes;
  for (Attribute axisAttr : meshOp.getAxesAttr()) {
    physicalAxes.push_back(
        cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue()));
  }
  int64_t suffixExtent = 1;
  for (auto axisType : llvm::reverse(physicalAxes)) {
    if (axisType.getIdStride() != suffixExtent) {
      return std::nullopt;
    }
    suffixExtent *= axisType.getExtent();
  }

  KernelMesh mesh;
  mesh.slotAxes.resize(shardableParts.size());
  llvm::DenseMap<Value, mlir::sdy::AxisRefAttr> atomOfFactor;
  for (auto [axisIndex, axisType] : llvm::enumerate(physicalAxes)) {
    auto factors = factorsByAxis.lookup(axisIndex);
    llvm::sort(factors, [](auto lhs, auto rhs) {
      return axis::getFactorStride(lhs) > axis::getFactorStride(rhs);
    });
    // Walk the axis major to minor, emitting an atom for each factor and for
    // each gap between factors (digits no factor uses).
    int64_t remaining = axisType.getExtent();
    int64_t atomCount = 0;
    auto addAtom = [&](int64_t extent) {
      std::string name =
          ("p" + llvm::Twine(axisIndex) + "_" + llvm::Twine(atomCount++)).str();
      mesh.axes.push_back(mlir::sdy::MeshAxisAttr::get(ctx, name, extent));
      return mlir::sdy::AxisRefAttr::get(ctx, name);
    };
    for (auto factor : factors) {
      int64_t extent = axis::getFactorExtent(factor);
      int64_t stride = axis::getFactorStride(factor);
      if (remaining % (extent * stride) != 0) {
        return std::nullopt;
      }
      if (remaining != extent * stride) {
        addAtom(remaining / (extent * stride));
      }
      atomOfFactor[factor] = addAtom(extent);
      remaining = stride;
    }
    if (remaining != 1) {
      addAtom(remaining);
    }
  }

  for (auto [slot, factors] : llvm::enumerate(shardableParts)) {
    for (auto factor : factors) {
      auto atom = atomOfFactor.find(factor);
      if (atom != atomOfFactor.end()) {
        mesh.slotAxes[slot].push_back(atom->second);
      }
    }
  }
  return mesh;
}

static KernelMesh buildKernelMesh(DistributedKernelOp kernelOp,
                                  const FactorsPerDim &shardableParts,
                                  PhysicalMeshOp programMesh) {
  if (auto physical =
          buildPhysicalKernelMesh(kernelOp, shardableParts, programMesh)) {
    return *physical;
  }
  return buildSyntheticKernelMesh(kernelOp.getContext(), shardableParts);
}

// Only a slot whose factors are genuinely shardable (see isShardableFactor)
// ever becomes Shardy-visible axis-refs: a slot that's purely
// DeviceLocal/Replication never needs cross-device identity, so it maps to no
// axes at all (rather than being named like any other slot). This keeps a local
// slot that has digits on some tensors but none on others (e.g. a slice's
// sliced-away dimension, extent 2 on the operand and 1 on the result) from
// looking like a genuine, unreconciled sharding conflict to Shardy's own
// legality checks.
static llvm::SmallVector<mlir::sdy::AxisRefAttr>
shardyAxisRefsForIndices(llvm::ArrayRef<int64_t> indices,
                         const KernelMesh &mesh) {
  llvm::SmallVector<mlir::sdy::AxisRefAttr> axisRefs;
  for (int64_t index : indices) {
    llvm::append_range(axisRefs, mesh.slotAxes[index]);
  }
  return axisRefs;
}

// Translates one distributed.indexed_tensor_sharding into a Shardy
// TensorShardingAttr bound to `meshName`; both attributes share the same
// partitioning-axis index space, so dim/unreduced indices translate directly.
static mlir::sdy::TensorShardingAttr
translateIndexedSharding(MLIRContext *ctx, StringRef meshName,
                         IndexedTensorShardingAttr indexed,
                         const KernelMesh &mesh) {
  llvm::SmallVector<mlir::sdy::DimensionShardingAttr> dimShardings;
  dimShardings.reserve(indexed.getDimPartitioningAxes().size());
  for (DenseI64ArrayAttr dimAxes : indexed.getDimPartitioningAxes()) {
    dimShardings.push_back(mlir::sdy::DimensionShardingAttr::get(
        ctx, shardyAxisRefsForIndices(dimAxes.asArrayRef(), mesh),
        /*is_closed=*/true));
  }

  llvm::SmallVector<mlir::sdy::AxisRefAttr> unreducedAxisRefs =
      shardyAxisRefsForIndices(indexed.getUnreducedAxes().asArrayRef(), mesh);

  // TODO: assumes SUM reduction (Shardy's default); revisit if
  // IndexedTensorShardingAttr ever gains a reduction-kind field.
  return mlir::sdy::TensorShardingAttr::get(ctx, meshName, dimShardings,
                                            /*replicated_axes=*/{},
                                            unreducedAxisRefs);
}

static mlir::sdy::TensorShardingPerValueAttr
translateIndexedShardingPerValue(MLIRContext *ctx, StringRef meshName,
                                 IndexedTensorShardingPerValueAttr perValue,
                                 const KernelMesh &mesh) {
  llvm::SmallVector<mlir::sdy::TensorShardingAttr> shardings;
  shardings.reserve(perValue.getShardings().size());
  for (IndexedTensorShardingAttr indexed : perValue.getShardings()) {
    shardings.push_back(translateIndexedSharding(ctx, meshName, indexed, mesh));
  }
  return mlir::sdy::TensorShardingPerValueAttr::get(ctx, shardings);
}

// Every genuinely shardable partitioning-axis index appearing in any value's
// dim_partitioning_axes or unreduced_axes; used to tell which axes are
// "visible" on the argument or result side of an op. Non-shardable indices
// are excluded for the same reason shardyAxisRefsForIndices drops them: they
// carry no cross-device identity worth comparing.
static llvm::SmallVector<int64_t>
collectAxisIndices(IndexedTensorShardingPerValueAttr perValue,
                   const KernelMesh &mesh) {
  if (!perValue) {
    return {};
  }
  llvm::SmallDenseSet<int64_t> seen;
  llvm::SmallVector<int64_t> indices;
  auto add = [&](int64_t index) {
    if (mesh.isShardable(index) && seen.insert(index).second) {
      indices.push_back(index);
    }
  };
  for (IndexedTensorShardingAttr indexed : perValue.getShardings()) {
    for (DenseI64ArrayAttr dimAxes : indexed.getDimPartitioningAxes()) {
      for (int64_t index : dimAxes.asArrayRef()) {
        add(index);
      }
    }
    for (int64_t index : indexed.getUnreducedAxes().asArrayRef()) {
      add(index);
    }
  }
  llvm::sort(indices);
  return indices;
}

// Partitioning axes that shard an op's operands but never reach its results
// (e.g. a matmul's contracting dimension): the op reduces these away locally,
// but Shardy's ConvertGlobalToLocal only accepts a sharded contracting dim if
// the op has an explicit sdy.all_reduce consumer over exactly those axes. See
// insertPlaceholderAllReduces, which satisfies that and is undone afterward.
//
// Only shardable axes are considered: a non-shardable slot "vanishing"
// between the argument and output sides (e.g. a local axis that has digits on
// an operand but none on the result) never actually reduced anything and needs
// no placeholder all-reduce.
static llvm::SmallVector<int64_t>
computeReductionAxes(IndexedTensorShardingPerValueAttr argumentShardings,
                     IndexedTensorShardingPerValueAttr outputShardings,
                     const KernelMesh &mesh) {
  llvm::SmallVector<int64_t> argAxes =
      collectAxisIndices(argumentShardings, mesh);
  llvm::SmallDenseSet<int64_t> visible;
  for (int64_t index : collectAxisIndices(outputShardings, mesh)) {
    visible.insert(index);
  }
  llvm::SmallVector<int64_t> reductionAxes;
  for (int64_t index : argAxes) {
    if (!visible.contains(index)) {
      reductionAxes.push_back(index);
    }
  }
  return reductionAxes;
}

// The dimensions of `op`'s first operand whose axes Shardy's
// ConvertGlobalToLocal concatenates, in this order, into the reduction axes it
// requires of the op's sdy.all_reduce user, or std::nullopt for an op it
// doesn't check this way. `operandSharding` is that operand's sharding. Per op
// kind (and the Shardy pattern it mirrors):
// - dot_general (StablehloDotGeneralOpPattern): the LHS contracting dimensions,
//   in the order the dimension numbers list them;
// - dot (StablehloDotOpPattern): the LHS's last dimension;
// - gather (StablehloGatherOpPattern): in ascending order, the operand's
//   trivial-slice dimensions: sharded over axes of total size > 1, slice size
//   1, and not a batching dimension.
static std::optional<llvm::SmallVector<int64_t>>
getShardyReductionDimensionOrder(Operation *op,
                                 IndexedTensorShardingAttr operandSharding,
                                 const KernelMesh &mesh) {
  if (!isa<stablehlo::DotGeneralOp, stablehlo::DotOp, stablehlo::GatherOp>(
          op)) {
    return std::nullopt;
  }
  // Earlier passes build each sharding from its value's type.
  assert(
      operandSharding.getDimPartitioningAxes().size() ==
          static_cast<size_t>(
              cast<RankedTensorType>(op->getOperand(0).getType()).getRank()) &&
      "first operand's sharding must have one entry per dimension");
  if (auto dotGeneral = dyn_cast<stablehlo::DotGeneralOp>(op)) {
    return llvm::to_vector(
        dotGeneral.getDotDimensionNumbers().getLhsContractingDimensions());
  }
  if (auto gather = dyn_cast<stablehlo::GatherOp>(op)) {
    auto meshAttr = mlir::sdy::MeshAttr::get(op->getContext(), mesh.axes);
    llvm::ArrayRef<int64_t> batchingDimensions =
        gather.getDimensionNumbers().getOperandBatchingDims();
    llvm::ArrayRef<int64_t> sliceSizes = gather.getSliceSizes();
    llvm::SmallVector<int64_t> trivialSliceDimensions;
    for (int64_t dimension : llvm::seq<int64_t>(0, sliceSizes.size())) {
      auto axes = shardyAxisRefsForIndices(
          operandSharding.getDimPartitioningAxes()[dimension].asArrayRef(),
          mesh);
      if (!axes.empty() && mlir::sdy::getTotalAxesSize(axes, meshAttr) > 1 &&
          sliceSizes[dimension] == 1 &&
          !llvm::is_contained(batchingDimensions, dimension)) {
        trivialSliceDimensions.push_back(dimension);
      }
    }
    return trivialSliceDimensions;
  }
  auto dot = cast<stablehlo::DotOp>(op);
  return llvm::SmallVector<int64_t>{dot.getLhs().getType().getRank() - 1};
}

// The reduction axes of `op`'s placeholder sdy.all_reduce, in the order
// ConvertGlobalToLocal compares them against. The comparison is an exact-match
// CHECK, so a different order aborts the compiler even when the set of axes is
// right. Each rule mirrors the Shardy pattern named for that op kind.
// - dot_general, dot, gather: the reduction slots found along the dimensions
//   getShardyReductionDimensionOrder gives, each dimension's slots in the order
//   its sharding lists them, which is how Shardy reads that dimension's axes.
// - convolution (StablehloConvolutionOpPattern): sorted by position in the
//   mesh, as Shardy sorts them.
// - anything else: ascending slot order, which nothing in Shardy checks.
// A reduction slot the dimension walk doesn't reach goes last, in ascending
// order. Shardy then either skips its check (every contracting dimension of a
// dot_general is unsharded, or a gather has no trivial-slice dimension) or
// fails it because the slot is missing from the axes it expects; the order of
// such slots never decides whether the check passes.
static llvm::SmallVector<mlir::sdy::AxisRefAttr> orderPlaceholderReductionAxes(
    Operation *op, IndexedTensorShardingPerValueAttr argumentShardings,
    llvm::ArrayRef<int64_t> reductionAxes, const KernelMesh &mesh) {
  // An op without argument shardings has no reduction axes.
  if (reductionAxes.empty()) {
    return {};
  }
  if (isa<stablehlo::ConvolutionOp>(op)) {
    auto axisRefs = shardyAxisRefsForIndices(reductionAxes, mesh);
    mlir::sdy::sortAndMergeAxes(
        axisRefs, mlir::sdy::MeshAttr::get(op->getContext(), mesh.axes));
    return axisRefs;
  }

  llvm::SmallVector<int64_t> orderedSlots;
  if (auto dimensions = getShardyReductionDimensionOrder(
          op, argumentShardings.getShardings()[0], mesh)) {
    IndexedTensorShardingAttr lhsSharding = argumentShardings.getShardings()[0];
    for (int64_t dimension : *dimensions) {
      for (int64_t slot :
           lhsSharding.getDimPartitioningAxes()[dimension].asArrayRef()) {
        if (llvm::is_contained(reductionAxes, slot) &&
            !llvm::is_contained(orderedSlots, slot)) {
          orderedSlots.push_back(slot);
        }
      }
    }
  }
  for (int64_t slot : reductionAxes) {
    if (!llvm::is_contained(orderedSlots, slot)) {
      orderedSlots.push_back(slot);
    }
  }
  return shardyAxisRefsForIndices(orderedSlots, mesh);
}

// Adds `extraAxisIndices` to `sharding`'s unreduced axes (no-op if empty),
// reduced by sum like the placeholder all_reduce insertPlaceholderAllReduces
// builds over them.
static mlir::sdy::TensorShardingAttr withAdditionalUnreducedAxes(
    MLIRContext *ctx, mlir::sdy::TensorShardingAttr sharding,
    llvm::ArrayRef<int64_t> extraAxisIndices, const KernelMesh &mesh) {
  if (extraAxisIndices.empty()) {
    return sharding;
  }
  llvm::SmallVector<mlir::sdy::AxisRefAttr> unreduced(
      sharding.getUnreducedAxes().begin(), sharding.getUnreducedAxes().end());
  llvm::append_range(unreduced,
                     shardyAxisRefsForIndices(extraAxisIndices, mesh));
  return sharding.replaceUnreducedAxes(unreduced, mlir::sdy::ReductionOp::SUM);
}

// Marks `op`'s own result sharding as unreduced along `reductionAxes` (so its
// operand-side sharded contracting dims are accepted by ConvertGlobalToLocal),
// then inserts a placeholder sdy.all_reduce consumer over `allReduceAxes`
// (the same axes as `reductionAxes`, in the order orderPlaceholderReductionAxes
// gives). This is the sole structural requirement Shardy imposes on a
// sharded-contracting op.
// This all_reduce is never meant to survive: it gets materialized into a real
// collective by ConvertGlobalToLocal, which stripPlaceholderAllReduces then
// removes, since the actual cross-device reduction is handled outside the
// kernel (by a distributed.Collective), not by Shardy.
static void insertPlaceholderAllReduces(
    MLIRContext *ctx, StringRef meshName, Operation *op,
    mlir::sdy::TensorShardingPerValueAttr baseResultShardings,
    llvm::ArrayRef<int64_t> reductionAxes,
    llvm::ArrayRef<mlir::sdy::AxisRefAttr> allReduceAxes,
    const KernelMesh &mesh) {
  if (reductionAxes.empty()) {
    op->setAttr("sdy.sharding", baseResultShardings);
    return;
  }

  llvm::SmallVector<mlir::sdy::TensorShardingAttr> opShardings;
  opShardings.reserve(baseResultShardings.getShardings().size());
  for (auto sharding : baseResultShardings.getShardings()) {
    opShardings.push_back(
        withAdditionalUnreducedAxes(ctx, sharding, reductionAxes, mesh));
  }
  op->setAttr("sdy.sharding",
              mlir::sdy::TensorShardingPerValueAttr::get(ctx, opShardings));

  OpBuilder builder(op);
  builder.setInsertionPointAfter(op);
  for (auto [result, outSharding] :
       llvm::zip_equal(op->getResults(), baseResultShardings.getShardings())) {
    // TODO: assumes SUM reduction (Shardy's default); revisit if
    // IndexedTensorShardingAttr ever gains a reduction-kind field.
    // `allReduceAxes` may be out of mesh order on purpose, to match the order
    // ConvertGlobalToLocal checks; the sdy.all_reduce verifier would reject
    // that, but the Shardy module is not verified on the default path.
    auto allReduce = builder.create<mlir::sdy::AllReduceOp>(
        op->getLoc(), result.getType(), result, allReduceAxes,
        mlir::sdy::ReductionOp::SUM, outSharding);
    result.replaceAllUsesExcept(allReduce.getResult(), allReduce);
  }
}

// Translates every distributed.ManualComputation in `shardyModule` into a real
// sdy.manual_computation. These are built by
// PerDeviceLowering around an op that a base case lowers.
//
// The op's argument_shardings, output_shardings and manual_axes are
// ODS-declared arguments stored under plain attribute names.
// constructShardyAttributes's generic walk scans for "distributed."-prefixed
// discardable attributes instead, so this runs as its own pass over the module.
// The two don't interact in either order, since their string keys never
// collide.
static void convertManualComputationsToShardy(ModuleOp shardyModule,
                                              StringRef meshName,
                                              const KernelMesh &mesh) {
  MLIRContext *ctx = shardyModule.getContext();

  // Collect first, then convert: converting erases each op and moves its
  // region, so mutating while walking would visit already-invalidated state.
  llvm::SmallVector<DistributedManualComputationOp> manualOps;
  shardyModule.getRegion().walk(
      [&](DistributedManualComputationOp op) { manualOps.push_back(op); });

  for (DistributedManualComputationOp manualOp : manualOps) {
    auto inShardings = translateIndexedShardingPerValue(
        ctx, meshName, manualOp.getArgumentShardings(), mesh);
    auto outShardings = translateIndexedShardingPerValue(
        ctx, meshName, manualOp.getOutputShardings(), mesh);

    llvm::SmallVector<StringAttr> manualAxes;
    manualAxes.reserve(manualOp.getManualAxes().size());
    for (int64_t index : manualOp.getManualAxes()) {
      for (mlir::sdy::AxisRefAttr ref : mesh.slotAxes[index]) {
        manualAxes.push_back(StringAttr::get(ctx, ref.getName()));
      }
    }

    OpBuilder builder(manualOp);
    auto sdyOp = builder.create<mlir::sdy::ManualComputationOp>(
        manualOp.getLoc(), manualOp.getResultTypes(), manualOp.getInputs(),
        inShardings.getShardings(), outShardings.getShardings(), manualAxes);

    sdyOp.getBody().takeBody(manualOp.getBody());

    // sdy.manual_computation requires an sdy.return terminator, not
    // distributed.DistributedYield.
    auto yieldOp =
        cast<DistributedYieldOp>(sdyOp.getBody().front().getTerminator());
    OpBuilder(yieldOp).create<mlir::sdy::ReturnOp>(yieldOp.getLoc(),
                                                   yieldOp.getReturns());
    yieldOp.erase();

    manualOp.replaceAllUsesWith(sdyOp.getResults());
    manualOp.erase();
  }
}

// Placeholder all_reduce ops (see insertPlaceholderAllReduces) get lowered by
// ConvertGlobalToLocal into real stablehlo.all_reduce collectives; strip
// those back out since a distributed kernel body must never itself contain a
// collective -- the actual cross-device reduction happens outside the kernel.
static void stripPlaceholderAllReduces(ModuleOp shardyModule) {
  llvm::SmallVector<stablehlo::AllReduceOp> allReduces;
  shardyModule.walk([&](stablehlo::AllReduceOp allReduce) {
    allReduces.push_back(allReduce);
  });
  for (auto allReduce : allReduces) {
    allReduce.getResult(0).replaceAllUsesWith(allReduce.getOperand(0));
    allReduce.erase();
  }
}

// The factors of `dimension` of a tensor declared with `sharding`, as the
// layout checks read them:
// - a shardable factor is physical, dividing the device's tile;
// - any other factor, except replication which takes no digit, is device-local,
//   staying on the device.
//
// The sdy.sharding can't show device-local factors, since they map to no mesh
// axis, so the factors are read from the declared sharding over the kernel's
// slots. A slot that isn't an axis.product has no shardable factors, as in
// splitPartitioningAxesByShardability.
static SlotFactors
getDeclaredDimensionFactors(IndexedTensorShardingAttr sharding,
                            int64_t dimension, DistributedKernelOp kernelOp) {
  SlotFactors dimensionFactors;
  for (int64_t slot :
       sharding.getDimPartitioningAxes()[dimension].asArrayRef()) {
    auto group = cast<TypedValue<axis::FactorGroupType>>(
        kernelOp.getPartitioningAxes()[slot]);
    auto factors = axis::getProductProvenanceFactors(group);
    if (failed(factors))
      continue;
    for (TypedValue<axis::AxisFactorType> factor : *factors) {
      auto provenance = axis::getFactorProvenanceAxis(factor);
      assert(succeeded(provenance) && "a factor has a provenance axis");
      int64_t extent = axis::getFactorExtent(factor);
      if (isShardableFactor(factor))
        dimensionFactors.push_back({SlotFactor::Kind::Physical, extent});
      else if (!isa<ReplicationAxisType>((*provenance).getType()))
        dimensionFactors.push_back({SlotFactor::Kind::DeviceLocal, extent});
    }
  }
  return dimensionFactors;
}

// The dimensions of a tensor declared with `sharding` that hold a mesh digit
// (see holdsDigit). This is the Shardy side's counterpart of the per-device
// pass's reading; it classifies factors by shardability, which is all the
// Shardy side knows.
[[maybe_unused]] static SmallVector<int64_t>
getHeldDimensions(IndexedTensorShardingAttr sharding,
                  DistributedKernelOp kernelOp) {
  SmallVector<int64_t> held;
  for (int64_t dimension = 0, rank = sharding.getDimPartitioningAxes().size();
       dimension < rank; ++dimension) {
    SlotFactors factors =
        getDeclaredDimensionFactors(sharding, dimension, kernelOp);
    if (holdsDigit(factors))
      held.push_back(dimension);
  }
  return held;
}

// The sharding a body op declares for its first result. The Shardy module's own
// sdy.sharding is built from it.
static IndexedTensorShardingAttr getDeclaredResultSharding(Operation *op) {
  auto outputs = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  assert(outputs && "the Shardy module's shardings come from this attribute");
  return outputs.getShardings().front();
}

// Shardy's ConvertGlobalToLocal gives an iota that is divided along its own
// dimension the offset of the device's contiguous block, read from a table
// indexed by stablehlo.partition_id. That offset is wrong when the dimension is
// interleaved, or on a synthetic mesh, whose partition_id isn't the device's
// real position. The per-device lowering sends every iota held along its own
// dimension to its base case before Shardy sees the kernel, so none remains in
// the Shardy module. Returns whether that holds.
[[maybe_unused]] static bool iotasAreLowerable(ModuleOp shardyModule,
                                               DistributedKernelOp kernelOp) {
  bool ok = true;
  shardyModule.walk([&](stablehlo::IotaOp iota) {
    // Only an iota with a sharding is lowered by Shardy as a sharded one.
    if (!mlir::sdy::getSharding(iota.getResult()))
      return;
    SmallVector<int64_t> held =
        getHeldDimensions(getDeclaredResultSharding(iota), kernelOp);
    ok &= !isIotaDimensionHeld(iota, held);
  });
  return ok;
}

// Shardy's ConvertGlobalToLocal lowers a constant by its sharding only when it
// is an sdy.constant, and a stablehlo.constant is only retyped, keeping the
// global literal. So every sharded splat (one whose local type differs from its
// global type) becomes an sdy.constant, which ConvertGlobalToLocal lowers to a
// local splat on any mesh and wherever it sits. A sharded dense literal never
// reaches here: it holds a mesh digit, so the per-device lowering lowers it
// with its base case or rejects it.
//
// The sdy.constant copies every attribute so ConvertGlobalToLocal can read its
// sdy.sharding; the constant ConvertGlobalToLocal emits in its place carries
// none of them.
static void convertConstantsToShardy(ModuleOp shardyModule,
                                     const KernelMesh &mesh) {
  auto shardyFunc = shardyModule.lookupSymbol<func::FuncOp>("kernel");
  assert(shardyFunc && "buildKernelBodyModule always builds @kernel");
  auto meshAttr =
      mlir::sdy::MeshAttr::get(shardyModule.getContext(), mesh.axes);
  llvm::SmallVector<stablehlo::ConstantOp> constants;
  shardyFunc.walk([&](stablehlo::ConstantOp constant) {
    mlir::sdy::TensorShardingAttr sharding =
        mlir::sdy::getSharding(constant.getResult());
    auto globalType = cast<RankedTensorType>(constant.getType());
    if (!sharding ||
        sharding.getLocalTensorType(globalType, meshAttr) == globalType)
      return;
    assert(constant.getValue().isSplat() &&
           "the per-device lowering lowers held dense constants itself");
    constants.push_back(constant);
  });
  for (stablehlo::ConstantOp constant : constants) {
    OpBuilder builder(constant);
    auto replacement = builder.create<mlir::sdy::ConstantOp>(
        constant.getLoc(), constant->getResultTypes(), ValueRange(),
        constant->getAttrs());
    constant.replaceAllUsesWith(replacement.getResult());
    constant.erase();
  }
}

/**
 * Constructs the Shardy sharding attributes for the module based on the
 * sharding factors per dimension.
 *
 * Shardy takes a flat number of shards per dimension, so it is handed only the
 * physical factors of each dimension's slot list and tiles the dimension as one
 * contiguous block over them, even where device-local factors sit between.
 * That is correct for an embarrassingly parallel op or an associative
 * reduction, since a device's tile enumerates the same elements in the same
 * order on both sides of the op. PerDeviceLowering establishes this: it leaves
 * Shardy only such relabel-invariant ops, and wraps the rest in manual
 * computations. Ops that depend on position (communication, slicing) must not
 * reach Shardy at a layout where it matters.
 */
static void constructShardyAttributes(DistributedKernelOp originalKernel,
                                      ModuleOp shardyModule,
                                      const KernelMesh &mesh) {
  MLIRContext *ctx = shardyModule.getContext();
  constexpr llvm::StringLiteral kMeshName = "mesh";

  // Later attributes reference this mesh by the axis names `mesh` assigns to
  // each partitioning-axis slot.
  OpBuilder meshBuilder(ctx);
  meshBuilder.setInsertionPointToStart(shardyModule.getBody());
  meshBuilder.create<mlir::sdy::MeshOp>(
      shardyModule.getLoc(), kMeshName,
      mlir::sdy::MeshAttr::get(ctx, mesh.axes));

  // Must run before the generic per-op walk below builds sdy.sharding_
  // constraint ops against any distributed.ManualComputation operand: a real
  // sdy.manual_computation's own in_shardings already establish its operand's
  // sharding directly, so there's nothing left for that walk to see once this
  // runs (it never looked at this op's attrs to begin with -- see this
  // function's own comment).
  convertManualComputationsToShardy(shardyModule, kMeshName, mesh);

  auto shardyFunc = shardyModule.lookupSymbol<func::FuncOp>("kernel");
  if (!shardyFunc) {
    shardyModule.emitError() << "missing shardy kernel wrapper function";
    return;
  }

  // Need to add attributes for the func arg, return shardings based on the
  // original kernel
  mlir::sdy::TensorShardingPerValueAttr argShardings =
      translateIndexedShardingPerValue(
          ctx, kMeshName, originalKernel.getArgumentShardings(), mesh);
  for (auto [argIndex, blockArg] : llvm::enumerate(shardyFunc.getArguments())) {
    mlir::sdy::setSharding(blockArg, argShardings.getSharding(argIndex));
  }

  mlir::sdy::TensorShardingPerValueAttr outputShardings =
      translateIndexedShardingPerValue(
          ctx, kMeshName, originalKernel.getOutputShardings(), mesh);
  for (auto [resultIndex, sharding] :
       llvm::enumerate(outputShardings.getShardings()))
    mlir::sdy::setFuncResultSharding(shardyFunc, resultIndex, sharding);

  // Every op in the body is annotated explicitly (no reliance on producer/
  // consumer sharding matching): output_shardings pins the op's own results
  // (with a placeholder all_reduce for any reduction axes -- see
  // insertPlaceholderAllReduces), argument_shardings pins each operand
  // independently via a per-use sharding_constraint, since Shardy has no
  // per-op operand-sharding concept.
  //
  // Collect the ops to process before mutating: insertPlaceholderAllReduces
  // inserts a new sdy.all_reduce op right after its target, and walking a
  // region while inserting into it is asking for trouble (the walk may end
  // up visiting the newly-inserted ops too), so mutation is done in a
  // separate pass over a fixed snapshot of operations instead.
  llvm::SmallVector<Operation *> opsToProcess;
  shardyModule.getRegion().walk([&](Operation *op) {
    if (op->hasAttr("distributed.argument_shardings") ||
        op->hasAttr("distributed.output_shardings")) {
      opsToProcess.push_back(op);
    }
  });

  for (Operation *op : opsToProcess) {
    auto argumentShardings =
        op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
            "distributed.argument_shardings");

    if (auto outputShardings =
            op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
                "distributed.output_shardings")) {
      auto baseResultShardings = translateIndexedShardingPerValue(
          ctx, kMeshName, outputShardings, mesh);
      auto reductionAxes =
          computeReductionAxes(argumentShardings, outputShardings, mesh);
      auto allReduceAxes = orderPlaceholderReductionAxes(op, argumentShardings,
                                                         reductionAxes, mesh);
      insertPlaceholderAllReduces(ctx, kMeshName, op, baseResultShardings,
                                  reductionAxes, allReduceAxes, mesh);
    }

    if (!argumentShardings) {
      continue;
    }
    OpBuilder opBuilder(op);
    for (auto [operandIndex, indexed] :
         llvm::enumerate(argumentShardings.getShardings())) {
      Value operand = op->getOperand(operandIndex);
      auto sharding = translateIndexedSharding(ctx, kMeshName, indexed, mesh);
      // ConvertGlobalToLocal rejects any surviving sharding_constraint op, and
      // ApplyShardingConstraintsPass only folds one away when its input has
      // no sharding of its own yet -- which is never true here, since the
      // operand's producer (or block arg) always already carries one. So we
      // only insert the constraint when it actually differs from what the
      // operand already has, keeping the common (already-consistent) case a
      // no-op.
      if (sharding == mlir::sdy::getSharding(operand)) {
        continue;
      }
      auto constraint = opBuilder.create<mlir::sdy::ShardingConstraintOp>(
          op->getLoc(), operand, sharding);
      op->setOperand(operandIndex, constraint.getResult());
    }
  }
}

// The bookkeeping step is intentionally small: once Shardy rewrites the
// temporary function, we only need to re-normalize the kernel's block argument
// tensor shapes for the axes whose shardability has just been lowered from the
// in-kernel partitioning basis.
static void updateKernelArgumentTypes(DistributedKernelOp kernelOp,
                                      FactorsPerDim &shardableFactors) {
  auto &entryBlock = kernelOp.getBody().front();
  auto argumentShardings = kernelOp.getArgumentShardings().getShardings();
  for (auto [argIndex, arg] : llvm::enumerate(entryBlock.getArguments())) {
    auto rankedType = dyn_cast<RankedTensorType>(arg.getType());
    if (!rankedType) {
      continue;
    }

    // A tensor dim's partitioning-axis indices (from argument_shardings) are
    // NOT the same as the dim's own index -- e.g. a dot_general operand's
    // contracting dim can be partitioning-axis 3 while its own tensor dim is
    // 0 -- so shardableFactors (keyed by partitioning-axis index) must be
    // looked up per dim via this mapping, not by the dim index directly.
    SmallVector<int64_t> updatedShape(rankedType.getShape());
    for (auto [dim, dimAxes] : llvm::enumerate(
             argumentShardings[argIndex].getDimPartitioningAxes())) {
      if (dim >= static_cast<int64_t>(updatedShape.size())) {
        break;
      }

      int64_t factorExtent = 1;
      for (int64_t axisIndex : dimAxes.asArrayRef()) {
        if (axisIndex < 0 ||
            axisIndex >= static_cast<int64_t>(shardableFactors.size())) {
          continue;
        }
        for (auto factor : shardableFactors[axisIndex]) {
          factorExtent *= static_cast<int64_t>(axis::getFactorExtent(factor));
        }
      }
      if (factorExtent > 1 && updatedShape[dim] % factorExtent == 0) {
        updatedShape[dim] /= factorExtent;
      }
    }

    if (updatedShape != rankedType.getShape()) {
      arg.setType(
          RankedTensorType::get(updatedShape, rankedType.getElementType()));
    }

    // Cross-check against the kernel's operand, which keeps the external ABI
    // shape this block-argument type must match. Nothing verifies the two agree
    // before this point, so a mismatch means the bookkeeping that produced the
    // operand's type has drifted from argument_shardings. This is a remark, not
    // an error: candidates are lowered to be scored, and a hard failure would
    // make the search reject them.
    if (argIndex < kernelOp.getArguments().size()) {
      auto operandType = dyn_cast<RankedTensorType>(
          kernelOp.getArguments()[argIndex].getType());
      if (operandType &&
          operandType.getShape() != ArrayRef<int64_t>(updatedShape)) {
        kernelOp.emitRemark()
            << "operand " << argIndex << "'s actual type " << operandType
            << " doesn't match the local shape this pass derives from "
               "argument_shardings after sharding ("
            << RankedTensorType::get(updatedShape, rankedType.getElementType())
            << ")";
      }
    }
  }
}

// Once factors have been sharded over, they no longer belong in the kernel's
// per-dim axis product; a sharding axis fully sharded over becomes an empty
// product (extent 1) rather than being dropped, since removing an operand
// entirely would desync the axis indices referenced by the sharding attrs.
// Dims with nothing removed this run keep their existing operand unchanged,
// so re-running the pass does not create redundant axis.product ops. Inserted
// at module scope (like the axis ops these reference/replace already are),
// not local to the kernel, so a follow-up `--cse --canonicalize
// --stabilize-axis-order` can merge the many identical empty products that
// naturally arise across sibling kernels.
static void
removeShardedFactorsFromPartitioningAxes(DistributedKernelOp kernelOp,
                                         FactorsPerDim &shardedFactors,
                                         FactorsPerDim &remainingFactors) {
  OpBuilder builder(kernelOp.getContext());
  builder.setInsertionPointToStart(
      kernelOp->getParentOfType<ModuleOp>().getBody());

  ValueRange existingPartitioningAxes = kernelOp.getPartitioningAxes();
  SmallVector<Value> newPartitioningAxes;
  newPartitioningAxes.reserve(remainingFactors.size());
  for (auto [dim, factors] : llvm::enumerate(remainingFactors)) {
    if (shardedFactors[dim].empty()) {
      newPartitioningAxes.push_back(existingPartitioningAxes[dim]);
      continue;
    }
    newPartitioningAxes.push_back(
        axis::viewFactorsAsProduct(factors, builder, kernelOp.getLoc()));
  }
  kernelOp.getPartitioningAxesMutable().assign(newPartitioningAxes);
}

// We materialize a plain func.func wrapper only so we can invoke Shardy's
// canonical lowering pipeline. After that pass runs, we splice the rewritten
// body back into the kernel's block and keep the kernel's own local metadata as
// the source of truth.
static void copyShardyModuleToKernelAndErase(ModuleOp shardyModule,
                                             DistributedKernelOp kernelOp) {
  auto shardyFunc = shardyModule.lookupSymbol<func::FuncOp>("kernel");
  if (!shardyFunc) {
    shardyModule.emitError() << "missing shardy kernel wrapper function";
    return;
  }

  auto &funcBody = shardyFunc.getBody().front();
  auto &oldBody = kernelOp.getBody().front();
  oldBody.clear();

  for (auto [funcArg, kernelArg] :
       llvm::zip_equal(funcBody.getArguments(), oldBody.getArguments())) {
    funcArg.replaceAllUsesWith(kernelArg);
  }

  SmallVector<Value> results;
  if (auto returnOp = dyn_cast<func::ReturnOp>(funcBody.getTerminator())) {
    results.assign(returnOp.getOperands().begin(),
                   returnOp.getOperands().end());
    returnOp.erase();
  }
  oldBody.getOperations().splice(oldBody.end(), funcBody.getOperations());

  auto yield =
      OpBuilder(kernelOp.getContext())
          .create<DistributedYieldOp>(kernelOp.getLoc(), TypeRange{}, results);
  oldBody.push_back(yield);

  shardyModule.erase();
}

/**
 * Invokes Shardy's ConvertGlobalToLocal pass and then drop the mesh/sharding
 * metadata from the synthetic wrapper.
 */
static LogicalResult runShardyLowering(ModuleOp shardyModule, bool verify) {
  PassManager pm(shardyModule.getContext());
  // With maximal logical parallelism (one device id per tensor element),
  // MLIR's verifier can spend a very long time walking the resulting
  // hundred-thousand-plus-element replica-group attributes; skip it here by
  // default (verify defaults to false at the pass level) and only pay that
  // cost when explicitly asked for.
  pm.enableVerifier(verify);
  // Most sharding_constraint ops we insert pin the same sharding an operand
  // already has, so ApplyShardingConstraintsPass folds those away as a
  // no-op. But constructShardyAttributes only inserts a constraint when it
  // actually differs from what the operand already carries (see its own
  // comment), so a constraint surviving past that pass is not a bug: it's a
  // real resharding boundary. ConvertGlobalToLocal has no pattern for
  // sdy.sharding_constraint itself -- it expects such survivors to already
  // be converted to sdy.reshard, which ShardingConstraintToReshardPass does
  // unconditionally for whatever the previous pass left behind.
  pm.addPass(mlir::sdy::createApplyShardingConstraintsPass());
  pm.addNestedPass<func::FuncOp>(
      mlir::sdy::createShardingConstraintToReshardPass());
  mlir::sdy::ConvertGlobalToLocalPassOptions convertOptions;
  // Emit collectives with mesh-axes-based (symbolic) replica groups instead
  // of enumerating every device id literally -- the literal form is what
  // makes maximal logical parallelism's huge axis extents so slow to build
  // and verify.
  convertOptions.enableRGV3 = true;
  pm.addPass(mlir::sdy::createConvertGlobalToLocalPass(convertOptions));
  pm.addPass(mlir::sdy::createDropShardingAndMeshPass());
  if (failed(pm.run(shardyModule))) {
    shardyModule.emitError() << "Shardy lowering failed";
    return failure();
  }
  return success();
}

} // namespace

LogicalResult
lowerKernelBodyThroughShardy(DistributedKernelOp kernelOp,
                             const ShardyKernelLoweringOptions &options,
                             PhysicalMeshOp programMesh) {
  FactorsPerDim shardableParts;
  FactorsPerDim nonShardableParts;
  splitPartitioningAxesByShardability(kernelOp, shardableParts,
                                      nonShardableParts);
  KernelMesh mesh = buildKernelMesh(kernelOp, shardableParts, programMesh);

  // The temporary func.func is a thin wrapper: Shardy works on function-shaped
  // IR, while the kernel op itself carries the local ABI types. It is built
  // from the kernel body's block-arg and yield types rather than the kernel
  // op's operand and result types, so a second run over the lowered body is
  // idempotent.
  FailureOr<ModuleOp> shardyModuleOrFailure = buildKernelBodyModule(kernelOp);
  if (failed(shardyModuleOrFailure))
    return failure();
  ModuleOp shardyModule = *shardyModuleOrFailure;
  constructShardyAttributes(kernelOp, shardyModule, mesh);
  convertConstantsToShardy(shardyModule, mesh);
  assert(iotasAreLowerable(shardyModule, kernelOp) &&
         "the per-device lowering lowers held iotas itself");
  if (options.dumpShardyModules) {
    llvm::dbgs() << "Dumping Shardy module:\n";
    llvm::dbgs() << shardyModule << "\n";
  }
  bool lowered =
      succeeded(runShardyLowering(shardyModule, options.verifyShardyLowering));
  stripPlaceholderAllReduces(shardyModule);
  if (options.dumpLoweredModules) {
    llvm::dbgs() << "Dumping lowered module:\n";
    llvm::dbgs() << shardyModule << "\n";
  }
  // Even on failure the body is spliced back and the bookkeeping runs, so a
  // caller lowering many kernels reports every failure in one run, and the
  // dumps above show the partially lowered body. The returned failure keeps
  // the caller from treating this as a successful lowering.
  copyShardyModuleToKernelAndErase(shardyModule, kernelOp);
  updateKernelArgumentTypes(kernelOp, shardableParts);
  removeShardedFactorsFromPartitioningAxes(kernelOp, shardableParts,
                                           nonShardableParts);
  return success(lowered);
}

} // namespace mlir::enzyme::distributed
