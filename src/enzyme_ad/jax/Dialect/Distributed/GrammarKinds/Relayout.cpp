#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveAtoms.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

namespace {

// A relayout moves its input onto axes distinct from its own: input logical
// dimension i holds the same elements as output dimension i, in another
// layout. Its sides share no axis, so under the tensor rule nothing ties
// them, and every axis is sharded by whatever collective lowers it.
BaseSignature relayoutSignature(OperatorAxesAttr axes, DictionaryAttr) {
  return BaseSignature{SmallVector<AxisSignature>(
      axes.getNumAxes(), AxisSignature::customTerminal())};
}

// A relayout's dimension i holds the same elements as its output's.
SmallVector<std::pair<int64_t, int64_t>>
relayoutPairedDimensions(OperatorAxesAttr roles) {
  int64_t rank = roles.getMappings(false).front().getDimMappings().size();
  return llvm::map_to_vector(llvm::seq<int64_t>(0, rank), [](int64_t dim) {
    return std::pair<int64_t, int64_t>(dim, dim);
  });
}

// One input and one output of one element type, the same number of logical
// dimensions, paired dimensions of equal extent, and no axis on both sides.
LogicalResult relayoutVerify(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  ArrayRef<sdy::TensorMappingAttr> inputs = roles.getMappings(false);
  ArrayRef<sdy::TensorMappingAttr> outputs = roles.getMappings(true);
  if (inputs.size() != 1 || outputs.size() != 1)
    return input.emitError() << "a relayout has one input and one output";
  ArrayRef<sdy::DimMappingAttr> inputDims = inputs[0].getDimMappings();
  ArrayRef<sdy::DimMappingAttr> outputDims = outputs[0].getDimMappings();
  if (inputDims.size() != outputDims.size())
    return input.emitError()
           << "a relayout's input and output have different ranks";
  if (input.inputElementTypes.front() != input.outputElementTypes.front())
    return input.emitError()
           << "a relayout's input and output have different element types, "
           << input.inputElementTypes.front() << " and "
           << input.outputElementTypes.front();
  if (getBothSidedAxes(roles).any())
    return input.emitError() << "a relayout's input and output share an axis";
  for (int64_t dim = 0; dim < static_cast<int64_t>(inputDims.size()); ++dim)
    if (roles.getDimExtent(/*isResult=*/false, 0, dim) !=
        roles.getDimExtent(/*isResult=*/true, 0, dim))
      return input.emitError()
             << "a relayout's dimension " << dim
             << " has different extents on its input and output";
  return success();
}

// Where a relayout's two sides place each mesh digit decides its collective.
// The pairs send each logical dimension's digits on the input side to the same
// dimension's digits on the output side.
//
// - A digit the tensor holds is its mesh digit's factor. An unheld digit is a
//   factor of the local dimension that holds it, at the stride given by the
//   digits minor to it.
// - A mesh digit a tensor doesn't hold is replicated on it, stated with a
//   replication factor: the digit maps to one when the input doesn't hold it,
//   and one maps to the digit when the output doesn't.
// - A digit neither side holds gets both pairs, so it is unchanged.
// - A digit the collective reduces over is not held by the input, which has
//   partial sums over it. It joins the reduction group instead of mapping to a
//   replication factor, and the output side is as above: held (a
//   reduce-scatter) or replicated (an all-reduce).
class RelayoutPairs {
public:
  RelayoutPairs(OpBuilder &builder, Location loc, PhysicalMeshOp mesh,
                const TermMesh &termMesh, const TensorAssignment &input,
                const TensorAssignment &output, RankedTensorType inputType,
                RankedTensorType outputType, ArrayRef<size_t> reducedDigits)
      : builder(builder), loc(loc), termMesh(termMesh), input(input),
        output(output), reducedDigits(reducedDigits) {
    axis::IsolatedScopeGuard isolatedScope(builder);
    GetPhysicalMeshAxesOp axes = buildGetPhysicalMeshAxes(builder, loc, mesh);
    meshAxes.append(axes.getAxes().begin(), axes.getAxes().end());
    addDimensionPairs(inputType, outputType);
    addReplicationPairs();
  }

  // The group of the reduced digits' factors, or null when none is reduced.
  Value buildReductionGroup() {
    if (reductionFactors.empty())
      return Value();
    axis::IsolatedScopeGuard isolatedScope(builder);
    return product(reductionFactors);
  }

  // The product of every mesh digit, the mesh of both sides.
  Value buildMesh() {
    axis::IsolatedScopeGuard isolatedScope(builder);
    SmallVector<Value> factors;
    for (const MeshDigit &digit : termMesh.digits)
      factors.push_back(meshFactor(digit));
    return axis::viewFactorsAsProduct(factors, builder, loc);
  }

  Value buildMapping() {
    axis::IsolatedScopeGuard isolatedScope(builder);
    auto mapping =
        builder.create<axis::AxisMapOp>(loc, ValueRange(lhs), ValueRange(rhs));
    return mapping.getMap();
  }

private:
  // The local dimensions of one side: for each, its axis (null if it has no
  // digit) and the strides of its digits within it.
  struct LocalDimensions {
    SmallVector<Value> axes;
    SmallVector<SmallVector<uint64_t>> strides;
  };

  OpBuilder &builder;
  Location loc;
  const TermMesh &termMesh;
  const TensorAssignment &input, &output;
  ArrayRef<size_t> reducedDigits;
  SmallVector<Value> meshAxes;
  // The mapping's pairs, as lhs[i] -> rhs[i].
  SmallVector<Value> lhs, rhs;
  // The mesh factors of the reduced digits.
  SmallVector<Value> reductionFactors;

  Value meshFactor(const MeshDigit &digit) {
    return builder.create<axis::AxisFactorOp>(loc, meshAxes[digit.axis],
                                              digit.extent, digit.stride);
  }

  Value replicationFactor(int64_t extent) {
    auto replication = builder.create<ReplicationAxisOp>(loc, extent);
    return axis::viewAxisAsFactor(replication.getAxis(), builder, loc);
  }

  Value product(ArrayRef<Value> factors) {
    return axis::viewFactorsAsProduct(factors, builder, loc);
  }

  LocalDimensions buildLocalDimensions(const TensorAssignment &tensor,
                                       RankedTensorType localType) {
    LocalDimensions local;
    for (auto [localDimension, places] : llvm::enumerate(tensor.localOrder)) {
      local.strides.push_back(
          axis::digitStrides(getDigitExtents(tensor, places)));
      if (places.empty()) {
        local.axes.push_back(Value());
        continue;
      }
      auto localAxis = builder.create<axis::AxisGetAxisOp>(
          loc, localType, static_cast<int32_t>(localDimension));
      local.axes.push_back(localAxis.getAxis());
    }
    return local;
  }

  // One logical dimension's digits of `tensor`, major-first, as factors.
  SmallVector<Value> dimensionFactors(const TensorAssignment &tensor,
                                      const LocalDimensions &local,
                                      int64_t dimension) {
    SmallVector<Value> factors;
    for (int64_t digit = 0, count = tensor.dims[dimension].size();
         digit < count; ++digit) {
      DigitPlace place{dimension, digit};
      if (std::optional<size_t> held = getHoldingMeshDigit(tensor, place))
        factors.push_back(meshFactor(termMesh.digits[*held]));
      else
        factors.push_back(localFactor(tensor, local, place));
    }
    return factors;
  }

  // The factor of an unheld digit within its local dimension.
  Value localFactor(const TensorAssignment &tensor,
                    const LocalDimensions &local, DigitPlace place) {
    for (auto [localDimension, places] : llvm::enumerate(tensor.localOrder)) {
      auto at = llvm::find(places, place);
      if (at == places.end())
        continue;
      size_t position = at - places.begin();
      return builder.create<axis::AxisFactorOp>(
          loc, local.axes[localDimension], getDigitExtent(tensor, place),
          local.strides[localDimension][position]);
    }
    llvm_unreachable("a digit is held by a mesh digit or in the local order");
  }

  void addDimensionPairs(RankedTensorType inputType,
                         RankedTensorType outputType) {
    LocalDimensions inputLocal = buildLocalDimensions(input, inputType);
    LocalDimensions outputLocal = buildLocalDimensions(output, outputType);
    for (int64_t dimension = 0, count = input.dims.size(); dimension < count;
         ++dimension) {
      SmallVector<Value> inputFactors =
          dimensionFactors(input, inputLocal, dimension);
      SmallVector<Value> outputFactors =
          dimensionFactors(output, outputLocal, dimension);
      // A dimension of size one has no digits and nothing to move.
      if (inputFactors.empty())
        continue;
      lhs.push_back(product(inputFactors));
      rhs.push_back(product(outputFactors));
    }
  }

  void addReplicationPairs() {
    for (auto [index, digit, inputHeld, outputHeld] :
         llvm::enumerate(termMesh.digits, input.layout, output.layout)) {
      if (llvm::binary_search(reducedDigits, index)) {
        reductionFactors.push_back(meshFactor(digit));
      } else if (!inputHeld) {
        Value source = meshFactor(digit);
        Value replica = replicationFactor(digit.extent);
        lhs.push_back(product(source));
        rhs.push_back(product(replica));
      }
      if (!outputHeld) {
        Value replica = replicationFactor(digit.extent);
        Value target = meshFactor(digit);
        lhs.push_back(product(replica));
        rhs.push_back(product(target));
      }
    }
  }
};

// Whether `collective`, built on `mesh`, leaves the mesh's chunk axis
// (ChunkAxis.h) alone; true for a mesh without one. A chunk digit is never
// communicated over, so a base case lowering a chunk only ever names the chunk
// axis as a digit that stays put.
[[maybe_unused]] bool
collectiveLeavesChunkAxisAlone(DistributedCollectiveOp collective,
                               PhysicalMeshOp mesh,
                               ArrayRef<PhysicalCommAxisType> physicalAxes) {
  std::optional<size_t> chunkAxis = getChunkAxis(mesh);
  if (!chunkAxis)
    return true;
  std::string reason;
  std::optional<NormalizedCollective> form =
      normalizeCollective(collective, physicalAxes, reason);
  return form && leavesChunkAxisAlone(*form, *chunkAxis);
}

} // namespace

FailureOr<Value>
buildRelayoutCollective(OpBuilder &builder, Location loc, PhysicalMeshOp mesh,
                        const TermMesh &termMesh, const TensorAssignment &input,
                        const TensorAssignment &output, Value localInput,
                        RankedTensorType outputType,
                        std::optional<RelayoutReduction> reduction) {
  assert(
      (!reduction || llvm::none_of(reduction->digits,
                                   [&](size_t digit) {
                                     return input.layout[digit].has_value();
                                   })) &&
      "the input has partial sums over a reduced digit, so it can't hold it");
  auto inputType = cast<RankedTensorType>(localInput.getType());
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(mesh);

  RelayoutPairs pairs(builder, loc, mesh, termMesh, input, output, inputType,
                      outputType,
                      reduction ? reduction->digits : ArrayRef<size_t>());
  Value meshProduct = pairs.buildMesh();
  Value reductionGroup = pairs.buildReductionGroup();
  Value mapping = pairs.buildMapping();
  SmallVector<Value> draftGroups;
  if (reductionGroup)
    draftGroups.push_back(reductionGroup);
  // Atom resolution reads the reduction group, so the draft's bodies are filled
  // as the final collective's are.
  auto cloneReductionBodies = [&](DistributedCollectiveOp collective) {
    if (reduction)
      for (Region &body : collective.getReductionBodies()) {
        IRMapping mapper;
        reduction->body.cloneInto(&body, mapper);
      }
  };
  // The draft is over the layouts' own factors. resolveCollectiveAtoms splits
  // it into their common atoms, and the collective is rebuilt over those.
  CollectiveAndAwait draft =
      createCollectiveAndAwait(builder, loc, localInput, meshProduct,
                               meshProduct, draftGroups, mapping, outputType);
  cloneReductionBodies(draft.collective);
  SmallVector<Operation *> draftOperands{meshProduct.getDefiningOp(),
                                         mapping.getDefiningOp()};
  if (reductionGroup)
    draftOperands.push_back(reductionGroup.getDefiningOp());
  // The draft only supplies the atoms, so it is erased on both paths.
  auto eraseDraft = [&] {
    draft.await->erase();
    draft.collective->erase();
    eraseUnusedAxisOps(draftOperands);
  };

  CollectiveResolutionError error;
  FailureOr<CollectiveResolution> resolution = resolveCollectiveAtoms(
      draft.collective, physicalAxes, inputType.getShape(),
      outputType.getShape(), error);
  if (failed(resolution)) {
    assert(error.kind == CollectiveResolutionError::Kind::NoCommonAtoms &&
           "a relayout's collective is structurally well formed");
    eraseDraft();
    return mlir::emitError(loc) << "relayout: could not split into common "
                                   "atoms ("
                                << error.reasons.front() << ")";
  }
  AtomicOperands atomic =
      buildAtomicOperands(*resolution, physicalAxes, builder, loc);
  CollectiveAndAwait created = createCollectiveAndAwait(
      builder, loc, localInput, atomic.inputMesh, atomic.outputMesh,
      atomic.reductionGroups, atomic.mapping, outputType);
  eraseDraft();
  cloneReductionBodies(created.collective);
  assert(
      collectiveLeavesChunkAxisAlone(created.collective, mesh, physicalAxes) &&
      "no collective communicates over a chunk axis");
  return created.await.getValue();
}

namespace {

// A relayout is the identity on values, so a device's output is its input
// moved by one collective, or the input itself when both layouts agree.
FailureOr<SmallVector<Value>> relayoutLower(LoweringContext &context,
                                            Operation *op,
                                            const TermAssignment &assignment,
                                            ValueRange localInputs) {
  const TensorAssignment &input = assignment.inputs[0];
  const TensorAssignment &output = assignment.outputs[0];
  if (sameTensorAssignment(input, output))
    return SmallVector<Value>{localInputs[0]};
  RankedTensorType outputType =
      getLocalType(output, getElementTypes(op).second.front());
  FailureOr<Value> moved = buildRelayoutCollective(
      context.builder, context.loc, context.mesh, assignment.mesh, input,
      output, localInputs[0], outputType);
  if (failed(moved))
    return failure();
  return SmallVector<Value>{*moved};
}

FailureOr<SmallVector<Part, 4>>
relayoutParts(Operation *op, const TermAssignment &assignment) {
  FailureOr<std::optional<NormalizedCollective>> collective =
      collectiveFromLayouts(getAssignmentMesh(op, assignment), assignment.mesh,
                            assignment.inputs[0], assignment.outputs[0],
                            getElementTypes(op).second.front(), op->getLoc());
  if (failed(collective))
    return failure();
  SmallVector<Part, 4> parts;
  if (*collective)
    parts.push_back(Part{std::move(**collective)});
  return parts;
}

} // namespace

FailureOr<std::optional<NormalizedCollective>>
collectiveFromLayouts(PhysicalMeshOp mesh, const TermMesh &termMesh,
                      const TensorAssignment &input,
                      const TensorAssignment &output, Type elementType,
                      Location loc, std::optional<RelayoutReduction> reduction,
                      bool verifyScratch) {
  if (!reduction && sameTensorAssignment(input, output))
    return std::optional<NormalizedCollective>();
  RankedTensorType inputType = getLocalType(input, elementType);
  RankedTensorType outputType = getLocalType(output, elementType);
  FailureOr<SmallVector<Part, 4>> parts = partsOfScratchEmission(
      mesh, termMesh.digits, ArrayRef<Type>{inputType}, loc,
      [&](LoweringContext &context,
          ValueRange localInputs) -> FailureOr<SmallVector<Value>> {
        FailureOr<Value> moved = buildRelayoutCollective(
            context.builder, context.loc, mesh, termMesh, input, output,
            localInputs[0], outputType, reduction);
        if (failed(moved))
          return failure();
        return SmallVector<Value>{*moved};
      },
      verifyScratch);
  if (failed(parts))
    return failure();
  assert(parts->size() == 1 &&
         std::holds_alternative<NormalizedCollective>(parts->front().content) &&
         "a relayout emits exactly one collective");
  return std::optional<NormalizedCollective>(
      std::move(std::get<NormalizedCollective>(parts->front().content)));
}

void registerRelayoutKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{relayoutSignature, /*peelBatch=*/nullptr,
                         relayoutVerify};
  entry.pairedDimensions = relayoutPairedDimensions;
  entry.lower = relayoutLower;
  entry.parts = relayoutParts;
  registry.registerEntry(kRelayoutKind, std::move(entry));
}

} // namespace mlir::enzyme::distributed
