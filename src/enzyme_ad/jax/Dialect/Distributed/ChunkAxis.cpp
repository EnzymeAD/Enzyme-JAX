#include "ChunkAxis.h"

#include "CollectiveAtoms.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

namespace mlir::enzyme::distributed {

namespace {
// The PhysicalMesh verifier's bound on a mesh's device count.
constexpr uint64_t kMaxDeviceCount = std::numeric_limits<int32_t>::max();
} // namespace

bool fitsChunkAxis(PhysicalMeshOp mesh, int64_t extent) {
  // The product saturates, as the verifier's does, so one past 64 bits
  // exceeds the bound too.
  return llvm::SaturatingMultiply(mesh.getDeviceCount(), (uint64_t)extent) <=
         kMaxDeviceCount;
}

FailureOr<OwningOpRef<PhysicalMeshOp>> withChunkAxis(PhysicalMeshOp mesh,
                                                     int64_t extent) {
  assert(extent >= 1 && "a chunk axis has a positive extent");
  // Checked before the id strides are multiplied, which could otherwise wrap
  // their 32 bits.
  if (!fitsChunkAxis(mesh, extent))
    return mesh.emitError() << "a chunk axis of extent " << extent
                            << " would give the mesh more than "
                            << kMaxDeviceCount << " devices";

  MLIRContext *context = mesh.getContext();
  OpBuilder builder(context);
  OwningOpRef<PhysicalMeshOp> copy(cast<PhysicalMeshOp>(builder.clone(*mesh)));
  SmallVector<Attribute> axes;
  for (PhysicalCommAxisType axis : getPhysicalAxes(mesh))
    axes.push_back(TypeAttr::get(PhysicalCommAxisType::get(
        context, axis.getExtent(), axis.getIdStride() * extent)));
  axes.push_back(TypeAttr::get(
      PhysicalCommAxisType::get(context, extent, /*idStride=*/1)));
  copy->setAxesAttr(builder.getArrayAttr(axes));
  // No collective communicates over the chunk axis, so its link values are
  // never read; one is appended only so that the verifier finds one per axis.
  auto withChunkAxisValue = [&](ArrayAttr values) {
    SmallVector<Attribute> appended(values.begin(), values.end());
    appended.push_back(builder.getF64FloatAttr(1.0));
    return builder.getArrayAttr(appended);
  };
  if (ArrayAttr bandwidths = copy->getAxisBandwidthsAttr())
    copy->setAxisBandwidthsAttr(withChunkAxisValue(bandwidths));
  if (ArrayAttr latencies = copy->getAxisLatenciesAttr())
    copy->setAxisLatenciesAttr(withChunkAxisValue(latencies));
  (*copy)->setAttr(kChunkAxisAttrName, builder.getUnitAttr());
  assert(succeeded(verify(*copy)) &&
         "a dense mesh with a minor axis appended and its other id strides "
         "scaled stays dense");
  return copy;
}

std::optional<size_t> getChunkAxis(PhysicalMeshOp mesh) {
  if (!mesh->hasAttr(kChunkAxisAttrName))
    return std::nullopt;
  return mesh.getAxesAttr().size() - 1;
}

SmallVector<PhysicalCommAxisType> getRealAxes(PhysicalMeshOp mesh) {
  SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(mesh);
  std::optional<size_t> chunkAxis = getChunkAxis(mesh);
  if (!chunkAxis)
    return axes;
  int64_t extent = axes[*chunkAxis].getExtent();
  assert(axes[*chunkAxis].getIdStride() == 1 &&
         "withChunkAxis appends the chunk axis at id stride 1");
  axes.pop_back();
  for (PhysicalCommAxisType &axis : axes) {
    assert(axis.getIdStride() % extent == 0 &&
           "withChunkAxis multiplies the real axes' id strides by its extent");
    axis = PhysicalCommAxisType::get(mesh.getContext(), axis.getExtent(),
                                     axis.getIdStride() / extent);
  }
  return axes;
}

TermAssignment chunkTermAssignment(const TermAssignment &assignment,
                                   const TermChunk &chunk, size_t chunkAxis) {
  TermAssignment chunked = assignment;
  chunked.mesh.digits.push_back(MeshDigit{chunkAxis, 1, chunk.extent});
  auto holdChunk = [&](TensorAssignment &tensor,
                       std::optional<DigitPlace> place) {
    assert((!place || (!getHoldingMeshDigit(tensor, *place) &&
                       getDigitExtent(tensor, *place) == chunk.extent)) &&
           "the chunk digit is an unheld digit of the chunk's extent");
    tensor.layout.push_back(place);
    if (!place)
      return;
    for (SmallVector<DigitPlace> &dimension : tensor.localOrder)
      llvm::erase(dimension, *place);
  };
  for (auto [tensor, place] : llvm::zip_equal(chunked.inputs, chunk.inputs))
    holdChunk(tensor, place);
  for (auto [tensor, place] : llvm::zip_equal(chunked.outputs, chunk.outputs))
    holdChunk(tensor, place);
  return chunked;
}

namespace {

// Splits the unheld digit at `place` of `tensor` into its major part, of
// extent `major`, which keeps the place, and the rest, which takes the next
// place of its dimension and follows it in its local dimension.
void splitDigit(TensorAssignment &tensor, DigitPlace place, int64_t major) {
  int64_t extent = getDigitExtent(tensor, place);
  assert(!getHoldingMeshDigit(tensor, place) && extent % major == 0 &&
         "a chunk count divides its unheld digit");
  if (major == extent)
    return;
  auto shift = [&](DigitPlace &other) {
    if (other.dimension == place.dimension && other.digit > place.digit)
      ++other.digit;
  };
  for (std::optional<DigitPlace> &held : tensor.layout)
    if (held)
      shift(*held);
  for (SmallVector<DigitPlace> &dimension : tensor.localOrder)
    for (DigitPlace &local : dimension)
      shift(local);
  SmallVector<int64_t> &extents = tensor.dims[place.dimension];
  extents[place.digit] = major;
  extents.insert(extents.begin() + place.digit + 1, extent / major);
  for (SmallVector<DigitPlace> &dimension : tensor.localOrder)
    if (auto *found = llvm::find(dimension, place); found != dimension.end()) {
      dimension.insert(found + 1, DigitPlace{place.dimension, place.digit + 1});
      return;
    }
  llvm_unreachable("an unheld digit is in the local order");
}

} // namespace

TermChunk splitChunkDigits(TermAssignment &assignment, const TermChunk &chunk,
                           int64_t count) {
  for (auto [tensor, place] : llvm::zip_equal(assignment.inputs, chunk.inputs))
    if (place)
      splitDigit(tensor, *place, count);
  for (auto [tensor, place] :
       llvm::zip_equal(assignment.outputs, chunk.outputs))
    if (place)
      splitDigit(tensor, *place, count);
  TermChunk major = chunk;
  major.extent = count;
  return major;
}

TermAssignment chunkTermAssignmentAt(TermAssignment assignment,
                                     const TermChunk &chunk, int64_t count,
                                     size_t chunkAxis) {
  TermChunk major = splitChunkDigits(assignment, chunk, count);
  return chunkTermAssignment(assignment, major, chunkAxis);
}

Value buildChunkPartitionId(OpBuilder &builder, Location loc, Value partitionId,
                            int64_t count, int64_t index) {
  auto type = cast<RankedTensorType>(partitionId.getType());
  auto constant = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseIntElementsAttr::get(
                 type, APInt(type.getElementTypeBitWidth(), value)));
  };
  Value scaled =
      builder.create<stablehlo::MulOp>(loc, partitionId, constant(count));
  return builder.create<stablehlo::AddOp>(loc, scaled, constant(index));
}

bool leavesChunkAxisAlone(const NormalizedCollective &form, size_t chunkAxis) {
  return llvm::all_of(form.meshAtoms, [&](const MeshAtom &atom) {
    return atom.axis != chunkAxis || classify(atom) == RolePair::NoOp;
  });
}

NormalizedCollective withoutChunkAxis(NormalizedCollective form,
                                      size_t chunkAxis) {
  assert(leavesChunkAxisAlone(form, chunkAxis) &&
         "no collective communicates over the chunk axis");
  llvm::erase_if(form.meshAtoms,
                 [&](const MeshAtom &atom) { return atom.axis == chunkAxis; });
  return form;
}

CollectiveAndAwait
buildWithoutChunkAxis(OpBuilder &builder, Location loc,
                      DistributedCollectiveOp collective,
                      ArrayRef<PhysicalCommAxisType> chunkMeshAxes,
                      PhysicalMeshOp mesh, Value input) {
  auto outputType = cast<RankedTensorType>(
      cast<DistributedAwait>(*collective.getAsyncHandle().user_begin())
          .getValue()
          .getType());
  CollectiveResolutionError error;
  FailureOr<CollectiveResolution> resolution = resolveCollectiveAtoms(
      collective, chunkMeshAxes,
      cast<RankedTensorType>(collective.getInputObject().getType()).getShape(),
      outputType.getShape(), error);
  assert(succeeded(resolution) && "a built collective resolves to its atoms");
  size_t chunkAxis = chunkMeshAxes.size() - 1;
  auto onChunkAxis = [&](const AtomLabel &label) {
    return label.space == AtomSpace::Mesh && label.axis == chunkAxis;
  };

  // A chunk-axis atom that stays put is a piece of its own, from the atom to
  // itself, so dropping those pieces leaves the rest of the mapping whole.
  for (PairPieces &pieces : resolution->pairPieces)
    llvm::erase_if(pieces, [&](const AtomPiece &piece) {
      bool chunk = llvm::any_of(piece.lhs, onChunkAxis) ||
                   llvm::any_of(piece.rhs, onChunkAxis);
      assert((!chunk || (piece.aligned() && onChunkAxis(piece.lhs.front()) &&
                         piece.lhs.front() == piece.rhs.front())) &&
             "no collective communicates over the chunk axis");
      return chunk;
    });
  assert(
      llvm::none_of(resolution->reductionGroups,
                    [&](const ResolvedGroup &group) {
                      return llvm::any_of(group, [&](const ResolvedFactor &f) {
                        return f.key == AxisKey{AtomSpace::Mesh, chunkAxis};
                      });
                    }) &&
      "no collective reduces over the chunk axis");

  // The new factors are built over the real mesh's axes, and over copies of
  // the shape axes the collective names, which have no operands.
  // buildAtomicOperands makes replicate atoms fresh, so their provenance
  // isn't read.
  {
    axis::IsolatedScopeGuard isolatedScope(builder);
    GetPhysicalMeshAxesOp meshAxes =
        buildGetPhysicalMeshAxes(builder, loc, mesh);
    resolution->axisProvenance.erase({AtomSpace::Mesh, chunkAxis});
    for (auto &[key, provenance] : resolution->axisProvenance) {
      if (key.first == AtomSpace::Replicate)
        continue;
      if (key.first == AtomSpace::Mesh) {
        provenance = cast<TypedValue<axis::AxisTypeInterface>>(
            meshAxes->getResult(key.second));
        continue;
      }
      auto result = cast<OpResult>(Value(provenance));
      assert(result.getOwner()->getNumOperands() == 0 &&
             "a shape axis is built without operands");
      provenance = cast<TypedValue<axis::AxisTypeInterface>>(
          builder.clone(*result.getOwner())
              ->getResult(result.getResultNumber()));
    }
  }
  AtomicOperands operands =
      buildAtomicOperands(*resolution, chunkMeshAxes.drop_back(), builder, loc);
  CollectiveAndAwait created = createCollectiveAndAwait(
      builder, loc, input, operands.inputMesh, operands.outputMesh,
      operands.reductionGroups, operands.mapping, outputType);
  for (auto [body, source] :
       llvm::zip_equal(created.collective.getReductionBodies(),
                       collective.getReductionBodies())) {
    IRMapping mapping;
    source.cloneInto(&body, mapping);
  }
  return created;
}

} // namespace mlir::enzyme::distributed
