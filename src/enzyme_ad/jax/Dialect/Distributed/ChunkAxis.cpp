#include "ChunkAxis.h"

#include "CollectiveAtoms.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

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
  // No collective communicates over the chunk axis, so its link values,
  // topology and collectives in flight are never read; each is appended only
  // so that the verifier finds one per axis.
  auto withChunkAxisValue = [&](ArrayAttr values, Attribute value) {
    SmallVector<Attribute> appended(values.begin(), values.end());
    appended.push_back(value);
    return builder.getArrayAttr(appended);
  };
  if (ArrayAttr bandwidths = copy->getAxisBandwidthsAttr())
    copy->setAxisBandwidthsAttr(
        withChunkAxisValue(bandwidths, builder.getF64FloatAttr(1.0)));
  if (ArrayAttr latencies = copy->getAxisLatenciesAttr())
    copy->setAxisLatenciesAttr(
        withChunkAxisValue(latencies, builder.getF64FloatAttr(1.0)));
  if (ArrayAttr topologies = copy->getAxisTopologiesAttr())
    copy->setAxisTopologiesAttr(
        withChunkAxisValue(topologies, builder.getStringAttr("switch")));
  // 0 sets no limit.
  if (ArrayAttr inFlight = copy->getAxisCollectivesInFlightAttr())
    copy->setAxisCollectivesInFlightAttr(
        withChunkAxisValue(inFlight, builder.getI64IntegerAttr(0)));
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

std::variant<int64_t, std::string> chunkCountOf(ArrayRef<int64_t> extents) {
  if (extents.empty() ||
      llvm::any_of(extents, [](int64_t extent) { return extent < 2; }))
    return std::string(
        "must be a non-empty array<i64> of extents of at least 2");
  // Saturation is sticky, so a product past 64 bits ends at the maximum.
  uint64_t product = 1;
  for (int64_t extent : extents)
    product = llvm::SaturatingMultiply(product, (uint64_t)extent);
  if (product > (uint64_t)std::numeric_limits<int64_t>::max())
    return std::string("multiply past 64 bits");
  return (int64_t)product;
}

std::variant<SmallVector<int64_t>, std::string>
takeChunkExtents(ArrayRef<int64_t> extents, int64_t count) {
  assert(count >= 2 && "a chunk count is at least 2");
  SmallVector<int64_t> taken;
  int64_t remaining = count;
  for (int64_t extent : extents) {
    if (remaining == 1)
      break;
    assert(extent >= 2 && "a digit that holds an index has extent above 1");
    if (remaining % extent == 0) {
      taken.push_back(extent);
      remaining /= extent;
      continue;
    }
    if (extent % remaining == 0) {
      taken.push_back(remaining);
      remaining = 1;
      break;
    }
    std::string reason;
    llvm::raw_string_ostream os(reason);
    os << "a digit of extent " << extent << " doesn't fit ";
    if (remaining == count)
      os << count << " chunks";
    else
      os << "the " << remaining << " of " << count << " chunks left";
    return reason;
  }
  if (remaining != 1) {
    std::string reason;
    llvm::raw_string_ostream(reason)
        << "the digits give only " << count / remaining << " of " << count
        << " chunks";
    return reason;
  }
  return taken;
}

std::variant<SmallVector<ChunkDigit>, std::string>
chunkDigitsFrom(const TensorAssignment &tensor, DigitPlace place,
                int64_t count) {
  assert(!getHoldingMeshDigit(tensor, place) &&
         getDigitExtent(tensor, place) >= 2 &&
         "a chunk starts at an unheld digit that holds an index");
  SmallVector<DigitPlace> following;
  SmallVector<int64_t> extents;
  bool reached = false;
  for (const SmallVector<DigitPlace> &dimension : tensor.localOrder)
    for (DigitPlace local : dimension) {
      reached |= local == place;
      int64_t extent = getDigitExtent(tensor, local);
      if (!reached || extent < 2)
        continue;
      following.push_back(local);
      extents.push_back(extent);
    }
  std::variant<SmallVector<int64_t>, std::string> taken =
      takeChunkExtents(extents, count);
  if (auto *reason = std::get_if<std::string>(&taken))
    return *reason;
  SmallVector<ChunkDigit> digits;
  for (auto [extent, local] :
       llvm::zip_first(std::get<SmallVector<int64_t>>(taken), following))
    digits.push_back(ChunkDigit{local, extent});
  return digits;
}

TermAssignment chunkTermAssignment(const TermAssignment &assignment,
                                   ArrayRef<TermChunk> members,
                                   size_t chunkAxis) {
  TermAssignment chunked = assignment;
  SmallVector<uint64_t> extents = llvm::map_to_vector(
      members, [](const TermChunk &member) { return (uint64_t)member.extent; });
  auto holdChunk = [&](TensorAssignment &tensor,
                       std::optional<DigitPlace> place, int64_t extent) {
    assert((!place || (!getHoldingMeshDigit(tensor, *place) &&
                       getDigitExtent(tensor, *place) == extent)) &&
           "a chunk digit is an unheld digit of its member's extent");
    tensor.layout.push_back(place);
    if (!place)
      return;
    for (SmallVector<DigitPlace> &dimension : tensor.localOrder)
      llvm::erase(dimension, *place);
  };
  for (auto [member, stride] :
       llvm::zip_equal(members, axis::digitStrides(extents))) {
    chunked.mesh.digits.push_back(
        MeshDigit{chunkAxis, (int64_t)stride, member.extent});
    for (auto [tensor, place] : llvm::zip_equal(chunked.inputs, member.inputs))
      holdChunk(tensor, place, member.extent);
    for (auto [tensor, place] :
         llvm::zip_equal(chunked.outputs, member.outputs))
      holdChunk(tensor, place, member.extent);
  }
  return chunked;
}

namespace {

// Splits the unheld digit at `place` of `tensor` into its major part, of
// extent `major`, which keeps the place, and the rest, which takes the next
// place of its dimension and follows it in its local dimension. Returns
// whether the digit was split: not when `major` is its whole extent.
bool splitDigit(TensorAssignment &tensor, DigitPlace place, int64_t major) {
  int64_t extent = getDigitExtent(tensor, place);
  assert(!getHoldingMeshDigit(tensor, place) && extent % major == 0 &&
         "a chunk count divides its unheld digit");
  if (major == extent)
    return false;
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
      return true;
    }
  llvm_unreachable("an unheld digit is in the local order");
}

} // namespace

SmallVector<TermChunk> takeChunkDigits(TermAssignment &assignment,
                                       ArrayRef<TermChunk> members) {
  assert(!members.empty() && "a chunk has a member");
  SmallVector<TermChunk> taken(members);
  for (bool isOutput : {false, true}) {
    SmallVector<TensorAssignment> &tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    auto placeOf = [&](TermChunk &member,
                       size_t position) -> std::optional<DigitPlace> & {
      return (isOutput ? member.outputs : member.inputs)[position];
    };
    for (auto [position, tensor] : llvm::enumerate(tensors)) {
      assert(llvm::all_of(llvm::drop_end(taken),
                          [&](TermChunk &member) {
                            std::optional<DigitPlace> place =
                                placeOf(member, position);
                            return !place || getDigitExtent(tensor, *place) ==
                                                 member.extent;
                          }) &&
             "only a chunk's last member takes part of its digit");
      std::optional<DigitPlace> split = placeOf(taken.back(), position);
      if (!split || !splitDigit(tensor, *split, taken.back().extent))
        continue;
      // The split moves the digits minor to it in its dimension one place on.
      for (TermChunk &member : llvm::drop_end(taken))
        if (std::optional<DigitPlace> &place = placeOf(member, position);
            place && place->dimension == split->dimension &&
            place->digit > split->digit)
          ++place->digit;
    }
  }
  return taken;
}

TermAssignment chunkTermAssignmentAt(TermAssignment assignment,
                                     const TermChunk &chunk, int64_t count,
                                     size_t chunkAxis) {
  TermChunk major = chunk;
  major.extent = count;
  SmallVector<TermChunk> taken = takeChunkDigits(assignment, major);
  return chunkTermAssignment(assignment, taken, chunkAxis);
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
