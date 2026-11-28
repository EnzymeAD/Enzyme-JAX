#include "ChunkAxis.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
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

} // namespace mlir::enzyme::distributed
