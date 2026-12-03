#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_AXIS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_AXIS_H

// The chunk axis, for lowering and pricing a kernel one chunk at a time.
//
// A chunk of a kernel is one of `k` independent pieces of its work along a
// digit it treats independently, run one after another on the same device.
// Where a kernel is lowered in a module of its own (the cost path's scratch
// module, the single-term and single-kernel test passes), a chunk is lowered on
// a copy of that module's mesh with one more axis, the chunk axis, holding the
// chunk digit like any held digit. The base cases and the Shardy carrier then
// lower the chunk as they lower any other placement, with no change to any
// kind.
//
// The chunk mesh:
// - The chunk axis is the last and most minor axis, of extent `k` at id
//   stride 1, and every real axis's id stride is multiplied by `k`.
// - Ids stay dense, and the id `id·k + j` decodes to the real device's own
//   coordinates and chunk coordinate `j`. The lowered chunk reads its
//   coordinates from its partition id argument, which its caller sets to
//   `id·k + j`.
// - A chunk digit is one the term doesn't communicate over, and a base case
//   reads a held digit it doesn't communicate over only through its decoded
//   coordinate. So a collective a base case builds may name the chunk axis,
//   but each of its chunk-axis atoms is a no-op.
// - A StableHLO communication op holds literal device ids, which its helper
//   numbers on the real mesh (getRealAxes), so every chunk's copy is the same
//   op; only its channel, given where each copy is placed, tells them apart.
//
// The program's mesh never has the axis: collective planning, the memory
// account and the search see only real axes.

#include "GrammarRegistry.h"
#include "NormalizedCollective.h"
#include "Utilities.h"
#include "mlir/IR/OwningOpRef.h"

#include <string>
#include <variant>

namespace mlir::enzyme::distributed {

// The discardable unit attribute that marks a mesh copy whose last axis is the
// chunk axis.
inline constexpr llvm::StringLiteral kChunkAxisAttrName =
    "distributed.chunk_axis";

// Whether `mesh` with a chunk axis of `extent` appended numbers no more
// devices than a mesh may (the PhysicalMesh verifier's bound).
bool fitsChunkAxis(PhysicalMeshOp mesh, int64_t extent);

// A detached copy of `mesh` with a chunk axis of extent `extent` appended, the
// real axes' id strides multiplied by `extent`. Its symbol is the mesh's, so
// IR naming the mesh resolves to the copy in a module holding it instead. The
// chunk axis's link values are placeholders: no collective communicates over
// it, so they are never read. Fails, with an error on `mesh`, when the copy
// would number more devices than a mesh may (fitsChunkAxis).
FailureOr<OwningOpRef<PhysicalMeshOp>> withChunkAxis(PhysicalMeshOp mesh,
                                                     int64_t extent);

// The index of `mesh`'s chunk axis (its last), or none for a mesh without one.
std::optional<size_t> getChunkAxis(PhysicalMeshOp mesh);

// The axes of the real mesh behind `mesh`. Device ids that a lowering writes
// into the program (a permute's pairs) are numbered on these, so each chunk's
// copy of the op is the same op.
// - For a chunk mesh (from withChunkAxis): its axes without the chunk axis,
//   each id stride divided by the chunk axis's extent.
// - For any other mesh: its own axes.
SmallVector<PhysicalCommAxisType> getRealAxes(PhysicalMeshOp mesh);

// One digit a chunk takes: its place on a tensor, and the extent taken of it,
// the whole digit or its major part.
struct ChunkDigit {
  DigitPlace place;
  int64_t extent;
};

// The chunk count a debug pass's chunk attribute gives by its `extents`: their
// product. The reason instead, completing "the chunk's `extents` ...", when
// the list is empty, an extent is below 2, or the product passes 64 bits.
std::variant<int64_t, std::string> chunkCountOf(ArrayRef<int64_t> extents);

// The extents `count` chunks take of digits of extents `extents`, read in
// order: each digit whole while its extent divides what remains of the count,
// then the major part of the next when what remains divides its extent. No
// digit is recut, so a digit of 6 gives 2, 3 or 6 chunks but not 4, and 2·3
// gives 2 or 6 but not 3. When the digits don't reach `count` exactly, the
// reason instead. `count` and every extent are at least 2.
std::variant<SmallVector<int64_t>, std::string>
takeChunkExtents(ArrayRef<int64_t> extents, int64_t count);

// The digits `count` chunks take of `tensor` (takeChunkExtents), from its
// unheld digit at `place` on in the tile's row-major local order: the rest of
// the local dimension that holds `place`, then the following local
// dimensions. Digits of extent 1 hold no index and are passed over. So a chunk
// of several digits is one contiguous range of the tile, which a slice can
// cut. The digit at `place` is unheld and of extent at least 2.
std::variant<SmallVector<ChunkDigit>, std::string>
chunkDigitsFrom(const TensorAssignment &tensor, DigitPlace place,
                int64_t count);

// The digit a term's chunk holds: per tensor position, the place of the chunk
// digit, or none for a tensor that doesn't carry it (it is read whole by every
// chunk). A chunk of several digits has one TermChunk per member.
struct TermChunk {
  // The digit's whole extent as termChunkAt and the search produce it. As a
  // member of a chunk (takeChunkDigits, chunkTermAssignment), the extent the
  // chunk takes of the digit instead, which is less than the whole only for
  // the last member.
  int64_t extent;
  SmallVector<std::optional<DigitPlace>> inputs, outputs;
};

// `assignment` on a chunk mesh (withChunkAxis) whose chunk axis is
// `chunkAxis`: one more mesh digit per member of `members`, cutting the chunk
// axis major-first (each at the stride of the members after it), held by each
// tensor at the member's place and dropped from its local order. A local
// dimension left with no digit stays, of extent 1, so local ranks don't
// change. The places must be unheld digits of their member's extent, and the
// members' extents multiply to the chunk axis's.
TermAssignment chunkTermAssignment(const TermAssignment &assignment,
                                   ArrayRef<TermChunk> members,
                                   size_t chunkAxis);

// Takes `members` of `assignment`, in place, at their extents: every member is
// its digit whole but the last, which may take the digit's major part. In each
// tensor that places that digit, the digit then becomes its major part and the
// rest, which follows it in its dimension and in its local dimension. Returns
// the members at their places after the split, for chunkTermAssignment.
SmallVector<TermChunk> takeChunkDigits(TermAssignment &assignment,
                                       ArrayRef<TermChunk> members);

// One chunk of `count` along `chunk`'s digit: `assignment` with the digit's
// major part of extent `count` taken (takeChunkDigits) and held on the chunk
// axis `chunkAxis` (chunkTermAssignment). `count` divides the digit's extent.
TermAssignment chunkTermAssignmentAt(TermAssignment assignment,
                                     const TermChunk &chunk, int64_t count,
                                     size_t chunkAxis);

// The partition id chunk `index` of `count` runs with, `id·count + index`,
// from the device's `partitionId`, built at `builder`.
Value buildChunkPartitionId(OpBuilder &builder, Location loc, Value partitionId,
                            int64_t count, int64_t index);

// Whether every mesh atom of `form` on `chunkAxis` is a no-op: the collective
// doesn't communicate over the chunk axis.
bool leavesChunkAxisAlone(const NormalizedCollective &form, size_t chunkAxis);

// `form`, the normal form of a collective built on a chunk mesh, without its
// chunk-axis atoms, which must all be no-ops (leavesChunkAxisAlone): one
// chunk's collective, at the chunk's payload, on the real mesh.
NormalizedCollective withoutChunkAxis(NormalizedCollective form,
                                      size_t chunkAxis);

// The IR counterpart of withoutChunkAxis: emits, at `builder`'s insertion
// point, one chunk's collective on the real `mesh`, reading `input`.
//
// `collective` is an atomic collective built on a chunk mesh (with axes
// `chunkMeshAxes`) that copies `mesh`; every one of its chunk-axis atoms must
// be a no-op (leavesChunkAxisAlone). The result has fresh axis operands and
// reduction bodies cloned from `collective`'s.
CollectiveAndAwait
buildWithoutChunkAxis(OpBuilder &builder, Location loc,
                      DistributedCollectiveOp collective,
                      ArrayRef<PhysicalCommAxisType> chunkMeshAxes,
                      PhysicalMeshOp mesh, Value input);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_CHUNK_AXIS_H
