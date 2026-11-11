#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_NORMALIZED_COLLECTIVE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_NORMALIZED_COLLECTIVE_H

#include "CollectiveAtoms.h"

#include "mlir/IR/Types.h"

#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// The normal form of an atomic distributed.Collective, as consumed by the
// collective decomposer and cost model.
//
// NormalizedCollective and everything it contains is a plain value type with
// no MLIR values, operations or types, so it can be copied, hashed and
// memoized independently of the IR it came from.
//
// A mapping pair (L -> R) sends input digit L to output digit R. Every mesh
// atom (indivisible digit of a physical mesh axis) has an `in` role (where its
// input digit goes) and an `out` role (where its output digit comes from).
// Together they say which communication primitive the atom needs (see RolePair
// and classify).

// Where a mesh atom's digit goes (`in`) or comes from (`out`).
//   in  Tile: the pair is (mesh atom -> OutTile atom): data along the mesh atom
//       is gathered into the local tile.
//   out Tile: the pair is (InTile atom -> mesh atom): the tile atom is
//       sliced or scattered onto the mesh atom.
//   Piece: the atom is one of several atoms of an indivisible piece (see
//       IndivisiblePiece), which relates its input-side atoms to its
//       output-side atoms as a whole.
enum class AtomRole {
  // In only: the atom is a member of a reduction group.
  Reduced,
  // The digit is the tile atom `partner` (in: an OutTile atom the digit goes
  // to, out: an InTile atom the digit comes from).
  Tile,
  // The digit goes to / comes from the other mesh atom `partner`.
  Mesh,
  // The digit is broadcast to, or drawn from, a replication.
  Replicate,
  // The atom is part of an indivisible piece of the collective's `pieces`.
  Piece,
};

// Where an atom sits in an indivisible piece: the index into
// NormalizedCollective::pieces, and the position within the piece's side that
// holds the atom (`lhs` for a mesh atom's in role or an input tile atom, `rhs`
// for an out role or an output tile atom), major-first.
struct PiecePlace {
  size_t piece;
  size_t position;
};

struct MeshAtomRole {
  AtomRole kind;
  // Meaningful for Tile and Mesh only.
  AtomLabel partner{AtomSpace::Mesh, 0, 0};
  // Set for Piece only.
  std::optional<PiecePlace> place;
};

// A mesh atom, with its extent and stride within its physical axis. Extent-1
// atoms are omitted, as they carry no data.
struct MeshAtom {
  size_t axis;
  size_t atom;
  uint64_t extent;
  uint64_t stride;
  MeshAtomRole in;
  MeshAtomRole out;
};

// An atom of the per-device input or output tile (extent-1 atoms omitted).
// `partner` is the atom on the other end of the pair that mentions it, if any:
// a mesh atom (the tile digit becomes / comes from a mesh digit), a tile atom
// of the other side (a device-local relabeling that involves no mesh
// communication), or a replicate atom. A tile atom of an indivisible piece has
// no single partner; `place` locates it in the piece instead.
struct TileAtom {
  bool isInput;
  size_t dim;
  size_t atom;
  uint64_t extent;
  std::optional<AtomLabel> partner;
  std::optional<PiecePlace> place;
};

// An indivisible stretch of a mapping pair: its two sides cut the same index
// range at borders that don't nest (3*2 against 2*3, or a 4-mesh digit against
// a local 3), so no finer atoms match one to one and the whole stretch is
// relabeled as a unit. `lhs` and `rhs` list the atoms of each side,
// major-first; the atoms of either side multiply to `extent`. A piece holds no
// replicate atom.
struct IndivisiblePiece {
  std::vector<AtomLabel> lhs, rhs;
  uint64_t extent;

  // True when every atom of the piece is a mesh atom: the piece only permutes
  // mesh digits and touches no tile.
  bool meshOnly() const {
    auto isMesh = [](const AtomLabel &label) {
      return label.space == AtomSpace::Mesh;
    };
    return llvm::all_of(lhs, isMesh) && llvm::all_of(rhs, isMesh);
  }
};

// How a collective's reduction body combines values. None means the
// collective reduces nothing; Unknown is a body that is not a single
// recognized associative op.
enum class ReductionKind { None, Unknown, Add, Min, Max, Mul, And, Or, Xor };

struct NormalizedCollective {
  // Every atom of every mesh axis the collective's mesh operands touch,
  // ordered by axis, then atom (major-first).
  std::vector<MeshAtom> meshAtoms;
  // Input-tile atoms in dim order, then output-tile atoms in dim order. Tile
  // atoms paired only with other tile atoms are kept here rather than in a
  // separate list: they are free, but their extents decide which tile atoms a
  // peeling reduce-scatter may target.
  std::vector<TileAtom> tileAtoms;
  // The indivisible pieces, in mapping-pair order. Every atom in a piece has a
  // Piece role (mesh atoms) or a `place` (tile atoms); atoms of aligned
  // pairs are not listed here.
  std::vector<IndivisiblePiece> pieces;
  // Bytes of the per-device input tile, the payload every primitive of the
  // decomposition starts from.
  int64_t payloadBytes = 0;
  // Bytes of one tensor element.
  int64_t elementBytes = 1;
  // Elements of the per-device input tile. A step's legality (whether an
  // atom's extent evenly divides what it moves) is decided on elements: an
  // element width that shares a factor with the extent can make the byte
  // count divide evenly when the element count does not.
  int64_t payloadElements() const {
    assert(payloadBytes % elementBytes == 0 &&
           "payload must be a whole number of elements");
    return payloadBytes / elementBytes;
  }
  // The one kind shared by all reduction groups, or None without a reduction.
  // Collectives whose groups use different bodies are unsupported.
  ReductionKind reductionKind = ReductionKind::None;
};

// The communication primitive a mesh atom's (in, out) roles call for.
enum class RolePair {
  AllReduce,         // (Reduced, Replicate)
  ReduceScatter,     // (Reduced, Tile)
  ReduceThenPermute, // (Reduced, Mesh)
  AllGather,         // (Tile, Replicate)
  TileToTile,        // (Tile, Tile): all-to-all, or gather then slice
  LocalSlice,        // (Replicate, Tile): free
  NoOp,              // (Replicate, Replicate) or a mesh atom feeding itself
  Permute,           // every other combination involving a mesh partner
  PieceMember,       // (Piece, any) or (any, Piece): mesh-coupled through its
                     // piece
};

// Maps an atom's roles to the primitive they call for.
//
// Combinations with no dedicated row that involve a mesh partner are all
// Permute: (Tile, Mesh), (Replicate, Mesh), (Mesh, Tile), (Mesh, Replicate)
// and (Mesh, Mesh) between two different atoms. Some of these also imply a
// slice, gather or broadcast, and their cost depends on the partner atom's
// role, so the decomposer resolves them per connected component (a pure
// permutation cycle stays a permute, anything else is half-split). A Piece role
// on either side is PieceMember, and such an atom is mesh-coupled to the rest
// of its piece. A reduced atom whose out role is Piece is PieceMember too, not
// a reduction row.
// `atom`'s own identity is needed to tell a mesh atom feeding itself (NoOp)
// from a genuine permutation.
RolePair classify(const MeshAtom &atom);

const char *toString(AtomRole role);
const char *toString(RolePair pair);
const char *toString(ReductionKind kind);

// One line per mesh atom (extent, stride and in/out roles with their partners
// or piece places), tile atom (extent, partner, piece place) and indivisible
// piece, then the reduction kind and payload bytes. Two collectives with equal
// descriptions and element bytes have equal normal forms.
std::string
describeNormalizedCollective(const NormalizedCollective &normalized);

// The bytes of one element of `type`: an integer or float rounded up to whole
// bytes, or a complex of them.
int64_t elementBytesOf(Type type);

// Builds the normal form of an atomic collective.
//
// `resolution` must satisfy isCollectiveAtomic. An aligned piece relates one
// atom to one atom, as in the roles above; an indivisible piece becomes an
// entry of `pieces` and gives its atoms Piece roles. Every mesh atom must
// appear on both sides of a mapping pair or reduction (explicit replication has
// run), and reductions must be over mesh atoms only; violations are asserted,
// not reported. `reductionKind` must be None exactly when there are no
// reduction groups.
NormalizedCollective
buildNormalizedCollective(const CollectiveResolution &resolution,
                          ArrayRef<int64_t> inputTile,
                          ArrayRef<int64_t> outputTile, int64_t elementBytes,
                          ReductionKind reductionKind);

// Reads the tile shapes, element width and reduction kinds off `collective`,
// resolves it, and builds its normal form. On failure (a structural
// resolution error, no common atoms, a resolution that is not atomic, or an
// indivisible piece holds a replicate atom) returns nullopt and sets
// `failureReason`.
std::optional<NormalizedCollective>
normalizeCollective(DistributedCollectiveOp collective,
                    ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                    std::string &failureReason);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_NORMALIZED_COLLECTIVE_H
