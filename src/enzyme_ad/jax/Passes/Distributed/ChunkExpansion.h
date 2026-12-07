#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_EXPANSION_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_EXPANSION_H

// The expansion of chunk runs (ChunkAttribute.h) in the per-device program:
// each item becomes `k` copies, one per chunk, with the tiles between items
// passed chunk by chunk.
//
// Data between items:
// - an item reads chunk `j` of a tile another item of its run writes in the
//   same number of chunks directly; where the two hold different prefixes of
//   the run's chunk digits, a partial join (several chunks concatenated) or a
//   partial split (a chunk sliced) regroups them;
// - a tile from outside the run enters through a split, one static slice per
//   chunk, each placed directly before its first reader;
// - a tile that something outside the run reads whole (or an item of the run
//   that doesn't chunk it) leaves through a join, one concatenate placed after
//   its last chunk and the collectives that chunk releases.
// Splits and joins are local kernels. The program holds no chunk attribute
// afterwards, only kernels and collectives.
//
// Order:
// Consecutive items of one run in one block form a group and are emitted
// together where the group ends:
// - the kernels stage by stage, and within a stage chunk-major: chunk `j`
//   through every kernel of the stage, by position, before chunk `j + 1`. With
//   different chunk counts in a stage, an item of `k` chunks out of `K` takes
//   its turn at every `K / k`-th step. A copy whose chunks aren't all there
//   at its turn waits for them when each one it lacks comes from an item
//   placed before it in (stage, position) order (through a collective, the
//   item that collective reads; a waiting item counts as placed before), as
//   when a coarse item reads a finer one of its stage. Lacking a chunk from
//   an item placed after it is an order error;
// - a collective's copy as soon as what it reads is there. The rollout starts
//   a collective when what it reads is done, wherever it sits, so placing it
//   early costs the schedule nothing and leaves a backend that runs ops in
//   order the most room.
// Collectives reading one another's chunks form a chain. Copy `j + 1` of a
// chain's head reads its chunks through an optimization barrier with copy
// `j` of the collectives ending the chain, and goes only once they are
// emitted. The search prices a chain's copies as collectives of their own,
// one after another (`expand` in ChunkRuns.h), and the dependence keeps a
// backend's combiner (XLA's) from merging them back into one collective,
// which would leave the splits and joins with no overlap to pay for. The
// later collectives of a chain read the head's copies directly, so passes
// that fuse a chain's collectives still see them.
// An item of the run not next to the others is a group of its own, expanded
// where it is; its tiles still pass chunk by chunk.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

#include <functional>
#include <map>
#include <tuple>

namespace mlir::enzyme::distributed {

// Where a tile's chunks start, at the major end of its chunk digits: the
// local dimension holding that digit and the product of the extents of that
// dimension's digits major to it. Chunk `j` of `k` is then the `j`-th of `k`
// equal contiguous parts, in row-major order, of the rest of the tile from
// there, within each of `outer` blocks. A count larger than what is left of
// the dimension continues into the following dimensions, as the chunk digits
// do (chunkDigitsFrom). Items reading and writing one tile chunk it alike
// exactly when their geometries are equal: the chunks of one count are then
// the same elements, and those of counts dividing one another nest.
struct ChunkGeometry {
  int64_t dimension;
  int64_t outer;

  bool operator==(const ChunkGeometry &other) const {
    return dimension == other.dimension && outer == other.outer;
  }
  bool operator!=(const ChunkGeometry &other) const {
    return !(*this == other);
  }
};

// The geometry of the unheld digit at `place` of `tensor`'s tile.
ChunkGeometry getChunkGeometry(const TensorAssignment &tensor,
                               DigitPlace place);

// `value` before the anchors (AnchorPartitioning) that restate its layout.
Value throughAnchors(Value value);

// The type of chunk `j` of `count` of a tile of type `tile` with geometry
// `geometry`. Each dimension from the geometry's on gives all of what is left
// of it while that divides what remains of the count, then the next its major
// part; the chunk digits (takeChunkExtents) always cut the tile so.
RankedTensorType getChunkType(RankedTensorType tile,
                              const ChunkGeometry &geometry, int64_t count);

// An item of a chunk run, lowered once, whose copies the expansion emits.
struct ChunkedItem {
  // The op carrying the item's attribute (a kernel, or an edge's Await),
  // where errors about the item go.
  Operation *anchor;
  // The ops the item replaces, in program order: a kernel, or a collective
  // and its Await. They are erased once every item is expanded.
  SmallVector<Operation *> ops;
  ChunkItem item;
  // The tiles the item reads, at the per-device types it reads them at, each
  // with the geometry of its chunk digit, or none when every copy reads it
  // whole.
  SmallVector<OpOperand *> operands;
  SmallVector<RankedTensorType> operandTypes;
  SmallVector<std::optional<ChunkGeometry>> operandChunks;
  // The tiles the item writes, at their per-device types, each with the
  // geometry of its chunk digit, or none when it doesn't carry it: every
  // copy then writes the same whole tile, and the first copy's is kept.
  SmallVector<Value> results;
  SmallVector<RankedTensorType> resultTypes;
  SmallVector<std::optional<ChunkGeometry>> resultChunks;
  // A collective is emitted as soon as what it reads is there, a kernel in
  // chunk-major order.
  bool isCollective = false;
  // Emits copy `copy` before `builder`'s insertion point, reading per operand
  // its chunk `copy` (its whole tile when it has no chunk), and returns per
  // result its chunk `copy` (or whole tile). Fails with an error emitted.
  std::function<FailureOr<SmallVector<Value>>(OpBuilder &, int64_t copy,
                                              ValueRange inputs)>
      emit;
};

// Checks the runs `items`, every chunked item of a module in program order,
// form. Emits an error on an item and fails when
// - two items of a run hold chunk digits that aren't prefixes of one list;
// - a run's items aren't connected by the tiles they read and write;
// - an item and the item of its run whose tile it reads chunk that tile at
//   different places.
LogicalResult checkChunkRuns(ArrayRef<ChunkedItem> items);

// Expands groups of chunked items (see the header comment), keeping the
// chunks of every item's tiles for later groups of its run. Not reusable
// across modules.
class ChunkExpander {
public:
  // `items` are checkChunkRuns' items, which must outlive the expander.
  explicit ChunkExpander(ArrayRef<ChunkedItem> items);

  // Emits the copies of `group`, consecutive items of one run in one block,
  // with their splits and joins, where the group ends, and gives the joins to
  // every reader of a tile outside the run. Fails, with an error on an item,
  // when a tile it reads (from outside the group, or one an item writes)
  // isn't at the per-device type it reads it at, when its turn comes before
  // the chunk it reads (the run's stages and positions disagree with what
  // reads what), when something between the group's items reads one of its
  // tiles whole, or when its copy can't be emitted.
  LogicalResult expand(ArrayRef<const ChunkedItem *> group);

  // Whether `op` is an anchor that restates the layout of an item's tile and
  // that only items of the item's run read through, chunk by chunk. It passes
  // the chunks through, so it isn't rewritten and doesn't part the items it
  // sits between; eraseExpanded erases it.
  bool isTransparent(Operation *op) const;

  // Erases the ops of every expanded item and the transparent anchors.
  void eraseExpanded();

  // The join kernels built, in order. A copy reading a joined tile whole is
  // ready only once its join is built, which happens after the collectives a
  // copy releases (see `expand`).
  ArrayRef<Operation *> getJoins() const { return joins; }

private:
  // Whether `use` of an item's tile reads it whole: it is neither an item's
  // chunk read nor a transparent anchor's.
  bool readsWhole(OpOperand &use) const;

  // The chunks of a tile an item writes.
  struct Tiles {
    const ChunkedItem *item;
    // The whole tile's per-device type.
    RankedTensorType type;
    // Without a chunk: one entry, the first copy's whole tile.
    std::optional<ChunkGeometry> geometry;
    int64_t count;
    SmallVector<Value> chunks;
    // The whole tile, once its chunks are joined (or the first copy's).
    Value whole;
    bool needsJoin;
  };

  bool isOperandReady(const ChunkedItem &item, size_t operand,
                      int64_t copy) const;
  bool isReady(const ChunkedItem &item, int64_t copy) const;
  // The items writing the tiles copy `copy` of `item` reads and lacks.
  SmallVector<const ChunkedItem *> lackingProducers(const ChunkedItem &item,
                                                    int64_t copy) const;
  Value readInput(OpBuilder &builder, const ChunkedItem &item, size_t operand,
                  int64_t copy);
  LogicalResult emitCopy(OpBuilder &builder, const ChunkedItem &item,
                         int64_t copy);
  // Copy `copy` of the collective `item`'s result, null until emitted.
  Value collectiveCopy(const ChunkedItem &item, int64_t copy) const;
  // Whether a chain head's copy `copy` can go: the chain's copy before it
  // has been emitted.
  bool isChainReady(const ChunkedItem &item, int64_t copy) const;
  // Joins the tiles whose last chunk was emitted since the last call.
  void emitPendingJoins(OpBuilder &builder);

  // The operands items read chunk by chunk from an item of their own run,
  // directly or through anchors.
  llvm::DenseSet<OpOperand *> chunkReads;
  llvm::SetVector<Operation *> transparent;
  llvm::DenseMap<Value, Tiles> produced;
  // Splits and regroupings already built, by the tile they come from, its
  // geometry, the count and the chunk, so that readers share them.
  std::map<std::tuple<void *, int64_t, int64_t, int64_t, int64_t>, Value>
      slices;
  std::map<std::tuple<void *, int64_t, int64_t>, Value> regrouped;
  SmallVector<const ChunkedItem *> expanded;
  SmallVector<Value> pendingJoins;
  SmallVector<Operation *> joins;
  // Per head of a chain of collective items in a group, the items ending the
  // chain: a head's copy j + 1 is chained to their copies j.
  llvm::DenseMap<const ChunkedItem *, SmallVector<const ChunkedItem *>>
      chainEnds;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_EXPANSION_H
