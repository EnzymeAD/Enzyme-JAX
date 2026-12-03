// A kind's local tile in blocked form, split along its own dimensions into
// runs and blocks, and the exchange of strips between neighbouring blocks
// (Stencil.cpp, Rotate.cpp).

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_BLOCKEDTILE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_BLOCKEDTILE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/DenseMap.h"

#include <utility>

namespace mlir::enzyme::distributed {

// One own dimension of a local tile, cut where its least significant held
// digit is (if any):
// - its run, the local digits below that digit, contiguous elements of length
//   `runLength` (the whole local dimension when none is held);
// - its blocks, numbered by the digits from that digit up, held or local, in
//   digit order. A device holds `localBlocks` of them, which its local digits
//   above the cut tell apart.
struct BlockedDimension {
  bool held = false;
  // The digits from the least significant held one up.
  int64_t blockDigits = 0;
  int64_t runLength = 1;
  int64_t localBlocks = 1;
  int64_t blocks = 1;
};

// The `ownRank` dimensions of `tensor` from `firstOwnDimension` on, the own
// ones, as blocked dimensions.
SmallVector<BlockedDimension>
getBlockedDimensions(const TensorAssignment &tensor, int64_t ownRank,
                     int64_t firstOwnDimension = 0);

// Whether no local digit of `tensor`'s `dimension` sits between two held
// ones, so that its held digits number consecutive blocks.
bool holdsConsecutiveBlocks(const TensorAssignment &tensor, int64_t dimension);

// What a strip past the tensor's ends holds.
enum class Boundary {
  // Zeros.
  Zero,
  // The tensor's other end: the dimension is cyclic.
  Periodic,
};

// Which neighbour of a block a strip comes from.
enum class Side { Before, After };

// Where the blocked form puts the batch dimensions' local digits.
enum class BatchPlacement {
  // As one leading axis, so that batch and blocks are adjacent (the stencil's
  // convolutions read them as one batch dimension).
  Leading,
  // Where they are: those of the batch dimensions before the own ones as one
  // leading axis and those after as one trailing axis, so that a tile in
  // natural order whose own dimensions' block digits are all held is already
  // in blocked form, with no transpose.
  InPlace,
};

// One device's tile of `tensor`, whose `ownRank` dimensions from
// `firstOwnDimension` on are the kind's own and the rest batch, in the
// blocked form [blocks_0, ..., blocks_d-1, run_0, ..., run_d-1] with batch
// axes around it (BatchPlacement): each own dimension's local block digits,
// then each own dimension's run digits. A batch axis is present only where
// the tensor has batch dimensions to put there. The methods number the own
// dimensions from 0.
//
// Along an own dimension, each local block's neighbour strips are the
// elements of the blocks before and after it nearest to it: the last elements
// of the block before and the first of the block after (neighbourStrips).
// When the dimension's local block digits all sit above its held ones
// (holdsConsecutiveBlocks), the held digits number consecutive blocks, so the
// neighbours of a device's blocks are on the devices next to it in the group
// of mesh digits holding the dimension, and one shift over that group
// (buildShiftPermute) moves each side's strips. At the group's two ends the
// neighbour is a local block further along, so the device at either end moves
// what it received one local block along, the boundary entering at the
// tensor's ends. With a periodic boundary and a single local block, the
// cyclic shift alone is right, so the end devices move nothing.
class BlockedTile {
public:
  BlockedTile(LoweringContext &context, const TermAssignment &assignment,
              const TensorAssignment &tensor, int64_t ownRank,
              BatchPlacement placement = BatchPlacement::Leading,
              int64_t firstOwnDimension = 0);

  ArrayRef<BlockedDimension> getDimensions() const { return dimensions; }
  // The number of batch axes leading the blocked form, 0 or 1.
  int64_t getBatchAxes() const { return leadingBatchAxes; }
  int64_t getBlockAxis(int64_t dimension) const {
    return leadingBatchAxes + dimension;
  }
  int64_t getRunAxis(int64_t dimension) const {
    return leadingBatchAxes + ownRank + dimension;
  }
  // The number of batch elements a device holds: the product of its local
  // batch digits.
  int64_t getLocalBatch() const;
  int64_t getLocalBlockCount() const;

  // `local`, the tile in the assignment's local layout, in blocked form.
  Value toBlocked(Value local);
  // The inverse of toBlocked: `blocked`, of the blocked shape toBlocked
  // gave, back in the local layout.
  Value fromBlocked(Value blocked);

  // The number of each of `dimension`'s local blocks, as an i64 tensor of
  // shape [local blocks]: its block digits at their strides among them, held
  // ones read off the device coordinates. Built once per dimension.
  Value getBlockNumbers(int64_t dimension);

  // For each local block of `blocked` along held `dimension`, which
  // holdsConsecutiveBlocks, the last `width` elements of the block before it
  // and the first `width` of the block after it, in blocked form with
  // `width` along the run. Each must fit in a run.
  std::pair<Value, Value> neighbourStrips(Value blocked, int64_t dimension,
                                          int64_t width, Boundary boundary);

  // One side of neighbourStrips, for any `dimension` whose held digits (if
  // any) holdsConsecutiveBlocks. With none held, every neighbour is one of
  // the device's own blocks, the boundary entering at the tensor's ends.
  Value neighbourStrip(Value blocked, int64_t dimension, Side side,
                       int64_t width, Boundary boundary);

  // `width` elements of `blocked`'s run along `dimension` from `start`.
  Value sliceRun(Value blocked, int64_t dimension, int64_t start,
                 int64_t width);

private:
  // The mesh digits holding `dimension`'s block digits, major first, and this
  // device's position among them.
  struct HoldingGroup {
    SmallVector<MeshDigit> digits;
    Value position;
    int64_t size = 1;
  };

  // The tensor dimension of own dimension `dimension`.
  int64_t getTensorDimension(int64_t dimension) const {
    return firstOwnDimension + dimension;
  }
  // Whether `place`, a digit of an own dimension, is one of its block digits.
  bool isBlockDigit(DigitPlace place) const {
    return place.digit <
           dimensions[place.dimension - firstOwnDimension].blockDigits;
  }
  // The product of the local digits of `tensor`'s dimensions [begin, end).
  int64_t getLocalExtent(int64_t begin, int64_t end) const;
  SmallVector<int64_t> getBlockedPermutation() const;
  SmallVector<int64_t> getBlockedShape() const;
  Value buildBlockNumbers(int64_t dimension);

  // With `withPosition` false, the position is left null and no op is
  // emitted.
  HoldingGroup getHoldingGroup(int64_t dimension, bool withPosition = true);
  // Whether this device is at position `end` of `group`.
  Value isAtPosition(const HoldingGroup &group, int64_t end);

  // The strip of `blocked`'s run along `dimension` from `start`, `width`
  // long, as [local blocks, width, rest]; `rest` holds the batch and the
  // other own dimensions. `stripShape` receives the strip's shape before that
  // reshape, for fromStripArray.
  Value toStripArray(Value blocked, int64_t dimension, int64_t start,
                     int64_t width, SmallVector<int64_t> &stripShape);
  // The inverse of toStripArray: `array` [local blocks, width, rest] back in
  // blocked form, `width` along the run.
  Value fromStripArray(Value array, int64_t dimension,
                       ArrayRef<int64_t> stripShape);
  // The blocked form's axes with `dimension`'s block and run axes first.
  SmallVector<int64_t> getStripPermutation(int64_t dimension,
                                           int64_t blockedRank) const;
  // `array` [local blocks, width, rest] with its local blocks moved one
  // along, later (`offset` 1) or earlier (-1), the boundary entering.
  Value moveLocalBlocks(Value array, int64_t offset, Boundary boundary);
  // On a group of two devices a shift by one either way is the same swap, so
  // the strip arrays `first` and `last` travel in one permute, stacked.
  // Returns the other device's last strips and its first strips.
  std::pair<Value, Value> shiftBothWaysOnPair(Value first, Value last,
                                              ArrayRef<MeshDigit> group);

  LoweringContext &context;
  OpBuilder &builder;
  Location loc;
  const TermAssignment &assignment;
  const TensorAssignment &tensor;
  int64_t ownRank;
  BatchPlacement placement;
  int64_t firstOwnDimension;
  // The number of batch axes before and after the blocks and runs, each 0 or
  // 1.
  int64_t leadingBatchAxes, trailingBatchAxes;
  SmallVector<BlockedDimension> dimensions;
  // toBlocked's permutation of the local digits, and the shapes it passed
  // through, for fromBlocked.
  SmallVector<int64_t> permutation, permutedShape, localShape;
  llvm::DenseMap<int64_t, Value> blockNumbers;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_BLOCKEDTILE_H
