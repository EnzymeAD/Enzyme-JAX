// A kind's local tile in blocked form, split along its own dimensions into
// runs and blocks, and the exchange of strips between neighbouring blocks
// (Stencil.cpp).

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

// The first `ownRank` dimensions of `tensor`, the own ones, as blocked
// dimensions.
SmallVector<BlockedDimension>
getBlockedDimensions(const TensorAssignment &tensor, int64_t ownRank);

// Whether no local digit of `dimension` sits between two held ones, so that
// its held digits number consecutive blocks.
bool holdsConsecutiveBlocks(const TensorAssignment &tensor, int64_t dimension);

// What a strip past the tensor's ends holds.
enum class Boundary {
  // Zeros.
  Zero,
};

// One device's tile of `tensor`, whose first `ownRank` dimensions are the
// kind's own and the rest batch, in the blocked form
// [batch, blocks_0, ..., blocks_d-1, run_0, ..., run_d-1]: the local batch
// digits (a leading axis only when the tensor has batch dimensions), then each
// own dimension's local block digits, then each own dimension's run digits.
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
// tensor's ends.
class BlockedTile {
public:
  BlockedTile(LoweringContext &context, const TermAssignment &assignment,
              const TensorAssignment &tensor, int64_t ownRank);

  ArrayRef<BlockedDimension> getDimensions() const { return dimensions; }
  // The number of batch axes leading the blocked form: 1 when the tensor has
  // batch dimensions, else 0.
  int64_t getBatchAxes() const { return batchAxes; }
  int64_t getBlockAxis(int64_t dimension) const {
    return batchAxes + dimension;
  }
  int64_t getRunAxis(int64_t dimension) const {
    return batchAxes + ownRank + dimension;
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

private:
  // The mesh digits holding `dimension`'s block digits, major first, and this
  // device's position among them.
  struct HoldingGroup {
    SmallVector<MeshDigit> digits;
    Value position;
    int64_t size = 1;
  };

  bool isBlockDigit(DigitPlace place) const {
    return place.digit < dimensions[place.dimension].blockDigits;
  }
  SmallVector<int64_t> getBlockedPermutation() const;
  SmallVector<int64_t> getBlockedShape() const;
  Value buildBlockNumbers(int64_t dimension);

  HoldingGroup getHoldingGroup(int64_t dimension);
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
  int64_t batchAxes;
  SmallVector<BlockedDimension> dimensions;
  // toBlocked's permutation of the local digits, and the shapes it passed
  // through, for fromBlocked.
  SmallVector<int64_t> permutation, permutedShape, localShape;
  llvm::DenseMap<int64_t, Value> blockNumbers;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_BLOCKEDTILE_H
