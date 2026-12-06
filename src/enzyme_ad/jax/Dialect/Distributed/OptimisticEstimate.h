#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPTIMISTIC_ESTIMATE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPTIMISTIC_ESTIMATE_H

#include "mlir/IR/Block.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>

namespace mlir::enzyme::distributed {

// The memory side of the optimistic estimate: the bytes a kernel body moves
// through memory under perfect fusion.
//
// - Each kernel input is read once by each library call reading a view of it
//   and each contraction reading it, and once by all its other readers
//   together, which read only what slices and gathers return. The inputs are
//   the body's arguments and the values it captures from above, other than
//   constants, which are free as they are inside the body.
// - Each result is written once. One made by a dynamic_update_slice that
//   writes in place (KernelLayouts::writesInPlace) writes only its update;
//   any other such result writes the whole result and the update. An update in
//   place reads none of the input it updates, and the result is the input's
//   storage: reads of the result count as reads of the input.
// - Intermediates between ops that fuse are free, and so are views: a value
//   whose elements are a buffer's in the buffer's own row-major order (a
//   reshape, or a run of reshapes and transposes that moves nothing) is that
//   buffer. A view of an input returned as a result is neither read nor
//   written.
// - A library call (isLibraryCall) takes whole buffers in the layout its op
//   states, so nothing fuses into it: it is a pass of its own, and each
//   buffer it shares with a neighbour that is not a view is written and read:
//   - an operand that is a relayout, or a view of a buffer a fusing op
//     computes (a pad), is written once by the pass that makes it and read
//     by each call that reads it. The write is counted here, unless the
//     buffer is also returned, where the boundary counts it;
//   - a result is written by the call and read once by each library call
//     reading a view of it and each contraction reading it, and once by all
//     its other readers together (a relayout pass, an elementwise op), which
//     read only what slices after them keep, as an input's readers do. The
//     write is counted here, unless the result is also returned as a view,
//     where the boundary counts it.
//   A contraction is no such pass: its dimension numbers absorb a relayout,
//   and it takes a computed operand (a dot_general of a negate) free, though
//   it reads its operands itself.
//   Only the body's top-level ops are visited, so a library call inside a
//   region (a while loop's body) is charged nothing.
//
// Byte sizes are staticTensorBytes' (ComputeCost.h); a value without a static
// size counts 0 bytes and is counted as skipped.

// A mixed-radix digit of a buffer's row-major index: its stride in the
// buffer's flat index and its extent. A reshape that cuts a digit splits it
// into digits of the same span.
struct LayoutDigit {
  int64_t stride;
  int64_t extent;
};

// Identifies a value's elements and their order: equal for two values with
// the same elements in the same order.
struct ElementIdentity {
  // The buffer, or the transpose that made an unknown order.
  Value owner;
  // Empty for a view; else the merged digits' strides and extents.
  llvm::SmallVector<int64_t> order;

  bool operator==(const ElementIdentity &other) const {
    return owner == other.owner && order == other.order;
  }
};

// Where a value's elements sit in the buffer they belong to.
struct BufferLayout {
  // The kernel input or op result the elements belong to.
  Value buffer;
  // Per dimension of the value, the buffer's digits it spans, major first.
  // Extents of 1 span no digit.
  llvm::SmallVector<llvm::SmallVector<LayoutDigit, 2>> dims;
  // False for a value without a static, non-empty shape, past a reshape
  // that cuts a digit unevenly (2x3 to 3x2), and past a transpose of such a
  // value. `dims` is then empty.
  bool known = true;
  // The elements are in the buffer's own order. An uneven reshape keeps its
  // operand's verdict, since a reshape moves nothing.
  bool inBufferOrder = true;
  // For an unknown layout out of the buffer's order: the identity its order
  // had when it was last known, which a reshape keeps. A transpose of an
  // unknown layout makes a new order, identified by the transpose's result.
  ElementIdentity unknownOrder;

  bool isView() const { return inBufferOrder; }
};

// A use of a buffer's elements by an op that is not a view or relayout of
// them, or by the kernel's terminator (a result).
struct LayoutReader {
  // The reading op in the kernel body: the ancestor there of a use nested in a
  // region.
  Operation *user;
  unsigned operandIndex;
  // The view or relayout of the buffer that `user` reads.
  Value read;

  bool isReturn() const;
};

// The layout of every value of a kernel body, from one walk over its top-level
// ops.
//
// A layout moves through an op as follows:
// - reshape, bitcast_convert, and a broadcast_in_dim that keeps the element
//   count with rising broadcast dimensions: the digits are cut again into the
//   new dimensions;
// - transpose: the dimensions are permuted. Of an unknown layout, a transpose
//   that moves an extent over 1 makes a relayout of a new, unknown order;
// - optimization_barrier: each result takes its operand's layout;
// - anything else makes buffers of its own, one digit per extent over 1.
// These movement ops make no buffer: their results are views or relayouts of
// their operand's buffer.
class KernelLayouts {
public:
  explicit KernelLayouts(Block &body);

  const BufferLayout &of(Value value) const;

  // The body's arguments, then the non-constant values it captures.
  llvm::ArrayRef<Value> inputs() const { return inputValues; }
  bool isInput(Value value) const {
    return llvm::is_contained(inputValues, value);
  }

  // A view is its buffer's elements in order. A relayout with a known layout
  // is identified by its buffer and its digits, with digits that are
  // contiguous in the buffer merged, so the identity doesn't depend on how a
  // reshape cut them. A relayout with an unknown layout has its
  // `unknownOrder`.
  ElementIdentity identity(Value value) const;

  // The readers of `buffer`, found through its views and relayouts and
  // through updates that write it in place, one per use: an op that reads the
  // buffer twice is two readers.
  llvm::SmallVector<LayoutReader> readers(Value buffer) const;

  // Whether dynamic_update_slice `update` writes its operand in place: the
  // operand is a view of an input, every other reader of that input can run
  // before the update (readersCanRunBefore, ComputeCost.h) and no later
  // update writes the input in place. The input is taken as donated, since
  // the estimate is a lower bound. The update then reads none of the input.
  bool writesInPlace(Operation *update) const {
    return inPlaceUpdates.contains(update);
  }

private:
  void placeOp(Operation &op);
  void placeBuffer(Value value);

  Block &body;
  llvm::SmallVector<Value> inputValues;
  llvm::DenseMap<Value, BufferLayout> layouts;
  llvm::DenseSet<Operation *> movementOps;
  llvm::DenseSet<Operation *> inPlaceUpdates;
};

struct OptimisticMemory {
  // Input reads and result writes.
  double boundaryBytes = 0;
  // Buffers made inside the body and written and read at library calls.
  double intermediateBytes = 0;
  // Values without a static size, counted as 0 bytes (ComputeCost.h, R6, R7).
  size_t numSkipped = 0;

  double bytes() const { return boundaryBytes + intermediateBytes; }
};

// An op the target's compiler hands to a routine that takes whole buffers in
// the layout the op states: fft, sort, cholesky, triangular_solve, and a
// custom_call the grammar treats as a batched call (isBatchedCustomCall, the
// solver calls among them), and enzymexla.linalg.tridiagonal_solve, which each
// backend lowers to a library routine or a loop of its own. Another
// custom_call may be pointwise, such as mhlo.erf, which fuses. Contractions are
// not library calls: their dimension numbers can absorb a transpose.
bool isLibraryCall(Operation *op);

// dot_general, dot or convolution: a routine that reads each of its operands
// itself, but whose dimension numbers can absorb a transpose.
bool isContraction(Operation *op);

// The bytes `body` moves through memory under perfect fusion. `body` is a
// distributed.DistributedKernel's body or a dumped `func.func @kernel`'s.
OptimisticMemory optimisticKernelMemory(Block &body);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPTIMISTIC_ESTIMATE_H
