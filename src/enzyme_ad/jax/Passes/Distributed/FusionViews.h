#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_FUSIONVIEWS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_FUSIONVIEWS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <functional>

// The ops the memory accounts (the plan search's and the exported-program
// scorer's) count as views rather than buffers, because XLA fuses them into
// their readers.
//
// - A fused view holds no buffer of its own: each of its readers reads its
//   inputs' buffers instead, so those are held until the view's last reader.
//   A view of a view reads the first view's inputs in turn. Fused views are:
//   - unary elementwise ops (convert, negate, exponential, ...), broadcasts,
//     reshapes, transposes and bitcast_converts;
//   - elementwise ops of several inputs (add, divide, select, ...) whose every
//     input is held past the op's last reader anyway, so that fusing it
//     extends no input's life. One that would extend an input keeps its
//     buffer.
// - A view is materialized where a reader can't fuse it (materializesView): a
//   collective, a dot or convolution operand (a library call on GPU), a custom
//   call or other op XLA emits on its own, a buffer an update or scatter
//   writes in place, a function or loop result, a loop-carried value. So is a
//   view of a buffer a dynamic_update_slice overwrites in place, whose readers
//   can't wait for its input past the update. A materialized view is an
//   ordinary buffer, made where the program computes it and read by all its
//   readers.
// - A reshape or bitcast_convert is an alias (isAliasView): XLA makes it a
//   bitcast of its input's buffer, so it is never materialized itself. A
//   reader that can't fuse it materializes the nearest view before it that is
//   no alias, or reads the buffer under it when there is none.
//
// Assumptions
// - XLA:GPU's Triton GEMM fusions can absorb an operand's convert, broadcast or
//   transpose, and cuBLAS epilogues fuse a dot's readers; neither is modelled,
//   so a view read by a dot is always materialized.
// - An expensive unary op (exponential, log, ...) read in several places is
//   taken to be recomputed by each reader, though XLA may materialize it once.
// - A materialized view is held from where the program computes it, though
//   XLA's scheduler may compute it later, nearer its readers.
// - Whether an input is held past an op's last reader is judged in the
//   block's op order, an input read by a collective only to that collective,
//   and an input that is itself a view of several inputs only by its own
//   readers. Each errs towards keeping the buffer.
namespace mlir::enzyme::distributed {

// Whether a read by one of the plan search's own ops (DistributedDialect),
// such as a kernel's terminator, materializes the view it reads: the account
// owning that boundary decides. None means it doesn't.
using BoundaryReads = std::function<bool(OpOperand &)>;

// Whether `op` is an op that can be a fused view: a unary elementwise op, a
// broadcast, reshape or transpose, a bitcast_convert, or an elementwise op of
// several inputs.
bool isFusedView(Operation *op);

// Whether `op` is a fused view that aliases its input's buffer.
bool isAliasView(Operation *op);

// Whether `read`, a read of a fused view, can't fuse it. Reads from inside a
// nested region of another op (a branch or loop body capturing the view) can't;
// reads by another fused view can, as they pass it on.
bool materializesView(OpOperand &read, const BoundaryReads &boundary = {});

// The fused views of one account, with what it decided of each op cached:
// whether it holds a buffer depends on its readers and its inputs' readers.
class FusedViews {
public:
  explicit FusedViews(BoundaryReads boundary = {})
      : boundary(std::move(boundary)) {}

  // Whether `view`, a fused view's result or a value standing for one (a
  // kernel's operand), is materialized: a read of it, directly or through
  // aliases of it, can't fuse it, or an input of it may be overwritten in
  // place. An alias's result never is.
  bool isMaterialized(Value view);

  // Whether `op` is a fused view that holds no buffer.
  bool isUnmaterializedView(Operation *op);

  // The reads of `value`, seen through the views of it that hold no buffer:
  // its readers that aren't such views, and theirs in turn.
  llvm::SmallVector<OpOperand *> viewedReads(Value value);

private:
  // Whether every input of `op`, an elementwise op of several inputs, is held
  // past its last reader anyway.
  bool inputsHeldAnyway(Operation *op);
  // The position in its block of the last op reading `value` (viewedReads),
  // its readers `skip` left out; past every op for a value its block holds
  // throughout (a block argument or a constant).
  unsigned lastRead(Value value, Operation *skip);
  unsigned positionOf(Operation *op);

  BoundaryReads boundary;
  // Per op of several inputs, whether it is a view; false while being decided,
  // which breaks a cycle by keeping a buffer.
  llvm::DenseMap<Operation *, bool> decided;
  llvm::DenseMap<Operation *, unsigned> positions;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_FUSIONVIEWS_H
