//===- LoopSeamEmit.h - Shared pieces of the LoopSeam constructions -------===//
//===----------------------------------------------------------------------===//
//
// LoopEmitter emits a guarded loop rewrite and schedules its source or
// temporal kernels over iterations and slabs.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAMEMIT_H
#define ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAMEMIT_H

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace enzyme {
namespace loopseam {

struct Arith {
  OpBuilder &b;
  Location loc;

  Value idx(int64_t v) { return arith::ConstantIndexOp::create(b, loc, v); }
  Value i32(int64_t v) { return arith::ConstantIntOp::create(b, loc, v, 32); }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value divs(Value x, Value y) { return arith::DivSIOp::create(b, loc, x, y); }
  Value rems(Value x, Value y) { return arith::RemSIOp::create(b, loc, x, y); }
  Value cmp(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, loc, p, x, y);
  }
  Value lt(Value x, Value y) { return cmp(arith::CmpIPredicate::slt, x, y); }
  Value ge(Value x, Value y) { return cmp(arith::CmpIPredicate::sge, x, y); }
  Value andi(Value x, Value y) { return arith::AndIOp::create(b, loc, x, y); }
  Value ori(Value x, Value y) { return arith::OrIOp::create(b, loc, x, y); }
  Value select(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, loc, c, x, y);
  }
  Value toIndex(Value v) {
    if (v.getType().isIndex())
      return v;
    return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
  }
  Value toI32(Value v) {
    if (v.getType().isInteger(32))
      return v;
    return arith::IndexCastOp::create(b, loc, b.getI32Type(), v);
  }
  Value allOf(ArrayRef<Value> conds) {
    Value r = conds.front();
    for (Value c : conds.drop_front())
      r = andi(r, c);
    return r;
  }
};

/// Drops `polygeist.host_symbol`. With `barrier`, also drops `nosync`,
/// `nofree` and `nvvm.maxntid`, then sets `nvvm.maxntid` if `threads` > 0.
void retagLaunch(Operation *launch, bool barrier, int64_t threads);

class LoopEmitter {
public:
  explicit LoopEmitter(LoopInfo &L);

  /// Computes host and logical iteration counts before the source loop.
  void prepare(OpBuilder &b);

  /// The checkpoint rotation of a speculative band. Even version `start` stays
  /// in `entry`, later even versions go to `next`, and odd ones stay in `P[1]`.
  struct Rotation {
    Value start, entry, next;
  };
  /// Returns `P[tIndex % 2]`, with `rotation` overriding even versions.
  Value bufAt(OpBuilder &b, Value tIndex, const Rotation *rotation = nullptr);
  /// Clones unmapped constants that `tmpl` uses from the enclosing loop body.
  void rematerialize(OpBuilder &b, Operation *tmpl, IRMapping &map);
  /// Clones kernel `j` of iteration `tIndex` over `slabRows` outer rows from
  /// `slabOffset` (whole domain if absent). `bases` overrides base pointers.
  enzymexla::GPUWrapperOp cloneLaunch(OpBuilder &b, unsigned j, Value tIndex,
                                      Value slabOffset = Value(),
                                      int64_t slabRows = 0,
                                      const IRMapping *bases = nullptr,
                                      const Rotation *rotation = nullptr);
  /// Runs `launch` asynchronously on `stream`.
  void onStream(OpBuilder &b, Value stream,
                function_ref<void(OpBuilder &)> launch);

  /// Launches kernel `j` of `step` over `slab` (whole domain if null), on
  /// `stream` if nonnull. A step is one logical iteration, or `k` if temporal.
  using SlabLaunch =
      function_ref<void(OpBuilder &, unsigned, Value, Value, Value)>;

  /// Emits a nonspeculative plan for all `T` logical iterations.
  LogicalResult emitRun(OpBuilder &b, const Plan &plan);
  /// Emits speculative bands and returns the source loop's results.
  FailureOr<SmallVector<Value>> emitSpeculation(OpBuilder &b, const Plan &plan);

  /// Schedules `steps` steps from `first` (zero if absent). Only source order
  /// takes `afterStep`, given the step index relative to `first`. Skewed graph
  /// bands require an absent `first`.
  LogicalResult
  emitArrangement(OpBuilder &b, const LaunchPlan &p, Value first, Value steps,
                  SlabLaunch launch,
                  function_ref<void(OpBuilder &, Value)> afterStep = nullptr);
  /// Captures one full skewed band from step zero on `stream` into a graph
  /// with the plan's edges, and returns it, null at run time if capture fails.
  Value captureBand(OpBuilder &b, const LaunchPlan &p, Value stream,
                    SlabLaunch launch);
  /// A SlabLaunch for source kernels; `bases` and `rotation` go to cloneLaunch.
  void launchSource(OpBuilder &b, const LaunchPlan &p, unsigned j, Value tIndex,
                    Value slab, Value stream,
                    const IRMapping *bases = nullptr,
                    const Rotation *rotation = nullptr);
  /// Schedules temporal kernels, then emits the remaining source iterations.
  LogicalResult emitTemporalSteps(OpBuilder &b, const Plan &plan);
  /// Schedules whole-domain temporal kernels in cycles of the observation
  /// period (StateChoices::cycle), used when `k` does not divide it.
  LogicalResult emitTemporalCycles(OpBuilder &b, const Plan &plan);
  LogicalResult emitObservedSteps(OpBuilder &b, const Plan &plan);
  void emitCarryReadback(OpBuilder &b, const CarryReadback &readback,
                         Value source);

  /// Allocates the speculation buffers where `when` holds (null elsewhere) and
  /// returns whether all succeeded, or null if none is needed. `release` frees
  /// them after the guarded region, whichever branch ran.
  Value acquire(OpBuilder &b, const Plan &plan, Value when);
  void release(OpBuilder &b);

  Value buildGuard(OpBuilder &b);
  /// Evaluates the whole-run estimate `r` at `T`, in microseconds as an `f64`.
  /// Valid only where the trip-count guard holds.
  Value runCost(OpBuilder &b, const RunCost &r);
  FailureOr<SmallVector<Value>> exitResults(OpBuilder &b);

  /// Records which rewrite paths were emitted for the report.
  void note(StringRef what) {
    if (!llvm::is_contained(emitted, what))
      emitted.push_back(what.str());
  }
  SmallVector<std::string, 8> emitted;

  LoopInfo &L;
  MLIRContext *ctx;
  Location loc;
  Value P[2];      // the state buffers, outside the loop
  Value tripCount; // do-while trip count computed outside the loop
  Value countValid; // nonempty source loop with representable iteration counts
  Value H;         // host iterations (index)
  Value T;         // logical iterations (index)
  Region *body = nullptr;
  Value records, scratch; // decision records and checkpoint, null if not taken
  /// Speculative skewed bands use `records` for the readback base and store
  /// one copy per band iteration of each other private base here.
  SmallVector<std::pair<unsigned, Value>> privateCopies;

private:
  LogicalResult emitSkewedSteps(OpBuilder &b, const LaunchPlan &p, Value first,
                                Value steps, SlabLaunch launch);
  void emitBand(OpBuilder &b, const LaunchPlan &p, Value t0, Value bandIters,
                Value stream, Value table, SlabLaunch launch);
  /// A positive `layers` limits the kernel to that many tile layers of the
  /// outermost cell dimension, starting at layer `firstLayer`.
  LogicalResult emitTemporalKernel(OpBuilder &b, const TemporalPlan &p,
                                   Value in, Value out, Value u0, Value u1,
                                   Value firstLayer = Value(),
                                   int64_t layers = 0);
  /// Clones one host iteration without its launches and `enzymexla.memcpy`
  /// ops and returns its yields, failing if a dropped op has uses. A nonnull
  /// `recorded` replaces loads from the readback destination.
  FailureOr<SmallVector<Value>> cloneHostCode(OpBuilder &kb, Value iv,
                                              ValueRange args, Value recorded);
};

} // namespace loopseam
} // namespace enzyme
} // namespace mlir

#endif // ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAMEMIT_H
