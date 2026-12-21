//===- TridiagonalSweep.cpp - Thomas sweeps in affine loops ---------------===//
//
// Recognizes a batched tridiagonal solve written as a Thomas sweep; see
// TridiagonalSweep.h.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/TridiagonalSweep.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {

bool isZero(Value v) { return matchPattern(v, m_AnyZeroFloat()); }

// Whether `cond` tests `x` or `y` against zero: `negated` is set when the
// test is for equality rather than inequality.
bool testsFactorAgainstZero(Value cond, Value x, Value y, bool &negated) {
  auto cmp = cond.getDefiningOp<arith::CmpFOp>();
  if (!cmp)
    return false;
  Value tested;
  if (isZero(cmp.getRhs()))
    tested = cmp.getLhs();
  else if (isZero(cmp.getLhs()))
    tested = cmp.getRhs();
  if (!tested || (tested != x && tested != y))
    return false;
  switch (cmp.getPredicate()) {
  case arith::CmpFPredicate::ONE:
  case arith::CmpFPredicate::UNE:
    negated = false;
    return true;
  case arith::CmpFPredicate::OEQ:
  case arith::CmpFPredicate::UEQ:
    negated = true;
    return true;
  default:
    return false;
  }
}

// The factors of `v` if it is `x * y`, possibly masked to zero where a factor
// is zero. Julia writes `x * y * (x != 0)` as either
// `select(x != 0, x * y, copysign(0, x * y))` or `x * y * uitofp(x != 0)`.
std::optional<std::pair<Value, Value>> matchProduct(Value v) {
  if (auto mul = v.getDefiningOp<arith::MulFOp>()) {
    for (auto [product, mask] : {std::pair(mul.getLhs(), mul.getRhs()),
                                 std::pair(mul.getRhs(), mul.getLhs())}) {
      auto inner = product.getDefiningOp<arith::MulFOp>();
      auto conversion = mask.getDefiningOp<arith::UIToFPOp>();
      bool negated = false;
      if (inner && conversion &&
          testsFactorAgainstZero(conversion.getIn(), inner.getLhs(),
                                 inner.getRhs(), negated) &&
          !negated)
        return std::pair(inner.getLhs(), inner.getRhs());
    }
    return std::pair(mul.getLhs(), mul.getRhs());
  }

  auto select = v.getDefiningOp<arith::SelectOp>();
  if (!select)
    return std::nullopt;
  for (bool productIsTrue : {true, false}) {
    Value product =
        productIsTrue ? select.getTrueValue() : select.getFalseValue();
    Value zeroed =
        productIsTrue ? select.getFalseValue() : select.getTrueValue();
    auto inner = product.getDefiningOp<arith::MulFOp>();
    if (!inner)
      continue;
    auto copysign = zeroed.getDefiningOp<math::CopySignOp>();
    bool zeroedIsZero =
        isZero(zeroed) ||
        (copysign && isZero(copysign.getLhs()) && copysign.getRhs() == product);
    bool negated = false;
    if (zeroedIsZero &&
        testsFactorAgainstZero(select.getCondition(), inner.getLhs(),
                               inner.getRhs(), negated) &&
        negated != productIsTrue)
      return std::pair(inner.getLhs(), inner.getRhs());
  }
  return std::nullopt;
}

// Whether `op`, or an op nested in it, may write `memref`, or any memref when
// `memref` is null.
bool mayWrite(Operation *op, Value memref) {
  bool writes = false;
  op->walk([&](Operation *inner) {
    if (writes)
      return;
    auto iface = dyn_cast<MemoryEffectOpInterface>(inner);
    if (!iface) {
      writes = !inner->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
      return;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    iface.getEffects(effects);
    for (auto &effect : effects)
      if (isa<MemoryEffects::Write>(effect.getEffect()) &&
          (!memref || !effect.getValue() || effect.getValue() == memref))
        writes = true;
  });
  return writes;
}

// Whether an op strictly between `from` and `to`, in one block, may write
// `memref`.
bool mayWriteBetween(Operation *from, Operation *to, Value memref) {
  for (Operation *op = from->getNextNode(); op && op != to;
       op = op->getNextNode())
    if (mayWrite(op, memref))
      return true;
  return false;
}

// The constant offsets, per memref dimension, from the element that `b`
// accesses to the element that `a` accesses with its induction variable
// `ivA` replaced by `offset + sign * ivB` (by `offset` if `ivB` is null), if
// they are constant. `ivA` may be null when `a` is outside any loop.
std::optional<SmallVector<int64_t>> accessOffsets(Operation *a, Value ivA,
                                                  Operation *b, Value ivB,
                                                  int64_t offset,
                                                  int64_t sign) {
  affine::MemRefAccess accessA(a), accessB(b);
  if (accessA.memref != accessB.memref)
    return std::nullopt;
  affine::AffineValueMap mapA, mapB;
  accessA.getAccessMap(&mapA);
  accessB.getAccessMap(&mapB);

  MLIRContext *ctx = a->getContext();
  SmallVector<Value> operands;
  auto position = [&](Value v) -> unsigned {
    auto it = llvm::find(operands, v);
    if (it != operands.end())
      return it - operands.begin();
    operands.push_back(v);
    return operands.size() - 1;
  };
  // Every operand becomes a dimension, so that the two maps share them.
  auto rewrite = [&](affine::AffineValueMap &valueMap, Value iv) {
    AffineMap map = valueMap.getAffineMap();
    SmallVector<AffineExpr> dims, syms;
    for (unsigned i = 0, e = map.getNumInputs(); i < e; ++i) {
      Value operand = valueMap.getOperand(i);
      AffineExpr replacement;
      if (iv && operand == iv)
        replacement = ivB ? offset + sign * getAffineDimExpr(position(ivB), ctx)
                          : getAffineConstantExpr(offset, ctx);
      else
        replacement = getAffineDimExpr(position(operand), ctx);
      (i < map.getNumDims() ? dims : syms).push_back(replacement);
    }
    return llvm::map_to_vector(map.getResults(), [&](AffineExpr expr) {
      return expr.replaceDimsAndSymbols(dims, syms);
    });
  };
  auto exprsA = rewrite(mapA, ivA);
  auto exprsB = rewrite(mapB, Value());
  if (exprsA.size() != exprsB.size())
    return std::nullopt;

  SmallVector<int64_t> offsets;
  for (auto [exprA, exprB] : llvm::zip_equal(exprsA, exprsB)) {
    auto difference = dyn_cast<AffineConstantExpr>(
        simplifyAffineExpr(exprA - exprB, operands.size(), 0));
    if (!difference)
      return std::nullopt;
    offsets.push_back(difference.getValue());
  }
  return offsets;
}

bool sameElement(Operation *a, Value ivA, Operation *b, Value ivB,
                 int64_t offset, int64_t sign) {
  auto offsets = accessOffsets(a, ivA, b, ivB, offset, sign);
  return offsets && llvm::all_of(*offsets, [](int64_t o) { return o == 0; });
}

// Whether successive iterations of the loop with induction variable `iv`
// access different elements through `op`.
bool distinctPerIteration(Operation *op, Value iv) {
  auto offsets = accessOffsets(op, iv, op, iv, /*offset=*/1, /*sign=*/1);
  return offsets && llvm::any_of(*offsets, [](int64_t o) { return o != 0; });
}

// Whether `a` and `b` hold the same value: they are the same value, or loads
// of one element, in one block, with no write to it in between.
bool sameValue(Value a, Value b, Value iv) {
  if (a == b)
    return true;
  auto loadA = a.getDefiningOp<affine::AffineLoadOp>();
  auto loadB = b.getDefiningOp<affine::AffineLoadOp>();
  if (!loadA || !loadB || loadA->getBlock() != loadB->getBlock() ||
      !sameElement(loadA, iv, loadB, iv, 0, 1))
    return false;
  if (loadB->isBeforeInBlock(loadA))
    std::swap(loadA, loadB);
  return !mayWriteBetween(loadA, loadB, loadA.getMemref());
}

// Whether `op` uses a value in `values`, possibly from a nested region.
bool usesAny(Operation *op, const llvm::DenseSet<Value> &values) {
  bool uses = false;
  op->walk([&](Operation *inner) {
    for (Value operand : inner->getOperands())
      if (values.contains(operand))
        uses = true;
  });
  return uses;
}

// The forward body: the recurrences of the pivot (at `pivotPosition`) and of
// the solution, the ops depending on them, and the stores.
bool matchForwardBody(ThomasSweep &sweep, unsigned pivotPosition) {
  affine::AffineForOp forward = sweep.forward;
  Block *body = forward.getBody();
  Value iv = forward.getInductionVar();
  auto yield = cast<affine::AffineYieldOp>(body->getTerminator());
  unsigned solutionPosition = 1 - pivotPosition;
  BlockArgument pivot = forward.getRegionIterArgs()[pivotPosition];
  BlockArgument solution = forward.getRegionIterArgs()[solutionPosition];
  Value nextPivot = yield.getOperand(pivotPosition);
  Value nextSolution = yield.getOperand(solutionPosition);

  // nextPivot = diagonal - lower * ratio, with ratio = upper / pivot.
  auto pivotUpdate = nextPivot.getDefiningOp<arith::SubFOp>();
  if (!pivotUpdate)
    return false;
  auto pivotProduct = matchProduct(pivotUpdate.getRhs());
  if (!pivotProduct)
    return false;
  Value ratio, lower, upper;
  for (auto [r, l] :
       {*pivotProduct, std::pair(pivotProduct->second, pivotProduct->first)}) {
    auto division = r.getDefiningOp<arith::DivFOp>();
    if (division && division.getRhs() == pivot) {
      ratio = r;
      lower = l;
      upper = division.getLhs();
      break;
    }
  }
  if (!ratio)
    return false;

  // nextSolution = (rhs - lower * solution) / nextPivot, possibly guarded:
  // select(|nextPivot| > eps, eliminated, rhs).
  Value eliminated = nextSolution, guardRhs;
  if (auto select = nextSolution.getDefiningOp<arith::SelectOp>()) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
    auto abs = cmp ? cmp.getLhs().getDefiningOp<math::AbsFOp>() : nullptr;
    if (!abs || abs.getOperand() != nextPivot ||
        !matchPattern(cmp.getRhs(), m_Constant()))
      return false;
    switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::UGT:
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UGE:
      eliminated = select.getTrueValue();
      guardRhs = select.getFalseValue();
      break;
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::ULT:
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::ULE:
      eliminated = select.getFalseValue();
      guardRhs = select.getTrueValue();
      break;
    default:
      return false;
    }
  }
  auto division = eliminated.getDefiningOp<arith::DivFOp>();
  if (!division || division.getRhs() != nextPivot)
    return false;
  auto numerator = division.getLhs().getDefiningOp<arith::SubFOp>();
  if (!numerator)
    return false;
  Value rhs = numerator.getLhs();
  auto solutionProduct = matchProduct(numerator.getRhs());
  if (!solutionProduct)
    return false;
  Value solutionLower;
  if (solutionProduct->first == solution)
    solutionLower = solutionProduct->second;
  else if (solutionProduct->second == solution)
    solutionLower = solutionProduct->first;
  if (!solutionLower || !sameValue(solutionLower, lower, iv))
    return false;
  if (guardRhs && !sameValue(guardRhs, rhs, iv))
    return false;

  // The ops that depend on a carried value, and those of them that depend on
  // the carried solution.
  llvm::DenseSet<Value> recurrent = {pivot, solution};
  llvm::DenseSet<Value> solutionDependent = {solution};
  SmallVector<Operation *> recurrenceOps, pivotOps;
  for (Operation &op : body->without_terminator()) {
    if (!usesAny(&op, recurrent))
      continue;
    recurrenceOps.push_back(&op);
    recurrent.insert(op.result_begin(), op.result_end());
    if (usesAny(&op, solutionDependent))
      solutionDependent.insert(op.result_begin(), op.result_end());
    else if (!isa<affine::AffineStoreOp>(op))
      pivotOps.push_back(&op);
  }
  for (Value coefficient : {lower, upper, rhs, pivotUpdate.getLhs()})
    if (recurrent.contains(coefficient))
      return false;
  if (solutionDependent.contains(nextPivot) ||
      solutionDependent.contains(ratio))
    return false;

  // The only writes are the stores of the ratio and of the solution, at the
  // top of the body.
  affine::AffineStoreOp ratioStore, eliminatedStore;
  for (Operation &op : body->without_terminator()) {
    auto store = dyn_cast<affine::AffineStoreOp>(op);
    if (store && store.getValue() == ratio && !ratioStore)
      ratioStore = store;
    else if (store && store.getValue() == nextSolution && !eliminatedStore)
      eliminatedStore = store;
    else if (mayWrite(&op, Value()))
      return false;
  }
  if (!ratioStore || !eliminatedStore ||
      ratioStore.getMemref() == eliminatedStore.getMemref() ||
      !distinctPerIteration(ratioStore, iv) ||
      !distinctPerIteration(eliminatedStore, iv))
    return false;

  // The recurrence is pure and region-free, so that its pivot ops can be
  // raised again, level by level.
  for (Operation *op : recurrenceOps)
    if (op != ratioStore && op != eliminatedStore &&
        (!isMemoryEffectFree(op) || op->getNumRegions()))
      return false;

  // The coefficients are read before anything the loop writes: the ratios
  // are never read, and the solution only at the level about to be stored.
  bool readsWritten = false;
  body->walk([&](affine::AffineLoadOp load) {
    if (load.getMemref() == ratioStore.getMemref())
      readsWritten = true;
    else if (load.getMemref() == eliminatedStore.getMemref())
      readsWritten |= load->getBlock() != body ||
                      !load->isBeforeInBlock(eliminatedStore) ||
                      !sameElement(load, iv, eliminatedStore, iv, 0, 1);
  });
  if (readsWritten)
    return false;

  sweep.pivotPosition = pivotPosition;
  sweep.solutionPosition = solutionPosition;
  sweep.lower = lower;
  sweep.diagonal = pivotUpdate.getLhs();
  sweep.upper = upper;
  sweep.rhs = rhs;
  sweep.ratio = ratio;
  sweep.nextPivot = nextPivot;
  sweep.nextSolution = nextSolution;
  sweep.ratioStore = ratioStore;
  sweep.eliminatedStore = eliminatedStore;
  sweep.recurrenceOps.insert(recurrenceOps.begin(), recurrenceOps.end());
  sweep.pivotOps = std::move(pivotOps);
  return true;
}

// Level 0, before the forward loop: the solution is the right-hand side over
// the pivot, stored where the forward loop's iteration -1 would store it.
bool matchFirstLevel(ThomasSweep &sweep) {
  affine::AffineForOp forward = sweep.forward;
  Value memref = sweep.eliminatedStore.getMemref();
  Value firstPivot = forward.getInits()[sweep.pivotPosition];
  Value firstSolution = forward.getInits()[sweep.solutionPosition];

  affine::AffineStoreOp firstStore;
  for (Operation *op = forward->getPrevNode(); op; op = op->getPrevNode()) {
    auto store = dyn_cast<affine::AffineStoreOp>(op);
    if (store && store.getMemref() == memref) {
      firstStore = store;
      break;
    }
  }
  if (!firstStore || mayWriteBetween(firstStore, forward, memref) ||
      !sameElement(sweep.eliminatedStore, forward.getInductionVar(), firstStore,
                   Value(), /*offset=*/-1, /*sign=*/0))
    return false;

  auto division = firstStore.getValue().getDefiningOp<arith::DivFOp>();
  if (!division || division.getRhs() != firstPivot)
    return false;

  // The carried solution starts as the stored value, or as a reload of it.
  if (firstSolution != firstStore.getValue()) {
    auto reload = firstSolution.getDefiningOp<affine::AffineLoadOp>();
    if (!reload || reload->getBlock() != forward->getBlock() ||
        !firstStore->isBeforeInBlock(reload) ||
        !sameElement(reload, Value(), firstStore, Value(), 0, 0))
      return false;
  }

  sweep.firstDiagonal = firstPivot;
  sweep.firstRhs = division.getLhs();
  return true;
}

// The back substitution: the next loop that writes anything after the forward
// loop. Its carried value, if any, is the solution of the level above;
// otherwise it reloads it.
bool matchBackSubstitution(ThomasSweep &sweep) {
  affine::AffineForOp forward = sweep.forward;
  Operation *next = forward->getNextNode();
  while (next && isMemoryEffectFree(next))
    next = next->getNextNode();
  auto backward = dyn_cast_or_null<affine::AffineForOp>(next);
  if (!backward || !backward.hasConstantBounds() ||
      backward.getConstantLowerBound() != 0 || backward.getStepAsInt() != 1 ||
      backward.getConstantUpperBound() - backward.getConstantLowerBound() !=
          sweep.numIterations ||
      backward.getNumRegionIterArgs() > 1)
    return false;

  Value carried;
  if (backward.getNumRegionIterArgs() == 1) {
    if (backward.getInits()[0] != forward.getResult(sweep.solutionPosition))
      return false;
    carried = backward.getRegionIterArgs()[0];
  }

  Block *body = backward.getBody();
  Value m = backward.getInductionVar();
  Value fn = forward.getInductionVar();
  int64_t numIterations = sweep.numIterations;
  Value memref = sweep.eliminatedStore.getMemref();
  Value ratios = sweep.ratioStore.getMemref();

  affine::AffineStoreOp store;
  for (Operation &op : body->without_terminator()) {
    auto s = dyn_cast<affine::AffineStoreOp>(op);
    if (s && !store)
      store = s;
    else if (mayWrite(&op, Value()))
      return false;
  }
  // Iteration m solves level L - 1 - m, which the forward loop's iteration
  // L - 2 - m eliminated.
  if (!store || store.getMemref() != memref ||
      !sameElement(sweep.eliminatedStore, fn, store, m, numIterations - 2, -1))
    return false;
  Value solution = store.getValue();
  if (carried &&
      cast<affine::AffineYieldOp>(body->getTerminator()).getOperand(0) !=
          solution)
    return false;

  // solution = x[k] - ratio[k + 1] * x[k + 1].
  auto update = solution.getDefiningOp<arith::SubFOp>();
  if (!update)
    return false;
  auto current = update.getLhs().getDefiningOp<affine::AffineLoadOp>();
  if (!current || current->getBlock() != body ||
      !current->isBeforeInBlock(store) ||
      !sameElement(current, m, store, m, 0, 1))
    return false;
  auto product = matchProduct(update.getRhs());
  if (!product)
    return false;
  // ratio[k + 1] and x[k + 1] are what the forward loop's iteration
  // L - 1 - m stored.
  auto isRatio = [&](Value v) {
    auto load = v.getDefiningOp<affine::AffineLoadOp>();
    return load &&
           sameElement(sweep.ratioStore, fn, load, m, numIterations - 1, -1);
  };
  auto isAbove = [&](Value v) {
    if (carried)
      return v == carried;
    auto load = v.getDefiningOp<affine::AffineLoadOp>();
    return load && sameElement(sweep.eliminatedStore, fn, load, m,
                               numIterations - 1, -1);
  };
  if (!(isRatio(product->first) && isAbove(product->second)) &&
      !(isRatio(product->second) && isAbove(product->first)))
    return false;

  // No other reads of what the sweep writes.
  bool otherReads = false;
  body->walk([&](affine::AffineLoadOp load) {
    Value v = load.getResult();
    if ((load.getMemref() == memref || load.getMemref() == ratios) &&
        load != current && !isRatio(v) && !(!carried && isAbove(v)))
      otherReads = true;
  });
  if (otherReads)
    return false;

  sweep.backward = backward;
  sweep.solution = solution;
  sweep.solutionStore = store;
  return true;
}

} // namespace

std::optional<ThomasSweep>
mlir::enzyme::matchThomasSweep(affine::AffineForOp forward) {
  if (!forward.hasConstantBounds() || forward.getConstantLowerBound() != 0 ||
      forward.getStepAsInt() != 1 || forward.getNumRegionIterArgs() != 2)
    return std::nullopt;
  Type type = forward.getRegionIterArgs()[0].getType();
  if (!isa<Float32Type, Float64Type>(type) ||
      forward.getRegionIterArgs()[1].getType() != type)
    return std::nullopt;

  ThomasSweep sweep;
  sweep.forward = forward;
  sweep.numIterations =
      forward.getConstantUpperBound() - forward.getConstantLowerBound();
  if (sweep.numIterations < 1)
    return std::nullopt;

  if (!matchForwardBody(sweep, 0) && !matchForwardBody(sweep, 1))
    return std::nullopt;
  if (!matchFirstLevel(sweep) || !matchBackSubstitution(sweep))
    return std::nullopt;
  return sweep;
}
