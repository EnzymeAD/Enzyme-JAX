#include "src/enzyme_ad/jax/Passes/AssumedBounds.h"

#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <limits>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::arith;
using namespace mlir::affine;

namespace {

constexpr unsigned kRangeBits = 128;
constexpr unsigned kMaxAssumeSteps = 256;
constexpr unsigned kMaxSumVisits = 256;

APInt ap128(int64_t val) {
  return APInt(kRangeBits, static_cast<uint64_t>(val), /*isSigned=*/true);
}

APInt ap128SExt(const APInt &val) { return val.sextOrTrunc(kRangeBits); }

APInt ap128ZExt(const APInt &val) { return val.zextOrTrunc(kRangeBits); }

bool checkedAdd128(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  out = a.sadd_ov(b, overflow);
  return !overflow;
}

bool checkedSub128(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  out = a.ssub_ov(b, overflow);
  return !overflow;
}

bool checkedMul128(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  out = a.smul_ov(b, overflow);
  return !overflow;
}

struct SignedIntRange {
  APInt lo;
  APInt hi;

  SignedIntRange() : lo(kRangeBits, 0), hi(kRangeBits, 0) {}
  SignedIntRange(APInt lo, APInt hi) : lo(std::move(lo)), hi(std::move(hi)) {}
};

std::optional<SignedIntRange> getSafeSignedRange(Type ty) {
  if (ty.isIndex()) {
    return SignedIntRange{ap128(std::numeric_limits<int32_t>::min()),
                          ap128(std::numeric_limits<int32_t>::max())};
  }
  auto intTy = dyn_cast<IntegerType>(ty);
  if (!intTy || intTy.getWidth() < 2 || intTy.getWidth() > 64)
    return std::nullopt;
  unsigned w = intTy.getWidth();
  return SignedIntRange{APInt::getSignedMinValue(w).sext(kRangeBits),
                        APInt::getSignedMaxValue(w).sext(kRangeBits)};
}

bool rangeContainedIn(const SignedIntRange &inner,
                      const SignedIntRange &outer) {
  return inner.lo.sle(inner.hi) && inner.lo.sge(outer.lo) &&
         inner.hi.sle(outer.hi);
}

void intersectRange(DenseMap<Value, SignedIntRange> &bounds,
                    llvm::SmallSetVector<Value, 8> &recordedKeys, Value v,
                    const SignedIntRange &r) {
  if (r.lo.sgt(r.hi))
    return;
  auto it = bounds.find(v);
  if (it == bounds.end()) {
    bounds.try_emplace(v, r);
    recordedKeys.insert(v);
    return;
  }
  it->second.lo = llvm::APIntOps::smax(it->second.lo, r.lo);
  it->second.hi = llvm::APIntOps::smin(it->second.hi, r.hi);
  recordedKeys.insert(v);
}

arith::CmpIPredicate swapCmpPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::eq:
    return arith::CmpIPredicate::eq;
  case arith::CmpIPredicate::ne:
    return arith::CmpIPredicate::ne;
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::sgt;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::sge;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::slt;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::sle;
  case arith::CmpIPredicate::ult:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::ule:
    return arith::CmpIPredicate::uge;
  case arith::CmpIPredicate::ugt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::uge:
    return arith::CmpIPredicate::ule;
  }
  llvm_unreachable("unhandled CmpIPredicate");
}

void propagateUnsignedUpperThroughAddSub(
    Value x, const APInt &U, const SignedIntRange &safe,
    DenseMap<Value, SignedIntRange> &bounds,
    llvm::SmallSetVector<Value, 8> &recordedKeys) {
  if (auto add = x.getDefiningOp<arith::AddIOp>()) {
    for (int i = 0; i < 2; ++i) {
      APInt kInt;
      if (!matchPattern(add->getOperand(i), m_ConstantInt(&kInt)))
        continue;
      APInt k = ap128SExt(kInt);
      APInt lo, hi;
      if (checkedSub128(ap128(0), k, lo) && checkedSub128(U, k, hi)) {
        SignedIntRange shifted{lo, hi};
        if (rangeContainedIn(shifted, safe))
          intersectRange(bounds, recordedKeys, add->getOperand(1 - i), shifted);
      }
      break;
    }
  } else if (auto sub = x.getDefiningOp<arith::SubIOp>()) {
    APInt kInt;
    if (matchPattern(sub.getRhs(), m_ConstantInt(&kInt))) {
      APInt k = ap128SExt(kInt);
      APInt hi;
      if (checkedAdd128(U, k, hi)) {
        SignedIntRange shifted{k, hi};
        if (rangeContainedIn(shifted, safe))
          intersectRange(bounds, recordedKeys, sub.getLhs(), shifted);
      }
    }
  }
}

void recordAssumedCmp(arith::CmpIOp cmp,
                      DenseMap<Value, SignedIntRange> &bounds,
                      llvm::SmallSetVector<Value, 8> &recordedKeys) {
  Value x = cmp.getLhs();
  Value cVal = cmp.getRhs();
  arith::CmpIPredicate pred = cmp.getPredicate();
  APInt cInt;
  if (!matchPattern(cVal, m_ConstantInt(&cInt))) {
    if (!matchPattern(x, m_ConstantInt(&cInt)))
      return;
    std::swap(x, cVal);
    pred = swapCmpPredicate(pred);
  }
  Type ty = x.getType();
  auto safeOr = getSafeSignedRange(ty);
  if (!safeOr)
    return;
  SignedIntRange safe = *safeOr;
  if (ty.isIndex() && !cInt.isSignedIntN(32))
    return;

  // For one-sided signed inequalities on `index`, the unbounded endpoint may
  // reach 64-bit limits on 64-bit targets; do not fabricate 32-bit bounds.
  SignedIntRange signedOpen =
      ty.isIndex() ? SignedIntRange{ap128(std::numeric_limits<int64_t>::min()),
                                    ap128(std::numeric_limits<int64_t>::max())}
                   : safe;

  APInt zero = ap128(0);
  APInt one = ap128(1);
  APInt cSigned = ap128SExt(cInt);
  APInt cUnsigned = ap128ZExt(cInt);
  std::optional<SignedIntRange> implied;
  bool isUnsignedUpper = false;
  switch (pred) {
  case arith::CmpIPredicate::ult:
    if (cUnsigned.isStrictlyPositive() && (cUnsigned - one).sle(safe.hi)) {
      implied = SignedIntRange{zero, cUnsigned - one};
      isUnsignedUpper = true;
    }
    break;
  case arith::CmpIPredicate::ule:
    if (cUnsigned.sle(safe.hi)) {
      implied = SignedIntRange{zero, cUnsigned};
      isUnsignedUpper = true;
    }
    break;
  case arith::CmpIPredicate::slt:
    if (cSigned.sgt(signedOpen.lo))
      implied = SignedIntRange{signedOpen.lo, cSigned - one};
    break;
  case arith::CmpIPredicate::sle:
    implied = SignedIntRange{signedOpen.lo, cSigned};
    break;
  case arith::CmpIPredicate::sge:
    implied = SignedIntRange{cSigned, signedOpen.hi};
    break;
  case arith::CmpIPredicate::sgt:
    if (cSigned.slt(signedOpen.hi))
      implied = SignedIntRange{cSigned + one, signedOpen.hi};
    break;
  case arith::CmpIPredicate::eq:
    implied = SignedIntRange{cSigned, cSigned};
    break;
  default:
    break;
  }
  if (!implied)
    return;
  intersectRange(bounds, recordedKeys, x, *implied);

  // Propagate bounds back through `arith.extsi` (e.g., `(1 <= sext(k)) &
  // (sext(k) <= dim)` emitted for 32-bit indices).
  if (auto extSI = x.getDefiningOp<arith::ExtSIOp>()) {
    Value src = extSI.getIn();
    if (auto srcSafe = getSafeSignedRange(src.getType())) {
      APInt sLo = llvm::APIntOps::smax(implied->lo, srcSafe->lo);
      APInt sHi = llvm::APIntOps::smin(implied->hi, srcSafe->hi);
      if (sLo.sle(sHi)) {
        intersectRange(bounds, recordedKeys, src, SignedIntRange{sLo, sHi});
        if (isUnsignedUpper && !src.getType().isIndex())
          propagateUnsignedUpperThroughAddSub(src, sHi, *srcSafe, bounds,
                                              recordedKeys);
      } else {
        // Contradictory assumption on the sign-extended value.
        bounds[src] = SignedIntRange{one, zero};
        recordedKeys.insert(src);
      }
    }
  }

  // If `x = y + k` (or `y - k`) satisfies unsigned `0 <= x <= U` and the
  // shifted interval `[0 - k, U - k]` (or `[k, U + k]`) lies completely inside
  // the signed range of `ty`, modular congruence uniquely determines the signed
  // range of `y` with no `nsw`/`nuw` needed.
  if (!isUnsignedUpper || ty.isIndex())
    return;
  propagateUnsignedUpperThroughAddSub(x, implied->hi, safe, bounds,
                                      recordedKeys);
}

void recordPackedUnsignedUpper(Value x, const APInt &xHi,
                               const SignedIntRange &safe,
                               DenseMap<Value, SignedIntRange> &bounds,
                               llvm::SmallSetVector<Value, 8> &recordedKeys) {
  if (xHi.isNegative() || xHi.sgt(safe.hi))
    return;
  intersectRange(bounds, recordedKeys, x, SignedIntRange{ap128(0), xHi});
  if (!x.getType().isIndex())
    propagateUnsignedUpperThroughAddSub(x, xHi, safe, bounds, recordedKeys);
}

// Collects integer range bounds from `llvm.intr.assume` ops that strictly
// dominate `ctxOp` along its enclosing block/region chain, nearest first.
void collectDominatingAssumedBounds(Operation *ctxOp,
                                    DenseMap<Value, SignedIntRange> &bounds) {
  SmallVector<Value, 16> assumes;
  Operation *cur = ctxOp;
  while (cur && cur->getBlock() && assumes.size() < kMaxAssumeSteps) {
    Block *block = cur->getBlock();
    Region *region = block->getParent();
    if (!region || !mlir::mayHaveSSADominance(*region))
      break;
    for (Operation *prev = cur->getPrevNode();
         prev && assumes.size() < kMaxAssumeSteps; prev = prev->getPrevNode()) {
      if (auto assumeOp = dyn_cast<LLVM::AssumeOp>(prev))
        assumes.push_back(assumeOp.getCond());
    }
    Operation *parentOp = region->getParentOp();
    if (!parentOp || parentOp->hasTrait<OpTrait::IsIsolatedFromAbove>())
      break;
    cur = parentOp;
  }

  DenseSet<Value> seen;
  llvm::SmallSetVector<Value, 8> recordedKeys;
  unsigned steps = 0;
  for (Value rootCond : assumes) {
    if (steps >= kMaxAssumeSteps)
      break;
    SmallVector<Value, 4> stack{rootCond};
    while (!stack.empty() && steps < kMaxAssumeSteps) {
      Value cond = stack.pop_back_val();
      if (!seen.insert(cond).second)
        continue;
      ++steps;
      if (auto andOp = cond.getDefiningOp<arith::AndIOp>()) {
        stack.push_back(andOp.getRhs());
        stack.push_back(andOp.getLhs());
        continue;
      }
      if (auto cmp = cond.getDefiningOp<arith::CmpIOp>())
        recordAssumedCmp(cmp, bounds, recordedKeys);
    }
  }

  // Recombine bounded quotient/remainder assumptions on a packed index `x`:
  // - `divui(x, d) in [0, U]` => `x in [0, (U + 1) * d - 1]`.
  // - `divsi(x, d) in [0, U]` and `remsi(x, d) in [0, d - 1]`
  //   => `x in [0, (U + 1) * d - 1]`.
  // - `r = x - q * d` (or `x + q * (-d)`) with `q in [0, U]` and `r in [0, R]`
  //   where `U * d + R <= safe.hi` => `x in [0, U * d + R]` by mod-2^w
  //   congruence (also handles LLVM-lowered `srem` = `x - sdiv(x, d) * d`).
  APInt one = ap128(1);
  SmallVector<Value, 8> initialKeys(recordedKeys.begin(), recordedKeys.end());
  for (Value key : initialKeys) {
    auto it = bounds.find(key);
    if (it == bounds.end() || it->second.lo.isNegative() ||
        it->second.lo.sgt(it->second.hi))
      continue;
    APInt U = it->second.hi;
    if (auto divUI = key.getDefiningOp<arith::DivUIOp>()) {
      APInt dInt;
      if (!matchPattern(divUI.getRhs(), m_ConstantInt(&dInt)) || dInt.isZero())
        continue;
      auto safeOr = getSafeSignedRange(divUI.getLhs().getType());
      if (!safeOr || (divUI.getType().isIndex() &&
                      !mlir::enzyme::isPortablePositiveIndexConst(dInt)))
        continue;
      APInt d = ap128ZExt(dInt);
      APInt uPlus1, prod, xHi;
      if (!d.isStrictlyPositive() || !checkedAdd128(U, one, uPlus1) ||
          !checkedMul128(uPlus1, d, prod) || !checkedSub128(prod, one, xHi))
        continue;
      recordPackedUnsignedUpper(divUI.getLhs(), xHi, *safeOr, bounds,
                                recordedKeys);
    } else if (auto divSI = key.getDefiningOp<arith::DivSIOp>()) {
      APInt dInt;
      if (!matchPattern(divSI.getRhs(), m_ConstantInt(&dInt)) ||
          !dInt.isStrictlyPositive())
        continue;
      auto safeOr = getSafeSignedRange(divSI.getLhs().getType());
      if (!safeOr || (divSI.getType().isIndex() &&
                      !mlir::enzyme::isPortablePositiveIndexConst(dInt)))
        continue;
      APInt d = ap128SExt(dInt);
      APInt uPlus1, prod, xHi;
      if (!d.isStrictlyPositive() || !checkedAdd128(U, one, uPlus1) ||
          !checkedMul128(uPlus1, d, prod) || !checkedSub128(prod, one, xHi))
        continue;
      bool remNonNeg = false;
      for (Value remKey : initialKeys) {
        auto remSI = remKey.getDefiningOp<arith::RemSIOp>();
        if (!remSI || remSI.getLhs() != divSI.getLhs())
          continue;
        APInt rdInt;
        if (!matchPattern(remSI.getRhs(), m_ConstantInt(&rdInt)) ||
            rdInt != dInt)
          continue;
        auto remIt = bounds.find(remKey);
        if (remIt != bounds.end() && remIt->second.lo.isNonNegative() &&
            remIt->second.lo.sle(remIt->second.hi) && remIt->second.hi.slt(d)) {
          remNonNeg = true;
          break;
        }
      }
      if (!remNonNeg)
        continue;
      recordPackedUnsignedUpper(divSI.getLhs(), xHi, *safeOr, bounds,
                                recordedKeys);
    } else if (!key.getType().isIndex()) {
      // Match `key = subi(x, muli(q, d))` or `addi(x, muli(q, -d))`.
      Value xVal = nullptr;
      Value mulVal = nullptr;
      bool isSub = false;
      if (auto subOp = key.getDefiningOp<arith::SubIOp>()) {
        xVal = subOp.getLhs();
        mulVal = subOp.getRhs();
        isSub = true;
      } else if (auto addOp = key.getDefiningOp<arith::AddIOp>()) {
        if (addOp.getRhs().getDefiningOp<arith::MulIOp>()) {
          xVal = addOp.getLhs();
          mulVal = addOp.getRhs();
        } else if (addOp.getLhs().getDefiningOp<arith::MulIOp>()) {
          xVal = addOp.getRhs();
          mulVal = addOp.getLhs();
        }
      }
      auto mulOp = mulVal ? mulVal.getDefiningOp<arith::MulIOp>() : nullptr;
      if (!xVal || !mulOp)
        continue;
      auto safeOr = getSafeSignedRange(xVal.getType());
      if (!safeOr)
        continue;
      for (int i = 0; i < 2; ++i) {
        APInt dInt;
        if (!matchPattern(mulOp->getOperand(i), m_ConstantInt(&dInt)))
          continue;
        APInt rawD = ap128SExt(dInt);
        APInt d = isSub ? rawD : -rawD;
        if (!d.isStrictlyPositive())
          continue;
        Value qVal = mulOp->getOperand(1 - i);
        auto qIt = bounds.find(qVal);
        if (qIt == bounds.end() || qIt->second.lo.isNegative() ||
            qIt->second.lo.sgt(qIt->second.hi))
          continue;
        APInt prod, xHi;
        if (checkedMul128(qIt->second.hi, d, prod) &&
            checkedAdd128(prod, U, xHi) && xHi.sle(safeOr->hi)) {
          recordPackedUnsignedUpper(xVal, xHi, *safeOr, bounds, recordedKeys);
        }
        break;
      }
    }
  }
}

std::optional<SignedIntRange>
getSignedRange(Value v, const DenseMap<Value, SignedIntRange> &assumed,
               DenseMap<Value, std::optional<SignedIntRange>> &memo,
               unsigned depth = 0);

std::optional<SignedIntRange>
evalAffineExprRange(AffineExpr expr, unsigned numDims, ValueRange operands,
                    const DenseMap<Value, SignedIntRange> &assumed,
                    DenseMap<Value, std::optional<SignedIntRange>> &memo,
                    unsigned depth) {
  if (depth > 32)
    return std::nullopt;
  SignedIntRange indexSafe =
      *getSafeSignedRange(IndexType::get(expr.getContext()));
  if (auto cst = dyn_cast<AffineConstantExpr>(expr)) {
    APInt c = ap128(cst.getValue());
    if (c.slt(indexSafe.lo) || c.sgt(indexSafe.hi))
      return std::nullopt;
    return SignedIntRange{c, c};
  }
  if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
    if (dim.getPosition() >= operands.size())
      return std::nullopt;
    auto r =
        getSignedRange(operands[dim.getPosition()], assumed, memo, depth + 1);
    if (!r || !rangeContainedIn(*r, indexSafe))
      return std::nullopt;
    return r;
  }
  if (auto sym = dyn_cast<AffineSymbolExpr>(expr)) {
    unsigned idx = numDims + sym.getPosition();
    if (idx >= operands.size())
      return std::nullopt;
    auto r = getSignedRange(operands[idx], assumed, memo, depth + 1);
    if (!r || !rangeContainedIn(*r, indexSafe))
      return std::nullopt;
    return r;
  }
  auto bin = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!bin)
    return std::nullopt;
  auto lhs = evalAffineExprRange(bin.getLHS(), numDims, operands, assumed, memo,
                                 depth + 1);
  auto rhs = evalAffineExprRange(bin.getRHS(), numDims, operands, assumed, memo,
                                 depth + 1);
  if (!lhs || !rhs)
    return std::nullopt;
  if (bin.getKind() == AffineExprKind::Add) {
    APInt lo, hi;
    if (!checkedAdd128(lhs->lo, rhs->lo, lo) ||
        !checkedAdd128(lhs->hi, rhs->hi, hi))
      return std::nullopt;
    SignedIntRange sum{lo, hi};
    if (!rangeContainedIn(sum, indexSafe))
      return std::nullopt;
    return sum;
  }
  if (bin.getKind() == AffineExprKind::Mul) {
    APInt p0, p1, p2, p3;
    if (!checkedMul128(lhs->lo, rhs->lo, p0) ||
        !checkedMul128(lhs->lo, rhs->hi, p1) ||
        !checkedMul128(lhs->hi, rhs->lo, p2) ||
        !checkedMul128(lhs->hi, rhs->hi, p3))
      return std::nullopt;
    SignedIntRange prod{llvm::APIntOps::smin(llvm::APIntOps::smin(p0, p1),
                                             llvm::APIntOps::smin(p2, p3)),
                        llvm::APIntOps::smax(llvm::APIntOps::smax(p0, p1),
                                             llvm::APIntOps::smax(p2, p3))};
    if (!rangeContainedIn(prod, indexSafe))
      return std::nullopt;
    return prod;
  }
  if (bin.getKind() == AffineExprKind::FloorDiv && rhs->lo == rhs->hi &&
      rhs->lo.isStrictlyPositive() && lhs->lo.isNonNegative()) {
    return SignedIntRange{lhs->lo.sdiv(rhs->lo), lhs->hi.sdiv(rhs->lo)};
  }
  if (bin.getKind() == AffineExprKind::Mod && rhs->lo == rhs->hi &&
      rhs->lo.isStrictlyPositive()) {
    APInt maxMod = rhs->lo - ap128(1);
    APInt hi = lhs->lo.isNonNegative() ? llvm::APIntOps::smin(lhs->hi, maxMod)
                                       : maxMod;
    return SignedIntRange{ap128(0), hi};
  }
  return std::nullopt;
}

void tightenRange(bool &hasBound, SignedIntRange &cur,
                  const SignedIntRange &r) {
  if (!hasBound) {
    cur = r;
    hasBound = true;
  } else {
    cur.lo = llvm::APIntOps::smax(cur.lo, r.lo);
    cur.hi = llvm::APIntOps::smin(cur.hi, r.hi);
  }
}

std::optional<SignedIntRange>
getSignedRange(Value v, const DenseMap<Value, SignedIntRange> &assumed,
               DenseMap<Value, std::optional<SignedIntRange>> &memo,
               unsigned depth) {
  auto memoIt = memo.find(v);
  if (memoIt != memo.end())
    return memoIt->second;
  if (depth > 32)
    return std::nullopt;

  auto safeOr = getSafeSignedRange(v.getType());
  if (!safeOr)
    return std::nullopt;
  SignedIntRange safe = *safeOr;
  bool hasBound = false;
  SignedIntRange cur = safe;

  if (auto it = assumed.find(v); it != assumed.end()) {
    if (rangeContainedIn(it->second, safe))
      tightenRange(hasBound, cur, it->second);
  }

  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst))) {
    if (!v.getType().isIndex() || cst.isSignedIntN(32)) {
      APInt c = ap128SExt(cst);
      if (c.sge(safe.lo) && c.sle(safe.hi))
        tightenRange(hasBound, cur, SignedIntRange{c, c});
    }
  } else if (auto barg = dyn_cast<BlockArgument>(v)) {
    Operation *parentOp = barg.getOwner()->getParentOp();
    if (!parentOp) {
      memo[v] = std::nullopt;
      return std::nullopt;
    }
    APInt one = ap128(1);
    if (auto afFor = dyn_cast<affine::AffineForOp>(parentOp)) {
      if (afFor.getInductionVar() == barg) {
        std::optional<APInt> lbMax;
        for (AffineExpr e : afFor.getLowerBoundMap().getResults()) {
          auto r = evalAffineExprRange(e, afFor.getLowerBoundMap().getNumDims(),
                                       afFor.getLowerBoundOperands(), assumed,
                                       memo, depth + 1);
          if (r)
            lbMax = lbMax ? llvm::APIntOps::smax(*lbMax, r->lo) : r->lo;
        }
        std::optional<APInt> ubMin;
        for (AffineExpr e : afFor.getUpperBoundMap().getResults()) {
          auto r = evalAffineExprRange(e, afFor.getUpperBoundMap().getNumDims(),
                                       afFor.getUpperBoundOperands(), assumed,
                                       memo, depth + 1);
          if (r)
            ubMin = ubMin ? llvm::APIntOps::smin(*ubMin, r->hi) : r->hi;
        }
        if (lbMax && ubMin) {
          APInt hi = *ubMin - one;
          SignedIntRange r{*lbMax, hi};
          if (rangeContainedIn(r, safe))
            tightenRange(hasBound, cur, r);
        }
      }
    } else if (auto afPar = dyn_cast<affine::AffineParallelOp>(parentOp)) {
      unsigned pos = barg.getArgNumber();
      std::optional<APInt> lbMax;
      for (AffineExpr e : afPar.getLowerBoundMap(pos).getResults()) {
        auto r = evalAffineExprRange(e, afPar.getLowerBoundsMap().getNumDims(),
                                     afPar.getLowerBoundsOperands(), assumed,
                                     memo, depth + 1);
        if (r)
          lbMax = lbMax ? llvm::APIntOps::smax(*lbMax, r->lo) : r->lo;
      }
      std::optional<APInt> ubMin;
      for (AffineExpr e : afPar.getUpperBoundMap(pos).getResults()) {
        auto r = evalAffineExprRange(e, afPar.getUpperBoundsMap().getNumDims(),
                                     afPar.getUpperBoundsOperands(), assumed,
                                     memo, depth + 1);
        if (r)
          ubMin = ubMin ? llvm::APIntOps::smin(*ubMin, r->hi) : r->hi;
      }
      if (lbMax && ubMin) {
        APInt hi = *ubMin - one;
        SignedIntRange r{*lbMax, hi};
        if (rangeContainedIn(r, safe))
          tightenRange(hasBound, cur, r);
      }
    } else if (auto scfFor = dyn_cast<scf::ForOp>(parentOp)) {
      if (scfFor.getInductionVar() == barg) {
        auto lb =
            getSignedRange(scfFor.getLowerBound(), assumed, memo, depth + 1);
        auto ub =
            getSignedRange(scfFor.getUpperBound(), assumed, memo, depth + 1);
        auto step = getSignedRange(scfFor.getStep(), assumed, memo, depth + 1);
        bool signSafe =
            !scfFor.getUnsignedCmp() ||
            (lb && ub && lb->lo.isNonNegative() && ub->lo.isNonNegative());
        if (signSafe && lb && ub && step && step->lo.isStrictlyPositive()) {
          APInt hi;
          if (checkedSub128(ub->hi, one, hi)) {
            SignedIntRange r{lb->lo, hi};
            if (rangeContainedIn(r, safe))
              tightenRange(hasBound, cur, r);
          }
        }
      }
    }
  } else if (auto castOp = v.getDefiningOp<arith::IndexCastOp>()) {
    auto inR = getSignedRange(castOp.getIn(), assumed, memo, depth + 1);
    SignedIntRange indexSafe =
        *getSafeSignedRange(IndexType::get(v.getContext()));
    if (inR && rangeContainedIn(*inR, safe) &&
        rangeContainedIn(*inR, indexSafe))
      tightenRange(hasBound, cur, *inR);
  } else if (auto castOp = v.getDefiningOp<arith::IndexCastUIOp>()) {
    auto inR = getSignedRange(castOp.getIn(), assumed, memo, depth + 1);
    SignedIntRange indexSafe =
        *getSafeSignedRange(IndexType::get(v.getContext()));
    if (inR && inR->lo.isNonNegative() && rangeContainedIn(*inR, safe) &&
        rangeContainedIn(*inR, indexSafe))
      tightenRange(hasBound, cur, *inR);
  } else if (auto extOp = v.getDefiningOp<arith::ExtSIOp>()) {
    auto inR = getSignedRange(extOp.getIn(), assumed, memo, depth + 1);
    if (inR && rangeContainedIn(*inR, safe))
      tightenRange(hasBound, cur, *inR);
  } else if (auto addOp = v.getDefiningOp<arith::AddIOp>()) {
    auto lhs = getSignedRange(addOp.getLhs(), assumed, memo, depth + 1);
    auto rhs = getSignedRange(addOp.getRhs(), assumed, memo, depth + 1);
    if (lhs && rhs) {
      APInt lo, hi;
      if (checkedAdd128(lhs->lo, rhs->lo, lo) &&
          checkedAdd128(lhs->hi, rhs->hi, hi)) {
        SignedIntRange sum{lo, hi};
        if (rangeContainedIn(sum, safe))
          tightenRange(hasBound, cur, sum);
      }
    }
  } else if (auto subOp = v.getDefiningOp<arith::SubIOp>()) {
    auto lhs = getSignedRange(subOp.getLhs(), assumed, memo, depth + 1);
    auto rhs = getSignedRange(subOp.getRhs(), assumed, memo, depth + 1);
    if (lhs && rhs) {
      APInt lo, hi;
      if (checkedSub128(lhs->lo, rhs->hi, lo) &&
          checkedSub128(lhs->hi, rhs->lo, hi)) {
        SignedIntRange diff{lo, hi};
        if (rangeContainedIn(diff, safe))
          tightenRange(hasBound, cur, diff);
      }
    }
  } else if (auto mulOp = v.getDefiningOp<arith::MulIOp>()) {
    auto lhs = getSignedRange(mulOp.getLhs(), assumed, memo, depth + 1);
    auto rhs = getSignedRange(mulOp.getRhs(), assumed, memo, depth + 1);
    if (lhs && rhs) {
      APInt p0, p1, p2, p3;
      if (checkedMul128(lhs->lo, rhs->lo, p0) &&
          checkedMul128(lhs->lo, rhs->hi, p1) &&
          checkedMul128(lhs->hi, rhs->lo, p2) &&
          checkedMul128(lhs->hi, rhs->hi, p3)) {
        SignedIntRange prod{llvm::APIntOps::smin(llvm::APIntOps::smin(p0, p1),
                                                 llvm::APIntOps::smin(p2, p3)),
                            llvm::APIntOps::smax(llvm::APIntOps::smax(p0, p1),
                                                 llvm::APIntOps::smax(p2, p3))};
        if (rangeContainedIn(prod, safe))
          tightenRange(hasBound, cur, prod);
      }
    }
  } else if (auto divOp = v.getDefiningOp<arith::DivUIOp>()) {
    APInt dInt;
    if (matchPattern(divOp.getRhs(), m_ConstantInt(&dInt)) && !dInt.isZero() &&
        (!v.getType().isIndex() ||
         mlir::enzyme::isPortablePositiveIndexConst(dInt))) {
      APInt d = ap128ZExt(dInt);
      auto lhs = getSignedRange(divOp.getLhs(), assumed, memo, depth + 1);
      if (lhs && lhs->lo.isNonNegative() && d.isStrictlyPositive()) {
        SignedIntRange q{lhs->lo.sdiv(d), lhs->hi.sdiv(d)};
        if (rangeContainedIn(q, safe))
          tightenRange(hasBound, cur, q);
      }
    }
  } else if (auto remOp = v.getDefiningOp<arith::RemUIOp>()) {
    APInt dInt;
    if (matchPattern(remOp.getRhs(), m_ConstantInt(&dInt)) && !dInt.isZero() &&
        (!v.getType().isIndex() ||
         mlir::enzyme::isPortablePositiveIndexConst(dInt))) {
      APInt d = ap128ZExt(dInt);
      APInt maxRem = d - ap128(1);
      if (d.isStrictlyPositive() && maxRem.sle(safe.hi)) {
        auto lhs = getSignedRange(remOp.getLhs(), assumed, memo, depth + 1);
        APInt hi = (lhs && lhs->lo.isNonNegative())
                       ? llvm::APIntOps::smin(lhs->hi, maxRem)
                       : maxRem;
        tightenRange(hasBound, cur, SignedIntRange{ap128(0), hi});
      }
    }
  } else if (auto divOp = v.getDefiningOp<arith::DivSIOp>()) {
    APInt dInt;
    if (matchPattern(divOp.getRhs(), m_ConstantInt(&dInt)) &&
        dInt.isStrictlyPositive() &&
        (!v.getType().isIndex() ||
         mlir::enzyme::isPortablePositiveIndexConst(dInt))) {
      APInt d = ap128SExt(dInt);
      auto lhs = getSignedRange(divOp.getLhs(), assumed, memo, depth + 1);
      if (lhs && lhs->lo.isNonNegative() && d.isStrictlyPositive()) {
        SignedIntRange q{lhs->lo.sdiv(d), lhs->hi.sdiv(d)};
        if (rangeContainedIn(q, safe))
          tightenRange(hasBound, cur, q);
      }
    }
  } else if (auto remOp = v.getDefiningOp<arith::RemSIOp>()) {
    APInt dInt;
    if (matchPattern(remOp.getRhs(), m_ConstantInt(&dInt)) &&
        dInt.isStrictlyPositive() &&
        (!v.getType().isIndex() ||
         mlir::enzyme::isPortablePositiveIndexConst(dInt))) {
      APInt d = ap128SExt(dInt);
      APInt maxRem = d - ap128(1);
      auto lhs = getSignedRange(remOp.getLhs(), assumed, memo, depth + 1);
      if (lhs && lhs->lo.isNonNegative() && d.isStrictlyPositive() &&
          maxRem.sle(safe.hi)) {
        APInt hi = llvm::APIntOps::smin(lhs->hi, maxRem);
        tightenRange(hasBound, cur, SignedIntRange{ap128(0), hi});
      }
    }
  } else if (auto applyOp = v.getDefiningOp<affine::AffineApplyOp>()) {
    AffineMap map = applyOp.getAffineMap();
    if (map.getNumResults() == 1) {
      auto r = evalAffineExprRange(map.getResult(0), map.getNumDims(),
                                   applyOp.getMapOperands(), assumed, memo,
                                   depth + 1);
      if (r && rangeContainedIn(*r, safe))
        tightenRange(hasBound, cur, *r);
    }
  }

  std::optional<SignedIntRange> result =
      (hasBound && cur.lo.sle(cur.hi)) ? std::optional<SignedIntRange>(cur)
                                       : std::nullopt;
  memo[v] = result;
  return result;
}

struct BoundedSumTerm {
  Value val;
  APInt coeff;
  SignedIntRange range;
};

bool canDecomposeInner(Value v) {
  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst)))
    return true;
  return isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                         arith::IndexCastOp, arith::IndexCastUIOp,
                         affine::AffineApplyOp>(v.getDefiningOp());
}

bool collectNonWrappingSum(Value v, const APInt &scale, const APInt &divisor,
                           const DenseMap<Value, SignedIntRange> &assumed,
                           DenseMap<Value, std::optional<SignedIntRange>> &memo,
                           SmallVectorImpl<BoundedSumTerm> &terms,
                           APInt &constSum, unsigned &visitedBudget,
                           unsigned depth = 0);

bool decomposeLinearAffineExpr(
    AffineExpr expr, unsigned numDims, ValueRange operands, const APInt &scale,
    const APInt &divisor, const DenseMap<Value, SignedIntRange> &assumed,
    DenseMap<Value, std::optional<SignedIntRange>> &memo,
    SmallVectorImpl<BoundedSumTerm> &terms, APInt &constSum,
    unsigned &visitedBudget, unsigned depth) {
  if (visitedBudget == 0 || depth > 32 || terms.size() >= 64)
    return false;
  --visitedBudget;
  auto r = evalAffineExprRange(expr, numDims, operands, assumed, memo, 0);
  if (!r)
    return false;
  if (auto cst = dyn_cast<AffineConstantExpr>(expr)) {
    APInt prod, nextConst;
    if (!checkedMul128(scale, ap128(cst.getValue()), prod) ||
        !checkedAdd128(constSum, prod, nextConst))
      return false;
    constSum = nextConst;
    return true;
  }
  if (auto dim = dyn_cast<AffineDimExpr>(expr))
    return collectNonWrappingSum(operands[dim.getPosition()], scale, divisor,
                                 assumed, memo, terms, constSum, visitedBudget,
                                 depth + 1);
  if (auto sym = dyn_cast<AffineSymbolExpr>(expr))
    return collectNonWrappingSum(operands[numDims + sym.getPosition()], scale,
                                 divisor, assumed, memo, terms, constSum,
                                 visitedBudget, depth + 1);
  auto bin = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!bin)
    return false;
  if (bin.getKind() == AffineExprKind::Add) {
    return decomposeLinearAffineExpr(bin.getLHS(), numDims, operands, scale,
                                     divisor, assumed, memo, terms, constSum,
                                     visitedBudget, depth + 1) &&
           decomposeLinearAffineExpr(bin.getRHS(), numDims, operands, scale,
                                     divisor, assumed, memo, terms, constSum,
                                     visitedBudget, depth + 1);
  }
  if (bin.getKind() == AffineExprKind::Mul) {
    AffineExpr varSide = nullptr;
    int64_t factor = 0;
    if (auto rhsC = dyn_cast<AffineConstantExpr>(bin.getRHS())) {
      varSide = bin.getLHS();
      factor = rhsC.getValue();
    } else if (auto lhsC = dyn_cast<AffineConstantExpr>(bin.getLHS())) {
      varSide = bin.getRHS();
      factor = lhsC.getValue();
    }
    if (varSide) {
      APInt lim = ap128(std::numeric_limits<int64_t>::max());
      APInt negLim = ap128(-std::numeric_limits<int64_t>::max());
      APInt nextScale;
      if (checkedMul128(scale, ap128(factor), nextScale) &&
          nextScale.sle(lim) && nextScale.sge(negLim))
        return decomposeLinearAffineExpr(varSide, numDims, operands, nextScale,
                                         divisor, assumed, memo, terms,
                                         constSum, visitedBudget, depth + 1);
    }
  }
  return false;
}

bool collectNonWrappingSum(Value v, const APInt &scale, const APInt &divisor,
                           const DenseMap<Value, SignedIntRange> &assumed,
                           DenseMap<Value, std::optional<SignedIntRange>> &memo,
                           SmallVectorImpl<BoundedSumTerm> &terms,
                           APInt &constSum, unsigned &visitedBudget,
                           unsigned depth) {
  if (visitedBudget == 0 || depth > 32 || scale.isZero() || terms.size() >= 64)
    return false;
  --visitedBudget;
  auto safeOr = getSafeSignedRange(v.getType());
  auto r = getSignedRange(v, assumed, memo, 0);
  if (!safeOr || !r || !rangeContainedIn(*r, *safeOr))
    return false;
  SignedIntRange safe = *safeOr;

  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst))) {
    if (v.getType().isIndex() && !cst.isSignedIntN(32))
      return false;
    APInt prod, nextConst;
    if (!checkedMul128(scale, ap128SExt(cst), prod) ||
        !checkedAdd128(constSum, prod, nextConst))
      return false;
    constSum = nextConst;
    return true;
  }

  // Keep a directly assumed non-negative `add`/`sub` (like `k - 1` under
  // `assume(ult(k - 1, 4))`) intact when scaled, so `(k - 1) * 1188` stays
  // `(k - 1) * 22` instead of splitting into `k * 22 - 22`.
  if (!scale.isOne() && r->lo.isNonNegative() && assumed.count(v) &&
      isa_and_nonnull<arith::AddIOp, arith::SubIOp>(v.getDefiningOp())) {
    terms.push_back(BoundedSumTerm{v, scale, *r});
    return true;
  }

  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    auto lhs = getSignedRange(add.getLhs(), assumed, memo, 0);
    auto rhs = getSignedRange(add.getRhs(), assumed, memo, 0);
    APInt lo, hi;
    if (lhs && rhs && checkedAdd128(lhs->lo, rhs->lo, lo) &&
        checkedAdd128(lhs->hi, rhs->hi, hi) &&
        rangeContainedIn(SignedIntRange{lo, hi}, safe)) {
      size_t savedSize = terms.size();
      APInt savedConst = constSum;
      if (collectNonWrappingSum(add.getLhs(), scale, divisor, assumed, memo,
                                terms, constSum, visitedBudget, depth + 1) &&
          collectNonWrappingSum(add.getRhs(), scale, divisor, assumed, memo,
                                terms, constSum, visitedBudget, depth + 1))
        return true;
      terms.truncate(savedSize);
      constSum = savedConst;
    }
  } else if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto lhs = getSignedRange(sub.getLhs(), assumed, memo, 0);
    auto rhs = getSignedRange(sub.getRhs(), assumed, memo, 0);
    APInt lo, hi, negScale;
    if (lhs && rhs && checkedSub128(lhs->lo, rhs->hi, lo) &&
        checkedSub128(lhs->hi, rhs->lo, hi) &&
        checkedSub128(ap128(0), scale, negScale) &&
        rangeContainedIn(SignedIntRange{lo, hi}, safe)) {
      size_t savedSize = terms.size();
      APInt savedConst = constSum;
      if (collectNonWrappingSum(sub.getLhs(), scale, divisor, assumed, memo,
                                terms, constSum, visitedBudget, depth + 1) &&
          collectNonWrappingSum(sub.getRhs(), negScale, divisor, assumed, memo,
                                terms, constSum, visitedBudget, depth + 1))
        return true;
      terms.truncate(savedSize);
      constSum = savedConst;
    }
  } else if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    for (int i = 0; i < 2; ++i) {
      APInt kInt;
      if (!matchPattern(mul->getOperand(i), m_ConstantInt(&kInt)))
        continue;
      if (v.getType().isIndex() && !kInt.isSignedIntN(32))
        continue;
      APInt k = ap128SExt(kInt);
      if (k.isZero())
        return true;
      Value base = mul->getOperand(1 - i);
      auto baseR = getSignedRange(base, assumed, memo, 0);
      if (!baseR)
        continue;
      APInt p0, p1;
      if (!checkedMul128(baseR->lo, k, p0) ||
          !checkedMul128(baseR->hi, k, p1) ||
          !rangeContainedIn(SignedIntRange{llvm::APIntOps::smin(p0, p1),
                                           llvm::APIntOps::smax(p0, p1)},
                            safe))
        continue;
      APInt lim = ap128(std::numeric_limits<int64_t>::max());
      APInt negLim = ap128(-std::numeric_limits<int64_t>::max());
      APInt nextScale;
      if (!checkedMul128(scale, k, nextScale) || nextScale.sgt(lim) ||
          nextScale.slt(negLim))
        continue;
      size_t savedSize = terms.size();
      APInt savedConst = constSum;
      if (collectNonWrappingSum(base, nextScale, divisor, assumed, memo, terms,
                                constSum, visitedBudget, depth + 1))
        return true;
      terms.truncate(savedSize);
      constSum = savedConst;
      break;
    }
  } else if (isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(
                 v.getDefiningOp())) {
    Value in = v.getDefiningOp()->getOperand(0);
    bool isUI = isa<arith::IndexCastUIOp>(v.getDefiningOp());
    auto inR = getSignedRange(in, assumed, memo, 0);
    SignedIntRange indexSafe =
        *getSafeSignedRange(IndexType::get(v.getContext()));
    if (inR && (!isUI || inR->lo.isNonNegative()) &&
        rangeContainedIn(*inR, safe) && rangeContainedIn(*inR, indexSafe) &&
        canDecomposeInner(in)) {
      size_t savedSize = terms.size();
      APInt savedConst = constSum;
      if (collectNonWrappingSum(in, scale, divisor, assumed, memo, terms,
                                constSum, visitedBudget, depth + 1))
        return true;
      terms.truncate(savedSize);
      constSum = savedConst;
    }
  } else if (auto apply = v.getDefiningOp<affine::AffineApplyOp>()) {
    // Only decompose an `affine.apply` when every variable term it produces is
    // an exact multiple of `divisor` (e.g. `k * 1188 - 1`). Leaving other
    // multi-IV `affine.apply` expressions intact preserves grid maps for
    // parallel-loop collapsing (`affine.if` elimination).
    AffineMap map = apply.getAffineMap();
    if (map.getNumResults() == 1) {
      size_t savedSize = terms.size();
      APInt savedConst = constSum;
      if (decomposeLinearAffineExpr(map.getResult(0), map.getNumDims(),
                                    apply.getMapOperands(), scale, divisor,
                                    assumed, memo, terms, constSum,
                                    visitedBudget, depth + 1)) {
        bool allDivisible = true;
        for (size_t idx = savedSize; idx < terms.size(); ++idx) {
          if (!terms[idx].coeff.srem(divisor).isZero()) {
            allDivisible = false;
            break;
          }
        }
        if (allDivisible)
          return true;
      }
      terms.truncate(savedSize);
      constSum = savedConst;
    }
  }

  terms.push_back(BoundedSumTerm{v, scale, *r});
  return true;
}

std::optional<SignedIntRange> termScaledRange(const BoundedSumTerm &t) {
  APInt a, b;
  if (!checkedMul128(t.coeff, t.range.lo, a) ||
      !checkedMul128(t.coeff, t.range.hi, b))
    return std::nullopt;
  return SignedIntRange{llvm::APIntOps::smin(a, b), llvm::APIntOps::smax(a, b)};
}

// Validates that materializing `constPart + sum(terms)` in type `ty` never
// overflows `[safe.lo, safe.hi]` at any intermediate op.
bool validateMaterializedSum(ArrayRef<BoundedSumTerm> terms,
                             const APInt &constPart, Type ty,
                             const SignedIntRange &safe) {
  SignedIntRange indexSafe =
      *getSafeSignedRange(IndexType::get(ty.getContext()));
  if (constPart.slt(safe.lo) || constPart.sgt(safe.hi))
    return false;
  bool hasAcc = false;
  SignedIntRange acc;
  for (const BoundedSumTerm &t : terms) {
    if (t.val.getType() != ty) {
      if (!t.val.getType().isIndex() && !ty.isIndex())
        return false;
      if (!rangeContainedIn(t.range, safe) ||
          !rangeContainedIn(t.range, indexSafe))
        return false;
    }
    if (t.coeff.slt(safe.lo) || t.coeff.sgt(safe.hi))
      return false;
    auto tr = termScaledRange(t);
    if (!tr || !rangeContainedIn(*tr, safe))
      return false;
    if (!hasAcc) {
      acc = *tr;
      hasAcc = true;
    } else {
      APInt lo, hi;
      if (!checkedAdd128(acc.lo, tr->lo, lo) ||
          !checkedAdd128(acc.hi, tr->hi, hi))
        return false;
      acc = SignedIntRange{lo, hi};
      if (!rangeContainedIn(acc, safe))
        return false;
    }
  }
  if (!constPart.isZero()) {
    if (!hasAcc) {
      acc = SignedIntRange{constPart, constPart};
    } else {
      APInt lo, hi;
      if (!checkedAdd128(acc.lo, constPart, lo) ||
          !checkedAdd128(acc.hi, constPart, hi))
        return false;
      acc = SignedIntRange{lo, hi};
      if (!rangeContainedIn(acc, safe))
        return false;
    }
  }
  return true;
}

Value materializeBoundedSum(ArrayRef<BoundedSumTerm> sumTerms,
                            const APInt &constPart, Type ty,
                            const SignedIntRange &safe, Location loc,
                            PatternRewriter &rewriter) {
  Value acc = nullptr;
  SignedIntRange accRange;
  APInt negOne = ap128(-1);
  for (const BoundedSumTerm &t : sumTerms) {
    Value v = t.val;
    if (v.getType() != ty)
      v = arith::IndexCastOp::create(rewriter, loc, ty, v);
    SignedIntRange tr = *termScaledRange(t);
    Value termVal = v;
    if (t.coeff == negOne && acc) {
      acc = arith::SubIOp::create(rewriter, loc, acc, v);
      accRange =
          SignedIntRange{accRange.lo - t.range.hi, accRange.hi - t.range.lo};
      continue;
    }
    if (!t.coeff.isOne()) {
      Value c = mlir::enzyme::createConstIntOrIndex(rewriter, loc, ty, t.coeff);
      auto mul = arith::MulIOp::create(rewriter, loc, v, c);
      if (t.coeff.isStrictlyPositive() && t.range.lo.isNonNegative() &&
          tr.hi.sle(safe.hi))
        mul.setOverflowFlags(IntegerOverflowFlags::nuw);
      termVal = mul;
    }
    if (!acc) {
      acc = termVal;
      accRange = tr;
    } else {
      auto add = arith::AddIOp::create(rewriter, loc, acc, termVal);
      APInt hiSum;
      if (accRange.lo.isNonNegative() && tr.lo.isNonNegative() &&
          checkedAdd128(accRange.hi, tr.hi, hiSum) && hiSum.sle(safe.hi))
        add.setOverflowFlags(IntegerOverflowFlags::nuw);
      acc = add;
      accRange = SignedIntRange{accRange.lo + tr.lo, accRange.hi + tr.hi};
    }
  }
  if (!acc)
    return mlir::enzyme::createConstIntOrIndex(rewriter, loc, ty, constPart);
  if (!constPart.isZero()) {
    Value c = mlir::enzyme::createConstIntOrIndex(rewriter, loc, ty, constPart);
    auto add = arith::AddIOp::create(rewriter, loc, acc, c);
    APInt hiSum;
    if (accRange.lo.isNonNegative() && constPart.isStrictlyPositive() &&
        checkedAdd128(accRange.hi, constPart, hiSum) && hiSum.sle(safe.hi))
      add.setOverflowFlags(IntegerOverflowFlags::nuw);
    acc = add;
  }
  return acc;
}

// When the bounded remainder expression is a non-trivial affine linear
// combination over valid affine dims/symbols of `op`'s enclosing affine scope,
// materialize `rem`/`div` directly as `affine.apply` (`mod d` / `floordiv d`)
// so enclosing `affine.if` domain simplification can simplify it. Leave bare
// single-IV expressions (`1 * iv + 0`) as `arith.remui`/`arith.divui` so
// `SplitParallelInductions` continues to match them directly.
// Callers must validate `rTerms` and `constRem` against `safe` first so every
// constant and intermediate value fits in 32-bit portable `index`.
Value tryMaterializeAffineDivOrRem(Operation *op,
                                   ArrayRef<BoundedSumTerm> rTerms,
                                   const APInt &constRem, const APInt &d,
                                   bool isRem, PatternRewriter &rewriter) {
  if (!op->getResult(0).getType().isIndex() || rTerms.empty())
    return nullptr;
  if (rTerms.size() == 1 && rTerms[0].coeff.isOne() && constRem.isZero())
    return nullptr;
  Region *scope = affine::getAffineScope(op);
  if (!scope)
    return nullptr;
  if (!d.isStrictlyPositive() || !d.isSignedIntN(64) ||
      !constRem.isSignedIntN(64))
    return nullptr;
  SmallVector<Value> dims;
  SmallVector<Value> syms;
  MLIRContext *ctx = rewriter.getContext();
  AffineExpr expr = getAffineConstantExpr(constRem.getSExtValue(), ctx);
  for (const BoundedSumTerm &t : rTerms) {
    if (!t.val.getType().isIndex() || !t.coeff.isSignedIntN(64))
      return nullptr;
    AffineExpr varExpr;
    if (affine::isValidDim(t.val, scope)) {
      varExpr = getAffineDimExpr(dims.size(), ctx);
      dims.push_back(t.val);
    } else if (affine::isValidSymbol(t.val, scope)) {
      varExpr = getAffineSymbolExpr(syms.size(), ctx);
      syms.push_back(t.val);
    } else {
      return nullptr;
    }
    expr = expr + varExpr * t.coeff.getSExtValue();
  }
  int64_t div64 = d.getSExtValue();
  AffineExpr resExpr = isRem ? (expr % div64) : expr.floorDiv(div64);
  AffineMap map = AffineMap::get(dims.size(), syms.size(), resExpr);
  SmallVector<Value> operands;
  operands.append(dims.begin(), dims.end());
  operands.append(syms.begin(), syms.end());
  affine::canonicalizeMapAndOperands(&map, &operands);
  return affine::AffineApplyOp::create(rewriter, op->getLoc(), map, operands);
}

template <typename OpTy, bool IsRem>
struct OptimizeBoundedSignedDivRem : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isIntOrIndex())
      return failure();
    APInt divisorVal;
    if (!matchPattern(op.getRhs(), m_ConstantInt(&divisorVal)) ||
        !divisorVal.isStrictlyPositive())
      return failure();
    return mlir::enzyme::tryOptimizeBoundedRemOrDiv(
        op, op.getLhs(), op.getRhs(), divisorVal, IsRem, rewriter);
  }
};

} // namespace

bool mlir::enzyme::isPortablePositiveIndexConst(const APInt &val) {
  return !val.isZero() && !val.ugt(std::numeric_limits<int32_t>::max());
}

Value mlir::enzyme::createConstIntOrIndex(PatternRewriter &rewriter,
                                          Location loc, Type ty,
                                          const APInt &val) {
  unsigned w = ty.isIndex() ? IndexType::kInternalStorageBitWidth
                            : cast<IntegerType>(ty).getWidth();
  return arith::ConstantOp::create(
      rewriter, loc, rewriter.getIntegerAttr(ty, val.zextOrTrunc(w)));
}

LogicalResult
mlir::enzyme::tryOptimizeBoundedRemOrDiv(Operation *op, Value lhs, Value rhs,
                                         const APInt &constDiv, bool isRem,
                                         PatternRewriter &rewriter) {
  Type ty = op->getResult(0).getType();
  auto safeOr = getSafeSignedRange(ty);
  if (!safeOr)
    return failure();
  SignedIntRange safe = *safeOr;
  if (ty.isIndex()) {
    if (!isPortablePositiveIndexConst(constDiv))
      return failure();
  } else if (!constDiv.isStrictlyPositive()) {
    return failure();
  }
  APInt d = ap128ZExt(constDiv);
  if (!d.isStrictlyPositive() || d.sgt(safe.hi))
    return failure();

  DenseMap<Value, SignedIntRange> assumed;
  collectDominatingAssumedBounds(op, assumed);
  if (assumed.empty())
    return failure();
  DenseMap<Value, std::optional<SignedIntRange>> memo;

  auto lhsRange = getSignedRange(lhs, assumed, memo);
  if (lhsRange && lhsRange->lo.isNonNegative() && lhsRange->hi.slt(d)) {
    if (isRem) {
      rewriter.replaceOp(op, lhs);
    } else {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op,
                                                     rewriter.getZeroAttr(ty));
    }
    return success();
  }

  SmallVector<BoundedSumTerm> rawTerms;
  APInt constSum = ap128(0);
  unsigned visitedBudget = kMaxSumVisits;
  if (!collectNonWrappingSum(lhs, ap128(1), d, assumed, memo, rawTerms,
                             constSum, visitedBudget))
    return failure();

  // Merge duplicate SSA terms so canceling/reassociated terms combine cleanly
  // before checking non-negativity (e.g. `(16*a + b) + (-16*a + 16*c)` has a
  // negative interval lower bound before cancellation, yet is non-negative).
  SmallVector<BoundedSumTerm> merged;
  for (const BoundedSumTerm &t : rawTerms) {
    bool found = false;
    for (BoundedSumTerm &m : merged) {
      if (m.val == t.val) {
        APInt nextCoeff;
        if (!checkedAdd128(m.coeff, t.coeff, nextCoeff))
          return failure();
        m.coeff = nextCoeff;
        found = true;
        break;
      }
    }
    if (!found)
      merged.push_back(t);
  }

  APInt mergedLo = constSum;
  APInt mergedHi = constSum;
  for (const BoundedSumTerm &t : merged) {
    if (t.coeff.isZero())
      continue;
    auto tr = termScaledRange(t);
    if (!tr || !checkedAdd128(mergedLo, tr->lo, mergedLo) ||
        !checkedAdd128(mergedHi, tr->hi, mergedHi))
      return failure();
  }
  if (mergedLo.isNegative() || mergedHi.sgt(safe.hi))
    return failure();
  if (mergedHi.slt(d)) {
    if (isRem) {
      rewriter.replaceOp(op, lhs);
    } else {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op,
                                                     rewriter.getZeroAttr(ty));
    }
    return success();
  }

  SmallVector<BoundedSumTerm> qTerms;
  SmallVector<BoundedSumTerm> rTerms;
  APInt qLo = ap128(0), qHi = ap128(0);
  APInt rLo = ap128(0), rHi = ap128(0);
  for (const BoundedSumTerm &t : merged) {
    if (t.coeff.isZero())
      continue;
    if (t.coeff.srem(d).isZero()) {
      BoundedSumTerm qt{t.val, t.coeff.sdiv(d), t.range};
      auto qr = termScaledRange(qt);
      if (!qr || !checkedAdd128(qLo, qr->lo, qLo) ||
          !checkedAdd128(qHi, qr->hi, qHi))
        return failure();
      qTerms.push_back(qt);
    } else {
      auto rr = termScaledRange(t);
      if (!rr || !checkedAdd128(rLo, rr->lo, rLo) ||
          !checkedAdd128(rHi, rr->hi, rHi))
        return failure();
      rTerms.push_back(t);
    }
  }

  APInt minPossibleRem;
  if (!checkedAdd128(rLo, constSum, minPossibleRem))
    return failure();
  // Euclidean floor division: minPossibleRem = qConst * d + rem with
  // 0 <= rem < d, so `finalRLo = rLo + constRem >= 0` even when `constSum < 0`
  // (e.g. from distributing `(k - 1) * 1188` or reassociated `- 1`).
  APInt qConst = ap128(0);
  if (minPossibleRem.isNonNegative()) {
    qConst = minPossibleRem.sdiv(d);
  } else {
    APInt negMin, adj;
    if (!checkedSub128(ap128(0), minPossibleRem, negMin) ||
        !checkedAdd128(negMin, d - ap128(1), adj))
      return failure();
    qConst = -(adj.sdiv(d));
  }
  APInt qConstMulD, constRem;
  if (!checkedMul128(qConst, d, qConstMulD) ||
      !checkedSub128(constSum, qConstMulD, constRem))
    return failure();

  APInt finalRLo, finalRHi, finalQLo, finalQHi;
  if (!checkedAdd128(rLo, constRem, finalRLo) ||
      !checkedAdd128(rHi, constRem, finalRHi) ||
      !checkedAdd128(qLo, qConst, finalQLo) ||
      !checkedAdd128(qHi, qConst, finalQHi))
    return failure();
  if (finalRLo.isNegative() || finalRHi.sgt(safe.hi) || finalQLo.isNegative() ||
      finalQHi.sgt(safe.hi))
    return failure();

  // Require real progress: either eliminate the div/rem (`finalRHi < d`),
  // strip at least one non-constant multiple of `d` (`!qTerms.empty()`),
  // reduce an existing non-zero constant offset (`constSum != 0 && qConst !=
  // 0`, which moves `finalRLo` into `[0, d - 1]` so it fires at most once), or
  // cancel duplicate terms.
  if (finalRHi.sge(d) && qTerms.empty() &&
      !(!constSum.isZero() && !qConst.isZero()) &&
      rTerms.size() >= rawTerms.size())
    return failure();

  // Validate materialization against `safe` before emitting any IR (including
  // `affine.apply`, which must stay within 32-bit portable `index` bounds).
  if (isRem) {
    if (!validateMaterializedSum(rTerms, constRem, ty, safe))
      return failure();
    if (finalRHi.sge(d)) {
      if (Value affRem = tryMaterializeAffineDivOrRem(
              op, rTerms, constRem, d, /*isRem=*/true, rewriter)) {
        rewriter.replaceOp(op, affRem);
        return success();
      }
    }
    Value remVal = materializeBoundedSum(rTerms, constRem, ty, safe,
                                         op->getLoc(), rewriter);
    if (finalRHi.slt(d)) {
      rewriter.replaceOp(op, remVal);
    } else {
      rewriter.replaceOpWithNewOp<arith::RemUIOp>(op, remVal, rhs);
    }
    return success();
  }

  if (!validateMaterializedSum(qTerms, qConst, ty, safe))
    return failure();
  Value affDiv = nullptr;
  if (finalRHi.sge(d)) {
    if (!validateMaterializedSum(rTerms, constRem, ty, safe))
      return failure();
    affDiv = tryMaterializeAffineDivOrRem(op, rTerms, constRem, d,
                                          /*isRem=*/false, rewriter);
  }

  if (finalRHi.slt(d)) {
    Value quotVal =
        materializeBoundedSum(qTerms, qConst, ty, safe, op->getLoc(), rewriter);
    rewriter.replaceOp(op, quotVal);
    return success();
  }
  Value remDiv = affDiv;
  if (!remDiv) {
    Value remVal = materializeBoundedSum(rTerms, constRem, ty, safe,
                                         op->getLoc(), rewriter);
    remDiv = arith::DivUIOp::create(rewriter, op->getLoc(), remVal, rhs);
  }
  if (qTerms.empty() && qConst.isZero()) {
    rewriter.replaceOp(op, remDiv);
    return success();
  }
  Value quotVal =
      materializeBoundedSum(qTerms, qConst, ty, safe, op->getLoc(), rewriter);
  auto add = rewriter.replaceOpWithNewOp<arith::AddIOp>(op, quotVal, remDiv);
  add.setOverflowFlags(IntegerOverflowFlags::nuw);
  return success();
}

void mlir::enzyme::populateAssumedBoundsDivRemPatterns(
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<OptimizeBoundedSignedDivRem<arith::DivSIOp, /*IsRem=*/false>,
               OptimizeBoundedSignedDivRem<arith::RemSIOp, /*IsRem=*/true>>(
      patterns.getContext(), benefit);
}
