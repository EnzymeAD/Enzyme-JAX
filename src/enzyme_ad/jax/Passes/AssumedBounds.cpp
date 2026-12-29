#include "src/enzyme_ad/jax/Passes/AssumedBounds.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/RegionKindInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"

#include <limits>
#include <optional>

using namespace mlir;
using llvm::APIntOps::smax;
using llvm::APIntOps::smin;

// A constant operand of an addition, of a multiplication or of a comparison is
// looked for on the right only, which is where folding moves it.

namespace {

// Bounds are 128 bits wide. The values they bound have at most 64, so that the
// sum, the difference and the product of two bounds never wrap.
constexpr unsigned kRangeBits = 128;
// How many operations one query looks for assumptions among, and how many
// conditions it reads, nearest first.
constexpr unsigned kMaxAssumeSteps = 1024;
// How many values and affine expressions the sum of one dividend visits.
constexpr unsigned kMaxSumVisits = 256;
// How deep the walk for the range of one value goes, and through how many
// values a bound moves back from the one that an assumption compares.
constexpr unsigned kMaxDepth = 32;

APInt ap128(int64_t val) { return APInt(kRangeBits, val, /*isSigned=*/true); }

// The signed values from `lo` to `hi`: none if `lo > hi`.
struct SignedIntRange {
  APInt lo = ap128(0);
  APInt hi = ap128(0);
};

// Whether `inner` has values and they all are in `outer`.
bool rangeContainedIn(const SignedIntRange &inner,
                      const SignedIntRange &outer) {
  return inner.lo.sle(inner.hi) && inner.lo.sge(outer.lo) &&
         inner.hi.sle(outer.hi);
}

// Whether `range` has values and none is negative.
bool isNonNegative(const SignedIntRange &range) {
  return range.lo.sle(range.hi) && !range.lo.isNegative();
}

// The values of type `ty` that are reasoned about: all of them, and for `index`
// those of 32 bits, so that what is derived holds whichever width `index` has.
std::optional<SignedIntRange> getSafeSignedRange(Type ty) {
  unsigned width = 32;
  if (!ty.isIndex()) {
    auto intTy = dyn_cast<IntegerType>(ty);
    if (!intTy || intTy.getWidth() > 64)
      return std::nullopt;
    width = intTy.getWidth();
  }
  return SignedIntRange{APInt::getSignedMinValue(width).sext(kRangeBits),
                        APInt::getSignedMaxValue(width).sext(kRangeBits)};
}

// The ranges of `a + b`, `a - b` and `a * b` for ranges of values of at most
// 64 bits.
SignedIntRange addRanges(const SignedIntRange &a, const SignedIntRange &b) {
  return {a.lo + b.lo, a.hi + b.hi};
}

SignedIntRange subRanges(const SignedIntRange &a, const SignedIntRange &b) {
  return {a.lo - b.hi, a.hi - b.lo};
}

SignedIntRange mulRanges(const SignedIntRange &a, const SignedIntRange &b) {
  APInt products[] = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
  SignedIntRange range{products[0], products[0]};
  for (const APInt &product : products) {
    range.lo = smin(range.lo, product);
    range.hi = smax(range.hi, product);
  }
  return range;
}

// `a + b`, `a - b` and `a * b` into `out` for values of any size, unless 128
// bits do not hold the result.
bool checkedAdd(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  APInt result = a.sadd_ov(b, overflow);
  if (!overflow)
    out = result;
  return !overflow;
}

bool checkedSub(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  APInt result = a.ssub_ov(b, overflow);
  if (!overflow)
    out = result;
  return !overflow;
}

bool checkedMul(const APInt &a, const APInt &b, APInt &out) {
  bool overflow = false;
  APInt result = a.smul_ov(b, overflow);
  if (!overflow)
    out = result;
  return !overflow;
}

// The largest integer that is at most `a / b`.
APInt floorDiv(const APInt &a, const APInt &b) {
  return llvm::APIntOps::RoundingSDiv(a, b, APInt::Rounding::DOWN);
}

// `v`, of a type whose safe range is `safe`, as a divisor: a positive constant
// within `safe`, which is the same read as signed and as unsigned.
std::optional<APInt> matchPositiveDivisor(Value v, const SignedIntRange &safe) {
  APInt d;
  if (!matchPattern(v, m_ConstantInt(&d)))
    return std::nullopt;
  d = d.zext(kRangeBits);
  if (d.isZero() || d.sgt(safe.hi))
    return std::nullopt;
  return d;
}

Value createConst(PatternRewriter &rewriter, Location loc, Type ty,
                  const APInt &val) {
  unsigned width = ty.isIndex() ? IndexType::kInternalStorageBitWidth
                                : ty.getIntOrFloatBitWidth();
  return arith::ConstantOp::create(
      rewriter, loc, rewriter.getIntegerAttr(ty, val.trunc(width)));
}

// The ranges of the values at an operation: those that the `llvm.intr.assume`s
// executed before it give, met with those that follow from how the values are
// computed. With no operation, they are the latter alone, which hold wherever
// the values are.
class BoundsAt {
public:
  BoundsAt() = default;
  explicit BoundsAt(Operation *op);

  // Whether no assumption says anything.
  bool empty() const { return assumed.empty(); }
  // Whether an assumption bounds `v` itself.
  bool isAssumed(Value v) const { return assumed.count(v); }
  // The range of `v`, if one within the safe range of its type is known.
  std::optional<SignedIntRange> range(Value v, unsigned depth = 0);
  // Whether `v` is computed from operands of known ranges without wrapping.
  bool doesNotWrap(Value v);
  // The range of `expr` over `operands`, if it and every expression it is made
  // of stay within the safe range of `index`.
  std::optional<SignedIntRange> range(AffineExpr expr, unsigned numDims,
                                      ValueRange operands, unsigned depth = 0);

private:
  // Both for a `v` of a type that has a safe range.
  void assume(Value v, const SignedIntRange &range, unsigned depth = 0);
  void assumeAtMostUnsigned(Value v, const APInt &upper);
  void assumeCmp(arith::CmpIOp cmp);
  void assumeDividends();
  bool remainderAssumedNonNegative(Value x, const APInt &d,
                                   const SignedIntRange &safe) const;
  std::optional<SignedIntRange> ivRange(AffineMap lbMap, ValueRange lbOperands,
                                        AffineMap ubMap, ValueRange ubOperands,
                                        unsigned depth);
  std::optional<SignedIntRange> scfIVRange(Value lb, Value ub, Value step,
                                           bool unsignedCmp, unsigned depth);

  // In the order the assumptions give them, which the ranges of the dividends
  // are then derived in.
  llvm::MapVector<Value, SignedIntRange> assumed;
  DenseMap<Value, std::optional<SignedIntRange>> memo;
  DenseSet<Value> noWrap;
};

BoundsAt::BoundsAt(Operation *op) {
  // The conditions assumed ahead of `op` in its block, and ahead of the
  // operations it is nested in in theirs: all of them have run when `op` does.
  SmallVector<Value> conditions;
  unsigned scanned = 0;
  for (Operation *cur = op; cur && cur->getBlock();) {
    Region *region = cur->getBlock()->getParent();
    if (mayBeGraphRegion(*region))
      break;
    for (Operation *prev = cur->getPrevNode();
         prev && scanned < kMaxAssumeSteps;
         prev = prev->getPrevNode(), ++scanned)
      if (auto assumeOp = dyn_cast<LLVM::AssumeOp>(prev))
        conditions.push_back(assumeOp.getCond());
    cur = region->getParentOp();
  }

  // A conjunction holds through each of its operands, which are read after
  // the conditions found.
  for (size_t i = 0; i < conditions.size() && i < kMaxAssumeSteps; ++i) {
    Value condition = conditions[i];
    if (auto conj = condition.getDefiningOp<arith::AndIOp>())
      conditions.append({conj.getLhs(), conj.getRhs()});
    else if (auto cmp = condition.getDefiningOp<arith::CmpIOp>())
      assumeCmp(cmp);
  }
  assumeDividends();
}

// Records that `v` is in `range`, and what that says of the value `v` is
// computed from where the two are the same or a constant apart.
void BoundsAt::assume(Value v, const SignedIntRange &range, unsigned depth) {
  if (depth > kMaxDepth)
    return;
  auto [it, inserted] = assumed.try_emplace(v, range);
  if (!inserted) {
    it->second.lo = smax(it->second.lo, range.lo);
    it->second.hi = smin(it->second.hi, range.hi);
  }
  // A copy: the entry moves when another is added.
  SignedIntRange known = it->second;
  Operation *def = v.getDefiningOp();

  // A sign extension has the value of what it extends.
  if (isa_and_nonnull<arith::ExtSIOp>(def)) {
    Value in = def->getOperand(0);
    if (auto inner = getSafeSignedRange(in.getType()))
      assume(in, {smax(known.lo, inner->lo), smin(known.hi, inner->hi)},
             depth + 1);
    return;
  }

  // `y + k` may wrap. But each sum is that of one `y` of the type only, so
  // that where the range of the sum, moved back by `k`, is still within the
  // type, `y` is in the moved range.
  APInt k;
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp>(def) ||
      !matchPattern(def->getOperand(1), m_ConstantInt(&k)))
    return;
  k = k.sext(kRangeBits);
  if (isa<arith::SubIOp>(def))
    k = -k;
  SignedIntRange moved{known.lo - k, known.hi - k};
  if (rangeContainedIn(moved, *getSafeSignedRange(v.getType())))
    assume(def->getOperand(0), moved, depth + 1);
}

// Records that `v`, read as unsigned, is at most `upper`. Within the safe
// range, `v` is then not negative either.
void BoundsAt::assumeAtMostUnsigned(Value v, const APInt &upper) {
  if (upper.sle(getSafeSignedRange(v.getType())->hi))
    assume(v, {ap128(0), upper});
}

// Records what `cmp` holding, a comparison with a constant, says of its other
// operand.
void BoundsAt::assumeCmp(arith::CmpIOp cmp) {
  Value x = cmp.getLhs();
  auto safe = getSafeSignedRange(x.getType());
  APInt c;
  if (!safe || !matchPattern(cmp.getRhs(), m_ConstantInt(&c)))
    return;
  APInt cs = c.sext(kRangeBits);
  APInt cu = c.zext(kRangeBits);
  // A constant of `index` beyond 32 bits is another one where `index` has 32.
  if (!rangeContainedIn({cs, cs}, *safe))
    return;
  // What a comparison leaves open on one side is any value of the type, which
  // for `index` may have 64 bits.
  SignedIntRange all = *safe;
  if (x.getType().isIndex())
    all = {ap128(std::numeric_limits<int64_t>::min()),
           ap128(std::numeric_limits<int64_t>::max())};
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::ult:
    return assumeAtMostUnsigned(x, cu - 1);
  case arith::CmpIPredicate::ule:
    return assumeAtMostUnsigned(x, cu);
  case arith::CmpIPredicate::slt:
    return assume(x, {all.lo, cs - 1});
  case arith::CmpIPredicate::sle:
    return assume(x, {all.lo, cs});
  case arith::CmpIPredicate::sgt:
    return assume(x, {cs + 1, all.hi});
  case arith::CmpIPredicate::sge:
    return assume(x, {cs, all.hi});
  default:
    return;
  }
}

// Whether `x %s d` is assumed not to be negative.
bool BoundsAt::remainderAssumedNonNegative(Value x, const APInt &d,
                                           const SignedIntRange &safe) const {
  for (const auto &[v, r] : assumed) {
    auto rem = v.getDefiningOp<arith::RemSIOp>();
    if (rem && rem.getLhs() == x && isNonNegative(r) &&
        matchPositiveDivisor(rem.getRhs(), safe) == d)
      return true;
  }
  return false;
}

// Records what the assumed ranges of a quotient and of a remainder say of
// their dividend `x`, an index packed as `q * d + r`:
// - `x /u d <= U` has `x <= (U + 1) * d - 1`, unsigned;
// - so does `x /s d` in `[0, U]`, once `x %s d` is assumed not to be negative:
//   without that, an `x` in `(-d, 0)` has a zero quotient as well;
// - `r = x - q * d`, which is how LLVM writes `x %s d` for a target with no
//   instruction that gives both, with `q` in `[0, U]` and `r` in `[0, R]`, has
//   `x = r + q * d` modulo 2^w, which is at most `R + U * d`.
void BoundsAt::assumeDividends() {
  SmallVector<Value> keys(llvm::make_first_range(assumed));
  for (Value key : keys) {
    Operation *def = key.getDefiningOp();
    SignedIntRange safe = *getSafeSignedRange(key.getType());
    SignedIntRange r = assumed.find(key)->second;
    if (!def || !isNonNegative(r))
      continue;
    if (isa<arith::DivUIOp, arith::DivSIOp>(def)) {
      Value x = def->getOperand(0);
      auto d = matchPositiveDivisor(def->getOperand(1), safe);
      if (d && (isa<arith::DivUIOp>(def) ||
                remainderAssumedNonNegative(x, *d, safe)))
        assumeAtMostUnsigned(x, (r.hi + 1) * *d - 1);
    } else if (auto sub = dyn_cast<arith::SubIOp>(def)) {
      auto mul = sub.getRhs().getDefiningOp<arith::MulIOp>();
      if (!mul)
        continue;
      auto d = matchPositiveDivisor(mul.getRhs(), safe);
      auto q = assumed.find(mul.getLhs());
      if (d && q != assumed.end() && isNonNegative(q->second))
        assumeAtMostUnsigned(sub.getLhs(), q->second.hi * *d + r.hi);
    }
  }
}

// The range of the induction variable of an affine loop: from the largest of
// its lower bounds, the maximum of which it starts at, to below the smallest of
// its upper bounds. Bounds of unknown range are left out, which only widens it.
std::optional<SignedIntRange>
BoundsAt::ivRange(AffineMap lbMap, ValueRange lbOperands, AffineMap ubMap,
                  ValueRange ubOperands, unsigned depth) {
  std::optional<APInt> lo, hi;
  for (AffineExpr lb : lbMap.getResults())
    if (auto r = range(lb, lbMap.getNumDims(), lbOperands, depth))
      lo = lo ? smax(*lo, r->lo) : r->lo;
  for (AffineExpr ub : ubMap.getResults())
    if (auto r = range(ub, ubMap.getNumDims(), ubOperands, depth))
      hi = hi ? smin(*hi, r->hi) : r->hi;
  if (!lo || !hi)
    return std::nullopt;
  return SignedIntRange{*lo, *hi - 1};
}

// The range of the induction variable of an scf loop: from its lower bound to
// below its upper bound and, where the two and the step are constants, to the
// last value that the steps reach. A loop that compares unsigned is one that
// compares signed if its bounds are not negative.
std::optional<SignedIntRange> BoundsAt::scfIVRange(Value lb, Value ub,
                                                   Value step, bool unsignedCmp,
                                                   unsigned depth) {
  auto lo = range(lb, depth);
  auto hi = range(ub, depth);
  auto by = range(step, depth);
  if (!lo || !hi || !by || !by->lo.isStrictlyPositive() ||
      (unsignedCmp && (lo->lo.isNegative() || hi->lo.isNegative())))
    return std::nullopt;
  SignedIntRange iv{lo->lo, hi->hi - 1};
  if (lo->lo == lo->hi && hi->lo == hi->hi && by->lo == by->hi &&
      iv.lo.sle(iv.hi))
    iv.hi = iv.lo + (iv.hi - iv.lo).sdiv(by->lo) * by->lo;
  return iv;
}

std::optional<SignedIntRange> BoundsAt::range(AffineExpr expr, unsigned numDims,
                                              ValueRange operands,
                                              unsigned depth) {
  if (depth > kMaxDepth)
    return std::nullopt;
  std::optional<SignedIntRange> result;
  if (auto cst = dyn_cast<AffineConstantExpr>(expr)) {
    result = SignedIntRange{ap128(cst.getValue()), ap128(cst.getValue())};
  } else if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
    result = range(operands[dim.getPosition()], depth + 1);
  } else if (auto sym = dyn_cast<AffineSymbolExpr>(expr)) {
    result = range(operands[numDims + sym.getPosition()], depth + 1);
  } else {
    auto bin = cast<AffineBinaryOpExpr>(expr);
    auto lhs = range(bin.getLHS(), numDims, operands, depth + 1);
    auto rhs = range(bin.getRHS(), numDims, operands, depth + 1);
    if (!lhs || !rhs)
      return std::nullopt;
    bool byPositive = rhs->lo == rhs->hi && rhs->lo.isStrictlyPositive();
    switch (bin.getKind()) {
    case AffineExprKind::Add:
      result = addRanges(*lhs, *rhs);
      break;
    case AffineExprKind::Mul:
      result = mulRanges(*lhs, *rhs);
      break;
    case AffineExprKind::FloorDiv:
      if (byPositive)
        result = SignedIntRange{floorDiv(lhs->lo, rhs->lo),
                                floorDiv(lhs->hi, rhs->lo)};
      break;
    case AffineExprKind::Mod:
      // Never negative, and below the divisor.
      if (byPositive)
        result = SignedIntRange{ap128(0), rhs->lo - 1};
      break;
    default:
      break;
    }
  }
  SignedIntRange safe = *getSafeSignedRange(IndexType::get(expr.getContext()));
  if (!result || !rangeContainedIn(*result, safe))
    return std::nullopt;
  return result;
}

std::optional<SignedIntRange> BoundsAt::range(Value v, unsigned depth) {
  if (auto it = memo.find(v); it != memo.end())
    return it->second;
  auto safe = getSafeSignedRange(v.getType());
  if (!safe || depth > kMaxDepth)
    return std::nullopt;

  // What the computation of `v` says, as long as it stays within the type and
  // so does not wrap.
  std::optional<SignedIntRange> known;
  Operation *def = v.getDefiningOp();
  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst))) {
    known = SignedIntRange{cst.sext(kRangeBits), cst.sext(kRangeBits)};
  } else if (auto arg = dyn_cast<BlockArgument>(v)) {
    // Of the arguments of the body of a loop, its bounds say something of the
    // induction variables only: a value that the loop carries is any value.
    Operation *loop = arg.getOwner()->getParentOp();
    unsigned pos = arg.getArgNumber();
    if (auto forOp = affine::getForInductionVarOwner(v)) {
      known = ivRange(forOp.getLowerBoundMap(), forOp.getLowerBoundOperands(),
                      forOp.getUpperBoundMap(), forOp.getUpperBoundOperands(),
                      depth + 1);
    } else if (auto parallel = affine::getAffineParallelInductionVarOwner(v)) {
      known = ivRange(parallel.getLowerBoundMap(pos),
                      parallel.getLowerBoundsOperands(),
                      parallel.getUpperBoundMap(pos),
                      parallel.getUpperBoundsOperands(), depth + 1);
    } else if (auto scfFor = dyn_cast_or_null<scf::ForOp>(loop)) {
      if (scfFor.getInductionVar() == v)
        known =
            scfIVRange(scfFor.getLowerBound(), scfFor.getUpperBound(),
                       scfFor.getStep(), scfFor.getUnsignedCmp(), depth + 1);
    } else if (auto scfParallel = dyn_cast_or_null<scf::ParallelOp>(loop)) {
      known = scfIVRange(
          scfParallel.getLowerBound()[pos], scfParallel.getUpperBound()[pos],
          scfParallel.getStep()[pos], scfParallel.getUnsignedCmp(), depth + 1);
    }
  } else if (isa<arith::IndexCastOp, arith::ExtSIOp>(def)) {
    // A cast that extends the sign keeps the value of an operand that the
    // result holds,
    known = range(def->getOperand(0), depth + 1);
  } else if (isa<arith::IndexCastUIOp, arith::ExtUIOp>(def)) {
    // and so does one that extends with zeros, if the operand is not negative.
    known = range(def->getOperand(0), depth + 1);
    if (known && known->lo.isNegative())
      known.reset();
  } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
    auto lhs = range(def->getOperand(0), depth + 1);
    auto rhs = range(def->getOperand(1), depth + 1);
    if (lhs && rhs)
      known = isa<arith::AddIOp>(def)   ? addRanges(*lhs, *rhs)
              : isa<arith::SubIOp>(def) ? subRanges(*lhs, *rhs)
                                        : mulRanges(*lhs, *rhs);
  } else if (isa<arith::DivUIOp, arith::DivSIOp, arith::RemUIOp,
                 arith::RemSIOp>(def)) {
    // By a positive constant. On a dividend that is not negative, the signed
    // and the unsigned operations agree; an unsigned remainder is below the
    // divisor whatever the dividend.
    auto d = matchPositiveDivisor(def->getOperand(1), *safe);
    auto lhs = range(def->getOperand(0), depth + 1);
    bool nonNegative = lhs && !lhs->lo.isNegative();
    if (d &&
        (isa<arith::RemUIOp>(def) || (isa<arith::RemSIOp>(def) && nonNegative)))
      known = SignedIntRange{ap128(0), *d - 1};
    else if (d && isa<arith::DivUIOp, arith::DivSIOp>(def) && nonNegative)
      known = SignedIntRange{lhs->lo.sdiv(*d), lhs->hi.sdiv(*d)};
  } else if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
    AffineMap map = apply.getAffineMap();
    known = range(map.getResult(0), map.getNumDims(), apply.getMapOperands(),
                  depth + 1);
  }
  if (known && rangeContainedIn(*known, *safe))
    noWrap.insert(v);
  else
    known.reset();

  // Met with what is assumed of `v` itself.
  if (auto it = assumed.find(v); it != assumed.end())
    known = known ? SignedIntRange{smax(known->lo, it->second.lo),
                                   smin(known->hi, it->second.hi)}
                  : it->second;
  if (known && !rangeContainedIn(*known, *safe))
    known.reset();
  memo[v] = known;
  return known;
}

bool BoundsAt::doesNotWrap(Value v) {
  range(v);
  return noWrap.contains(v);
}

// One term `coeff * val` of a sum, with the range of `val`.
struct BoundedSumTerm {
  Value val;
  APInt coeff;
  SignedIntRange range;
};

// A value written as `constSum` plus terms, through the additions, the
// subtractions, the multiplications by a constant, the casts and the
// affine.apply that it is computed with and that do not wrap. What is not such
// a computation is a term.
struct LinearSum {
  BoundsAt &bounds;
  SmallVector<BoundedSumTerm> terms;
  APInt constSum = ap128(0);
  unsigned budget = kMaxSumVisits;

  // Adds `scale * v`, and `scale * expr` over `operands`. False if less than
  // all of it was added.
  bool add(Value v, const APInt &scale);
  bool add(AffineExpr expr, unsigned numDims, ValueRange operands,
           const APInt &scale);

private:
  bool addConstant(const APInt &scale, const APInt &c);
  bool addParts(Value v, const APInt &scale);
};

bool LinearSum::addConstant(const APInt &scale, const APInt &c) {
  APInt product;
  return checkedMul(scale, c, product) &&
         checkedAdd(constSum, product, constSum);
}

// Adds `scale * v` as what `v` is computed from, if that does not wrap.
bool LinearSum::addParts(Value v, const APInt &scale) {
  Operation *def = v.getDefiningOp();
  if (!def || !bounds.doesNotWrap(v))
    return false;
  if (isa<arith::AddIOp, arith::SubIOp>(def))
    return add(def->getOperand(0), scale) &&
           add(def->getOperand(1), isa<arith::SubIOp>(def) ? -scale : scale);
  if (isa<arith::MulIOp>(def)) {
    APInt k;
    if (!matchPattern(def->getOperand(1), m_ConstantInt(&k)))
      return false;
    APInt nextScale = scale * k.sext(kRangeBits);
    return nextScale.isSignedIntN(64) && add(def->getOperand(0), nextScale);
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(def)) {
    // Only an operand that is itself such a computation is looked into:
    // another one is not a better term than its cast.
    Value in = def->getOperand(0);
    return isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                           arith::IndexCastOp, arith::IndexCastUIOp,
                           affine::AffineApplyOp>(in.getDefiningOp()) &&
           add(in, scale);
  }
  if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
    AffineMap map = apply.getAffineMap();
    return add(map.getResult(0), map.getNumDims(), apply.getMapOperands(),
               scale);
  }
  return false;
}

bool LinearSum::add(Value v, const APInt &scale) {
  if (budget == 0)
    return false;
  --budget;
  auto r = bounds.range(v);
  if (!r)
    return false;
  // A constant, or what the assumptions leave one value for.
  if (r->lo == r->hi)
    return addConstant(scale, r->lo);

  // A sum that an assumption bounds itself, such as the `k - 1` of
  // `assume(ult(k - 1, 4))`, stays whole: `(k - 1) * 1188` over 54 is then
  // `(k - 1) * 22` and not `k * 22 - 22`.
  bool whole = bounds.isAssumed(v) &&
               isa_and_nonnull<arith::AddIOp, arith::SubIOp>(v.getDefiningOp());
  size_t numTerms = terms.size();
  APInt savedConst = constSum;
  if (!whole && addParts(v, scale))
    return true;
  terms.truncate(numTerms);
  constSum = savedConst;
  terms.push_back({v, scale, *r});
  return true;
}

bool LinearSum::add(AffineExpr expr, unsigned numDims, ValueRange operands,
                    const APInt &scale) {
  if (budget == 0)
    return false;
  --budget;
  if (auto cst = dyn_cast<AffineConstantExpr>(expr))
    return addConstant(scale, ap128(cst.getValue()));
  if (auto dim = dyn_cast<AffineDimExpr>(expr))
    return add(operands[dim.getPosition()], scale);
  if (auto sym = dyn_cast<AffineSymbolExpr>(expr))
    return add(operands[numDims + sym.getPosition()], scale);
  auto bin = cast<AffineBinaryOpExpr>(expr);
  if (bin.getKind() == AffineExprKind::Add)
    return add(bin.getLHS(), numDims, operands, scale) &&
           add(bin.getRHS(), numDims, operands, scale);
  auto factor = dyn_cast<AffineConstantExpr>(bin.getRHS());
  if (bin.getKind() != AffineExprKind::Mul || !factor)
    return false;
  APInt nextScale = scale * ap128(factor.getValue());
  return nextScale.isSignedIntN(64) &&
         add(bin.getLHS(), numDims, operands, nextScale);
}

// Adds the range of `t.coeff * t.val` to `acc`, unless 128 bits do not hold
// the result.
bool addTermRange(SignedIntRange &acc, const BoundedSumTerm &t) {
  APInt a, b;
  return checkedMul(t.coeff, t.range.lo, a) &&
         checkedMul(t.coeff, t.range.hi, b) &&
         checkedAdd(acc.lo, smin(a, b), acc.lo) &&
         checkedAdd(acc.hi, smax(a, b), acc.hi);
}

// Whether `constPart` plus `terms` can be computed in `ty`: a term of another
// type is cast, which is between `index` and an integer, and what is negative
// of the sum and what is positive of it both are within `safe`, so that no
// part of the sum wraps in whichever order it is added up.
bool sumFits(ArrayRef<BoundedSumTerm> terms, const APInt &constPart, Type ty,
             const SignedIntRange &safe) {
  APInt zero = ap128(0);
  SignedIntRange extent{smin(constPart, zero), smax(constPart, zero)};
  for (const BoundedSumTerm &t : terms) {
    Type termTy = t.val.getType();
    SignedIntRange range;
    if ((termTy != ty && !termTy.isIndex() && !ty.isIndex()) ||
        !addTermRange(range, t) ||
        !checkedAdd(extent.lo, smin(range.lo, zero), extent.lo) ||
        !checkedAdd(extent.hi, smax(range.hi, zero), extent.hi))
      return false;
  }
  return rangeContainedIn(extent, safe);
}

// Computes `constPart` plus `terms` in `ty`, which sumFits holds for.
Value materializeSum(ArrayRef<BoundedSumTerm> terms, const APInt &constPart,
                     Type ty, Location loc, PatternRewriter &rewriter) {
  Value acc;
  for (const BoundedSumTerm &t : terms) {
    Value v = t.val;
    if (v.getType() != ty)
      v = arith::IndexCastOp::create(rewriter, loc, ty, v);
    if (!t.coeff.isOne())
      v = arith::MulIOp::create(rewriter, loc, v,
                                createConst(rewriter, loc, ty, t.coeff));
    acc = acc ? arith::AddIOp::create(rewriter, loc, acc, v).getResult() : v;
  }
  if (acc && constPart.isZero())
    return acc;
  Value c = createConst(rewriter, loc, ty, constPart);
  return acc ? arith::AddIOp::create(rewriter, loc, acc, c).getResult() : c;
}

// `(constPart + terms) mod d`, or `floordiv d`, as an affine.apply at `op`, if
// that is an index and the terms are dimensions of its affine scope: what
// simplifies affine expressions under the conditions around them then reads
// it. sumFits holds for the sum.
Value materializeAffineDivRem(Operation *op, ArrayRef<BoundedSumTerm> terms,
                              const APInt &constPart, const APInt &d,
                              bool isRem, PatternRewriter &rewriter) {
  Region *scope = affine::getAffineScope(op);
  if (!op->getResult(0).getType().isIndex() || !scope)
    return nullptr;
  MLIRContext *ctx = rewriter.getContext();
  // A symbol is a valid dimension, and is made a symbol again below.
  SmallVector<Value> operands;
  AffineExpr sum = getAffineConstantExpr(constPart.getSExtValue(), ctx);
  for (const BoundedSumTerm &t : terms) {
    if (!affine::isValidDim(t.val, scope))
      return nullptr;
    sum = sum + getAffineDimExpr(operands.size(), ctx) * t.coeff.getSExtValue();
    operands.push_back(t.val);
  }
  int64_t divisor = d.getSExtValue();
  AffineMap map = AffineMap::get(operands.size(), 0,
                                 isRem ? sum % divisor : sum.floorDiv(divisor));
  affine::canonicalizeMapAndOperands(&map, &operands);
  return affine::AffineApplyOp::create(rewriter, op->getLoc(), map, operands);
}

// Simplifies `op`, the division or the remainder of `lhs` by a positive
// constant `d`, where the assumptions ahead of it keep `lhs` from being
// negative. `lhs` is written as a sum that does not wrap,
//   lhs = d * (quotient terms + qConst) + (remainder terms + rConst),
// with a second part that is not negative: the quotient is then the first part
// plus that of the second, and the remainder is that of the second, which are
// gone if the second part is below `d`.
LogicalResult simplifyBoundedDivRem(Operation *op, PatternRewriter &rewriter) {
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  Type ty = lhs.getType();
  Location loc = op->getLoc();
  bool isRem = isa<arith::RemUIOp, arith::RemSIOp>(op);
  auto safe = getSafeSignedRange(ty);
  auto dOr = safe ? matchPositiveDivisor(rhs, *safe) : std::nullopt;
  if (!dOr)
    return failure();
  const APInt &d = *dOr;

  BoundsAt bounds(op);
  if (bounds.empty())
    return failure();
  LinearSum sum{bounds};
  if (!sum.add(lhs, ap128(1)))
    return failure();

  // The terms of one value add up, and may cancel:
  // `(16 * a + b) + (-16 * a + 16 * c)` is not negative, which the ranges of
  // its two halves do not say.
  SmallVector<BoundedSumTerm> merged;
  for (const BoundedSumTerm &t : sum.terms) {
    BoundedSumTerm *same = nullptr;
    for (BoundedSumTerm &m : merged)
      if (m.val == t.val)
        same = &m;
    if (same)
      same->coeff += t.coeff;
    else
      merged.push_back(t);
  }

  // The terms whose coefficient `d` divides make the quotient.
  SmallVector<BoundedSumTerm> qTerms, rTerms;
  SignedIntRange whole{sum.constSum, sum.constSum}, r;
  for (BoundedSumTerm t : merged) {
    if (t.coeff.isZero())
      continue;
    bool divisible = t.coeff.srem(d).isZero();
    if (!addTermRange(whole, t) || (!divisible && !addTermRange(r, t)))
      return failure();
    if (divisible)
      t.coeff = t.coeff.sdiv(d);
    (divisible ? qTerms : rTerms).push_back(t);
  }

  // `lhs` is in the range of the sum. Not negative, its signed and its
  // unsigned division agree; below `d`, there is nothing to divide.
  if (whole.lo.isNegative())
    return failure();
  if (whole.hi.slt(d)) {
    rewriter.replaceOp(op,
                       isRem ? lhs : createConst(rewriter, loc, ty, ap128(0)));
    return success();
  }

  // Of the constant, as many `d` go to the quotient as leave the remainder
  // part, at its least, in `[0, d)`.
  APInt least, qd, rConst, remHi;
  if (!checkedAdd(r.lo, sum.constSum, least))
    return failure();
  APInt qConst = floorDiv(least, d);
  if (!checkedMul(qConst, d, qd) || !checkedSub(sum.constSum, qd, rConst) ||
      !checkedAdd(r.hi, rConst, remHi))
    return failure();

  // Worth it if nothing is left to divide, if a term went to the quotient, or
  // if part of the constant did, which happens once as it leaves less than
  // `d`.
  bool divides = remHi.sge(d);
  if (divides && qTerms.empty() && (sum.constSum.isZero() || qConst.isZero()))
    return failure();
  if ((isRem || divides) && !sumFits(rTerms, rConst, ty, *safe))
    return failure();
  if (!isRem && !sumFits(qTerms, qConst, ty, *safe))
    return failure();

  // What is left to divide, if anything is: the remainder part by `d`.
  Value rest;
  if (divides) {
    rest = materializeAffineDivRem(op, rTerms, rConst, d, isRem, rewriter);
    if (!rest) {
      rest = materializeSum(rTerms, rConst, ty, loc, rewriter);
      rest = isRem
                 ? arith::RemUIOp::create(rewriter, loc, rest, rhs).getResult()
                 : arith::DivUIOp::create(rewriter, loc, rest, rhs).getResult();
    }
  }
  Value result;
  if (isRem) {
    result = divides ? rest : materializeSum(rTerms, rConst, ty, loc, rewriter);
  } else {
    result = materializeSum(qTerms, qConst, ty, loc, rewriter);
    if (divides)
      result = arith::AddIOp::create(rewriter, loc, result, rest);
  }
  rewriter.replaceOp(op, result);
  return success();
}

template <typename OpTy>
struct SimplifyBoundedDivRem : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    return simplifyBoundedDivRem(op, rewriter);
  }
};

// The ends of `range`, which 64 bits hold as it is within a type of at most 64.
std::optional<std::pair<int64_t, int64_t>>
toInt64Range(const std::optional<SignedIntRange> &range) {
  if (!range)
    return std::nullopt;
  return std::make_pair(range->lo.getSExtValue(), range->hi.getSExtValue());
}

} // namespace

std::optional<std::pair<int64_t, int64_t>>
mlir::enzyme::getConstantRange(Value v) {
  return toInt64Range(BoundsAt().range(v));
}

std::optional<std::pair<int64_t, int64_t>>
mlir::enzyme::getConstantRange(AffineMap map, ValueRange operands) {
  if (map.getNumResults() != 1)
    return std::nullopt;
  // Simplified, the expression has each operand in one term, so that what
  // cancels in it does not widen the range.
  AffineExpr expr = simplifyAffineExpr(map.getResult(0), map.getNumDims(),
                                       map.getNumSymbols());
  return toInt64Range(BoundsAt().range(expr, map.getNumDims(), operands));
}

void mlir::enzyme::populateAssumedBoundsDivRemPatterns(
    RewritePatternSet &patterns) {
  patterns.add<SimplifyBoundedDivRem<arith::DivUIOp>,
               SimplifyBoundedDivRem<arith::RemUIOp>,
               SimplifyBoundedDivRem<arith::DivSIOp>,
               SimplifyBoundedDivRem<arith::RemSIOp>>(patterns.getContext());
}
