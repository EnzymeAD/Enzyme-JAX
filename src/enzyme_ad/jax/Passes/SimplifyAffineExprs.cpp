
#include "AffineUtils.h"
#include "Passes.h"
#include "mlir/Analysis/Presburger/PresburgerRelation.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "llvm/ADT/ScopeExit.h"

#include <isl/aff.h>
#include <isl/aff_type.h>
#include <isl/ast.h>
#include <isl/ast_build.h>
#include <isl/constraint.h>
#include <isl/ctx.h>
#include <isl/id.h>
#include <isl/local_space.h>
#include <isl/map.h>
#include <isl/map_type.h>
#include <isl/mat.h>
#include <isl/set.h>
#include <isl/space.h>
#include <isl/space_type.h>
#include <isl/val.h>
#include <optional>

extern "C" {
#include <isl_ast_build_expr.h>
}

#define DEBUG_TYPE "simplify-affine-exprs"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_SIMPLIFYAFFINEEXPRSPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace affine;

isl_mat *createConstraintRows(isl_ctx *ctx,
                              affine::FlatAffineValueConstraints &cst,
                              bool isEq) {
  unsigned numRows = isEq ? cst.getNumEqualities() : cst.getNumInequalities();
  unsigned numDimIds = cst.getNumDimVars();
  unsigned numLocalIds = cst.getNumLocalVars();
  unsigned numSymbolIds = cst.getNumSymbolVars();

  LLVM_DEBUG(llvm::dbgs() << "createConstraintRows " << numRows << " "
                          << numDimIds << " " << numLocalIds << " "
                          << numSymbolIds << "\n");

  unsigned numCols = cst.getNumCols();
  isl_mat *mat = isl_mat_alloc(ctx, numRows, numCols);

  for (unsigned i = 0; i < numRows; i++) {
    // Get the row based on isEq.
    auto row = isEq ? cst.getEquality(i) : cst.getInequality(i);

    assert(row.size() == numCols);

    // Dims stay at the same positions.
    for (unsigned j = 0; j < numDimIds; j++)
      mat = isl_mat_set_element_si(mat, i, j, (int64_t)row[j]);
    // Output local ids before symbols.
    for (unsigned j = 0; j < numLocalIds; j++)
      mat = isl_mat_set_element_si(mat, i, j + numDimIds,
                                   (int64_t)row[j + numDimIds + numSymbolIds]);
    // Output symbols in the end.
    for (unsigned j = 0; j < numSymbolIds; j++)
      mat = isl_mat_set_element_si(mat, i, j + numDimIds + numLocalIds,
                                   (int64_t)row[j + numDimIds]);
    // Finally outputs the constant.
    mat =
        isl_mat_set_element_si(mat, i, numCols - 1, (int64_t)row[numCols - 1]);
  }
  return mat;
}

static LogicalResult addAffineIfOpDomain(AffineIfOp ifOp, bool isElse,
                                         FlatAffineValueConstraints *domain) {
  IntegerSet set = ifOp.getIntegerSet();
  // Canonicalize set and operands to ensure unique values for
  // FlatAffineValueConstraints below and for early simplification.
  SmallVector<Value> operands(ifOp.getOperands());
  canonicalizeSetAndOperands(&set, &operands);

  // Create the base constraints from the integer set attached to ifOp. This
  // fails for semi-affine sets, which cannot be flattened.
  FailureOr<FlatAffineValueConstraints> cst =
      FlatAffineValueConstraints::create(set, operands);
  if (failed(cst)) {
    LLVM_DEBUG(llvm::dbgs()
               << "semi-affine integer sets in 'affine.if' not supported\n");
    return failure();
  }

  if (!isElse) {
    domain->mergeAndAlignVarsWithOther(0, &*cst);
    domain->append(*cst);
    return success();
  }

  presburger::PresburgerRelation pr(*cst);
  pr = pr.complement();
  if (pr.getNumDisjuncts() > 1) {
    // TODO: we can turn the domain into a PresburgerSet that supports
    // disjunctions, and update the ISL lowering to handle that correctly.
    LLVM_DEBUG(llvm::dbgs()
               << "disjunctive conditions in 'else' not yet supported\n");
    return failure();
  }

  FlatLinearValueConstraints flvc(
      presburger::IntegerPolyhedron(pr.getDisjunct(0)), cst->getMaybeValues());

  domain->mergeAndAlignVarsWithOther(0, &flvc);
  domain->append(flvc);
  return success();
}

// Loop bound operands that are symbols only by virtue of dominating the affine
// scope (e.g. an index_cast defined in an scf.if above a gpu wrapper) are
// rejected by FlatAffineValueConstraints::addBound, which only accepts
// symbols defined at the top level of a scope. Register them as symbols of the
// domain up front so the bound constraints can still be added.
static void addDominatingBoundSymbols(AffineMap map, ValueRange mapOperands,
                                      Region *scope,
                                      FlatAffineValueConstraints *domain) {
  SmallVector<Value> operands(mapOperands);
  fullyComposeAffineMapAndOperands(&map, &operands);
  map = simplifyAffineMap(map);
  canonicalizeMapAndOperands(&map, &operands);
  for (Value operand : operands)
    if (!domain->containsVar(operand) && !isAffineInductionVar(operand) &&
        !isValidSymbol(operand) && isValidSymbol(operand, scope))
      domain->appendSymbolVar(operand);
}

static LogicalResult getIndexSetEx(ArrayRef<Operation *> ops,
                                   ArrayRef<bool> isElse,
                                   FlatAffineValueConstraints *domain,
                                   bool allowFail = false) {
  assert(ops.size() == isElse.size() &&
         "expected co-indexed ops and isElse arrays");
  SmallVector<Value> indices;
  SmallVector<Operation *> loopOps;
  size_t numDims = 0;
  for (Operation *op : ops) {
    if (!isa<AffineForOp, AffineIfOp, AffineParallelOp>(op)) {
      LLVM_DEBUG(llvm::dbgs() << "getIndexSet only handles affine.for/if/"
                                 "parallel ops");
      return failure();
    }
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      loopOps.push_back(forOp);
      // An AffineForOp retains only 1 induction variable.
      numDims += 1;
    } else if (AffineParallelOp parallelOp = dyn_cast<AffineParallelOp>(op)) {
      loopOps.push_back(parallelOp);
      numDims += parallelOp.getNumDims();
    }
  }
  extractInductionVars(loopOps, indices);
  // Reset while associating Values in 'indices' to the domain.
  *domain = FlatAffineValueConstraints(numDims, /*numSymbols=*/0,
                                       /*numLocals=*/0, indices);
  for (auto &&[op, complement] : llvm::zip(ops, isElse)) {
    // Add constraints from forOp's bounds.
    if (AffineForOp forOp = dyn_cast<AffineForOp>(op)) {
      Region *scope = getAffineScope(forOp);
      addDominatingBoundSymbols(forOp.getLowerBoundMap(),
                                forOp.getLowerBoundOperands(), scope, domain);
      addDominatingBoundSymbols(forOp.getUpperBoundMap(),
                                forOp.getUpperBoundOperands(), scope, domain);
      if (failed(domain->addAffineForOpDomain(forOp)))
        return failure();
    } else if (auto ifOp = dyn_cast<AffineIfOp>(op)) {
      if (failed(addAffineIfOpDomain(ifOp, complement, domain)) && !allowFail)
        return failure();
    } else if (auto parallelOp = dyn_cast<AffineParallelOp>(op)) {
      Region *scope = getAffineScope(parallelOp);
      addDominatingBoundSymbols(parallelOp.getLowerBoundsMap(),
                                parallelOp.getLowerBoundsOperands(), scope,
                                domain);
      addDominatingBoundSymbols(parallelOp.getUpperBoundsMap(),
                                parallelOp.getUpperBoundsOperands(), scope,
                                domain);
      if (failed(domain->addAffineParallelOpDomain(parallelOp)))
        return failure();
    }
  }
  return success();
}

std::tuple<isl_set *, FlatAffineValueConstraints>
getDomain(isl_ctx *ctx, Operation *op, bool overApproximationAllowed = false) {
  // Extract the affine for/if ops enclosing the caller and insert them into the
  // enclosingOps list.
  using EnclosingOpList = llvm::SmallVector<mlir::Operation *, 8>;
  EnclosingOpList enclosingOps;
  affine::getEnclosingAffineOps(*op, &enclosingOps);
  SmallVector<bool> isElse;
  for (auto enclosing : enclosingOps) {
    if (auto ifOp = dyn_cast<AffineIfOp>(enclosing)) {
      if (ifOp.getElseRegion().isAncestor(op->getParentRegion())) {
        isElse.push_back(true);
        continue;
      }
    }
    isElse.push_back(false);
  }
  // The domain constraints can then be collected from the enclosing ops.
  mlir::affine::FlatAffineValueConstraints cst;
  auto res = succeeded(
      getIndexSetEx(enclosingOps, isElse, &cst, overApproximationAllowed));
  if (!res)
    return {nullptr, FlatAffineValueConstraints()};

  // Symbol values, which could be a BlockArgument, or the result of DimOp or
  // IndexCastOp, or even an affine.apply. Here we limit the cases to be either
  // BlockArgument or IndexCastOp, and if it is an IndexCastOp, the cast source
  // should be a top-level BlockArgument.
  SmallVector<mlir::Value, 8> symValues;
  cst.getValues(cst.getNumDimVars(), cst.getNumDimAndSymbolVars(), &symValues);
  SmallVector<int64_t, 8> eqs, inEqs;
  isl_mat *eqMat = createConstraintRows(ctx, cst, /*isEq=*/true);
  isl_mat *ineqMat = createConstraintRows(ctx, cst, /*isEq=*/false);
  LLVM_DEBUG({
    llvm::dbgs() << "Adding domain relation\n";
    llvm::dbgs() << " ISL eq mat:\n";
    isl_mat_dump(eqMat);
    llvm::dbgs() << " ISL ineq mat:\n";
    isl_mat_dump(ineqMat);
    llvm::dbgs() << "\n";
  });

  isl_space *space =
      isl_space_set_alloc(ctx, cst.getNumSymbolVars(), cst.getNumDimVars());
  LLVM_DEBUG(llvm::dbgs() << "space: ");
  LLVM_DEBUG(isl_space_dump(space));
  return {isl_set_from_basic_set(isl_basic_set_from_constraint_matrices(
              space, eqMat, ineqMat, isl_dim_set, isl_dim_div, isl_dim_param,
              isl_dim_cst)),
          cst};
}

using PosMapTy = llvm::MapVector<unsigned, unsigned>;

struct AffineExprToIslAffConverter {
  PosMapTy dimPosMap;
  PosMapTy symPosMap;
  isl_local_space *ls;
  isl_ctx *ctx;

  isl_aff *getIslAff(AffineExpr expr) {
    if (auto bo = dyn_cast<AffineBinaryOpExpr>(expr)) {
      isl_aff *lhs = getIslAff(bo.getLHS());
      isl_aff *rhs = getIslAff(bo.getRHS());
      switch (bo.getKind()) {
      case mlir::AffineExprKind::Add:
        return isl_aff_add(lhs, rhs);
      case mlir::AffineExprKind::CeilDiv:
        if (isl_aff_is_cst(rhs) != isl_bool_true)
          break;
        return isl_aff_ceil(isl_aff_div(lhs, rhs));
      case mlir::AffineExprKind::FloorDiv:
        if (isl_aff_is_cst(rhs) != isl_bool_true)
          break;
        return isl_aff_floor(isl_aff_div(lhs, rhs));
      case mlir::AffineExprKind::Mod: {
        if (isl_aff_is_cst(rhs) != isl_bool_true)
          break;
        isl_aff *r = isl_aff_mod_val(lhs, isl_aff_get_constant_val(rhs));
        isl_aff_free(rhs);
        return r;
      }
      case mlir::AffineExprKind::Mul:
        if (isl_aff_is_cst(lhs) != isl_bool_true &&
            isl_aff_is_cst(rhs) != isl_bool_true)
          break;
        return isl_aff_mul(lhs, rhs);
      default:
        LLVM_DEBUG(llvm::dbgs()
                   << "Unhandled kind " << (unsigned)bo.getKind() << "\n");
        break;
      }
      // Semi-affine: a division or modulus by a symbol, or a product of two
      // non-constants, has no isl affine form.
      isl_aff_free(lhs);
      isl_aff_free(rhs);
      return nullptr;
    } else if (auto c = dyn_cast<AffineConstantExpr>(expr)) {
      return isl_aff_val_on_domain(isl_local_space_copy(ls),
                                   isl_val_int_from_si(ctx, c.getValue()));
    } else if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      unsigned pos = dimPosMap[dim.getPosition()];
      return isl_aff_var_on_domain(isl_local_space_copy(ls), isl_dim_set, pos);
    } else if (auto sym = dyn_cast<AffineSymbolExpr>(expr)) {
      unsigned pos = symPosMap[sym.getPosition()];
      return isl_aff_var_on_domain(isl_local_space_copy(ls), isl_dim_param,
                                   pos);
    }
    LLVM_DEBUG(llvm::dbgs() << "Unhandled expr " << expr << "\n");
    return nullptr;
  }
};

AffineExpr internalAdd(AffineExpr LHS, AffineExpr RHS, bool allownegate = true);

// Decompose `term` into (body, coeff) such that term == body * coeff.
static std::pair<AffineExpr, int64_t> decomposeMulByConst(AffineExpr term) {
  if (auto bin = dyn_cast<AffineBinaryOpExpr>(term))
    if (bin.getKind() == AffineExprKind::Mul)
      if (auto cst = dyn_cast<AffineConstantExpr>(bin.getRHS()))
        return {bin.getLHS(), cst.getValue()};
  return {term, 1};
}

// Fold the implicit remainder c*e + (-c*k)*(e floordiv k) to (e mod k) * c.
// This is a pure integer identity, valid for any e and constants c, k > 1.
static std::optional<AffineExpr> tryFoldImplicitMod(AffineExpr A,
                                                    AffineExpr B) {
  for (int i = 0; i < 2; i++) {
    auto [e, c] = decomposeMulByConst(i == 0 ? A : B);
    auto [divBody, divCoeff] = decomposeMulByConst(i == 0 ? B : A);
    auto div = dyn_cast<AffineBinaryOpExpr>(divBody);
    if (!div || div.getKind() != AffineExprKind::FloorDiv)
      continue;
    auto kCst = dyn_cast<AffineConstantExpr>(div.getRHS());
    if (!kCst || kCst.getValue() < 2)
      continue;
    if (div.getLHS() != e)
      continue;
    if (divCoeff != -c * kCst.getValue())
      continue;
    return (e % kCst.getValue()) * c;
  }
  return std::nullopt;
}

AffineExpr commonAddWithMul(AffineExpr LHS, AffineExpr RHS,
                            bool allownegate = true) {
  if (auto folded = tryFoldImplicitMod(LHS, RHS))
    return *folded;
  auto lhsD = llvm::DynamicAPInt(LHS.getLargestKnownDivisor());
  auto rhsD = llvm::DynamicAPInt(RHS.getLargestKnownDivisor());
  auto gcd = llvm::int64fromDynamicAPInt(llvm::gcd(abs(lhsD), abs(rhsD)));
  SmallVector<int64_t, 2> vals;

  if (gcd != 1)
    vals.push_back(gcd);
  bool negate = false;
  for (auto v : {LHS, RHS})
    if (auto bin = dyn_cast<AffineBinaryOpExpr>(v)) {
      if (auto cst1 = dyn_cast<AffineConstantExpr>(bin.getLHS()))
        if (cst1.getValue() < 0)
          negate = true;
      if (auto cst2 = dyn_cast<AffineConstantExpr>(bin.getRHS()))
        if (cst2.getValue() < 0)
          negate = true;
    }
  if (negate && allownegate)
    vals.push_back(-gcd);

  for (auto val : vals) {
    auto LHSg = val == -1 ? (LHS * val) : LHS.floorDiv(val);
    auto RHSg = val == -1 ? (RHS * val) : RHS.floorDiv(val);
    auto add = internalAdd(LHSg, RHSg, val != -1);
    auto add2 = dyn_cast<AffineBinaryOpExpr>(add);
    if (!add2)
      return add * val;
    if (add2.getKind() != AffineExprKind::Add)
      return add * val;
    if (!((add2.getLHS() == LHSg && add2.getRHS() == RHSg) ||
          (add2.getRHS() == LHSg && add2.getLHS() == RHSg)))
      return add * val;
  }

  return LHS + RHS;
}

bool affineCmp(AffineExpr lhs, AffineExpr rhs) {
  if (isa<AffineConstantExpr>(lhs) && !isa<AffineConstantExpr>(rhs))
    return true;

  if (!isa<AffineConstantExpr>(lhs) && isa<AffineConstantExpr>(rhs))
    return false;

  if (auto L = dyn_cast<AffineConstantExpr>(lhs))
    if (auto R = dyn_cast<AffineConstantExpr>(rhs))
      return L.getValue() < R.getValue();

  if (isa<AffineSymbolExpr>(lhs) && !isa<AffineSymbolExpr>(rhs))
    return true;

  if (!isa<AffineSymbolExpr>(lhs) && isa<AffineSymbolExpr>(rhs))
    return false;

  if (auto L = dyn_cast<AffineSymbolExpr>(lhs))
    if (auto R = dyn_cast<AffineSymbolExpr>(rhs))
      return L.getPosition() < R.getPosition();

  if (isa<AffineDimExpr>(lhs) && !isa<AffineDimExpr>(rhs))
    return true;

  if (!isa<AffineDimExpr>(lhs) && isa<AffineDimExpr>(rhs))
    return false;

  if (auto L = dyn_cast<AffineDimExpr>(lhs))
    if (auto R = dyn_cast<AffineDimExpr>(rhs))
      return L.getPosition() < R.getPosition();

  auto L = cast<AffineBinaryOpExpr>(lhs);
  auto R = cast<AffineBinaryOpExpr>(rhs);
  if (affineCmp(L.getLHS(), R.getLHS()))
    return true;
  if (affineCmp(R.getLHS(), L.getLHS()))
    return false;

  if (affineCmp(L.getRHS(), R.getRHS()))
    return true;
  if (affineCmp(R.getRHS(), L.getRHS()))
    return false;
  return L.getKind() < R.getKind();
}

SmallVector<AffineExpr> getSumOperands(AffineExpr expr) {
  SmallVector<AffineExpr> todo = {expr};
  SmallVector<AffineExpr> base;
  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    if (auto Add = dyn_cast<AffineBinaryOpExpr>(cur))
      if (Add.getKind() == AffineExprKind::Add) {
        todo.push_back(Add.getLHS());
        todo.push_back(Add.getRHS());
        continue;
      }
    base.push_back(cur);
  }
  return base;
}

AffineExpr sortSum(AffineExpr expr) {
  auto Add = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!Add)
    return expr;
  auto exprs = getSumOperands(Add);
  llvm::sort(exprs, affineCmp);
  auto res = exprs[0];
  for (int i = 1; i < exprs.size(); i++)
    res = res + exprs[i];
  return res;
}

AffineExpr internalAdd(AffineExpr LHS, AffineExpr RHS, bool allownegate) {
  SmallVector<AffineExpr> base[2] = {getSumOperands(LHS), getSumOperands(RHS)};
  if (base[0].size() == 1 && base[1].size() == 1)
    return commonAddWithMul(LHS, RHS, allownegate);

  llvm::sort(base[0], affineCmp);
  llvm::sort(base[1], affineCmp);

  for (int i = 0; i < base[0].size(); i++)
    for (int j = 0; j < base[1].size(); j++) {
      auto fuse = commonAddWithMul(base[0][i], base[1][j]);
      bool simplified = false;
      if (auto Add = dyn_cast<AffineBinaryOpExpr>(fuse)) {
        if (Add.getLHS() == base[0][i] && Add.getRHS() == base[1][j])
          simplified = true;
        if (Add.getRHS() == base[0][i] && Add.getLHS() == base[1][j])
          simplified = true;
      }
      if (!simplified) {
        for (int i2 = 0; i2 < base[0].size(); i2++) {
          if (i != i2)
            fuse = commonAddWithMul(fuse, base[0][i2]);
        }
        for (int j2 = 0; j2 < base[1].size(); j2++) {
          if (j != j2)
            fuse = commonAddWithMul(fuse, base[1][j2]);
        }
        return fuse;
      }
    }
  return commonAddWithMul(LHS, RHS, allownegate);
}

AffineExpr mlir::enzyme::recreateExpr(AffineExpr expr) {
  if (auto bin = dyn_cast<AffineBinaryOpExpr>(expr)) {
    auto lhs = recreateExpr(bin.getLHS());
    auto rhs = recreateExpr(bin.getRHS());

    switch (bin.getKind()) {
    case AffineExprKind::Add:
      return internalAdd(lhs, rhs);
    case AffineExprKind::Mul:
      return sortSum(lhs) * sortSum(rhs);
    case AffineExprKind::Mod: {
      rhs = sortSum(rhs);
      SmallVector<AffineExpr> toMod;
      if (auto cst = dyn_cast<AffineConstantExpr>(rhs);
          cst && cst.getValue() > 0) {
        for (auto expr : getSumOperands(lhs)) {
          if (!expr.isMultipleOf(cst.getValue()))
            toMod.push_back(expr);
        }
      } else {
        toMod.push_back(sortSum(lhs));
      }
      llvm::sort(toMod, affineCmp);
      AffineExpr out = getAffineConstantExpr(0, expr.getContext());
      for (auto expr : toMod)
        out = out + expr;
      out = out % rhs;
      return out;
    }
    case AffineExprKind::FloorDiv: {
      rhs = sortSum(rhs);
      SmallVector<AffineExpr> toDivide;
      SmallVector<AffineExpr> alreadyDivided;
      if (auto cst = dyn_cast<AffineConstantExpr>(rhs);
          cst && cst.getValue() > 0) {
        for (auto expr : getSumOperands(lhs)) {
          if (expr.isMultipleOf(cst.getValue())) {
            alreadyDivided.push_back(expr.floorDiv(cst));
          } else if (auto cst2 = dyn_cast<AffineConstantExpr>(expr)) {
            if (cst2.getValue() > 0 && cst.getValue() > 0 &&
                cst2.getValue() > cst.getValue()) {
              toDivide.push_back(expr % rhs);
              alreadyDivided.push_back(expr.floorDiv(rhs));
            } else {
              toDivide.push_back(expr);
            }
          } else
            toDivide.push_back(expr);
        }
      } else {
        toDivide.push_back(sortSum(lhs));
      }
      llvm::sort(toDivide, affineCmp);
      AffineExpr out = getAffineConstantExpr(0, expr.getContext());
      for (auto expr : toDivide)
        out = out + expr;
      out = out.floorDiv(rhs);
      alreadyDivided.push_back(out);
      out = getAffineConstantExpr(0, expr.getContext());
      llvm::sort(alreadyDivided, affineCmp);
      for (auto expr : alreadyDivided)
        out = out + expr;
      return out;
    }
    default:
      return expr;
    }
  }
  return expr;
}

IntegerSet mlir::enzyme::recreateExpr(IntegerSet map) {
  SmallVector<AffineExpr> exprs;
  for (auto expr : map.getConstraints()) {
    auto expr2 = sortSum(recreateExpr(expr));
    exprs.push_back(expr2);
  }
  return IntegerSet::get(map.getNumDims(), map.getNumSymbols(), exprs,
                         map.getEqFlags());
}

AffineMap mlir::enzyme::recreateExpr(AffineMap map) {
  SmallVector<AffineExpr> exprs;
  for (auto expr : map.getResults()) {
    auto expr2 = sortSum(recreateExpr(expr));
    exprs.push_back(expr2);
  }
  return AffineMap::get(map.getNumDims(), map.getNumSymbols(), exprs,
                        map.getContext());
}

struct IslToAffineExprConverter {
  MLIRContext *mlirContext;
  unsigned symOffset;
  PosMapTy dimPosMap;
  PosMapTy symPosMap;
  // Set when an expression has no isl form or decodes to no map expression.
  bool incomplete = false;

  AffineExpr createOpBin(__isl_take isl_ast_expr *Expr) {
    AffineExpr LHS, RHS, Res;
    isl_ast_op_type OpType;
    assert(isl_ast_expr_get_type(Expr) == isl_ast_expr_op &&
           "isl ast expression not of type isl_ast_op");
    assert(isl_ast_expr_get_op_n_arg(Expr) == 2 &&
           "not a binary isl ast expression");

    OpType = isl_ast_expr_get_op_type(Expr);

    LHS = create(isl_ast_expr_get_op_arg(Expr, 0));
    RHS = create(isl_ast_expr_get_op_arg(Expr, 1));

    isl_ast_expr_free(Expr);

    if (!LHS || !RHS) {
      return nullptr;
    }

    if (OpType == isl_ast_op_sub) {
      RHS = -1 * RHS;
      OpType = isl_ast_op_add;
    }
    Res = nullptr;
    switch (OpType) {
    default:
    case isl_ast_op_sub:
      llvm_unreachable("This is no binary isl ast expression");
    case isl_ast_op_add:
      Res = internalAdd(LHS, RHS);
      break;
    case isl_ast_op_mul:
      Res = (LHS * RHS);
      /*
      if (auto bin = dyn_cast<AffineBinaryOpExpr>(LHS)) {
        if (bin.getKind() == AffineExprKind::FloorDiv && bin.getRHS() == RHS) {
          Res = bin.getLHS() - (bin.getLHS() % RHS);
        }
      }
      */
      break;
    case isl_ast_op_div:
    case isl_ast_op_pdiv_q: // Dividend is non-negative
    case isl_ast_op_fdiv_q: // Round towards -infty
      if (RHS.isSymbolicOrConstant())
        Res = LHS.floorDiv(RHS);
      break;
    case isl_ast_op_pdiv_r: // Dividend is non-negative
    case isl_ast_op_zdiv_r: // Result only compared against zero
      if (RHS.isSymbolicOrConstant())
        Res = LHS % RHS;
      break;
    }
    return Res;
  }

  AffineExpr createOpUnary(__isl_take isl_ast_expr *Expr) {
    assert(isl_ast_expr_get_op_type(Expr) == isl_ast_op_minus &&
           "Unsupported unary operation");

    AffineExpr V = create(isl_ast_expr_get_op_arg(Expr, 0));

    isl_ast_expr_free(Expr);
    return -V;
  }

  AffineExpr createOp(__isl_take isl_ast_expr *Expr) {
    assert(isl_ast_expr_get_type(Expr) == isl_ast_expr_op &&
           "Expression not of type isl_ast_expr_op");
    switch (isl_ast_expr_get_op_type(Expr)) {
    case isl_ast_op_error:
    case isl_ast_op_cond:
    case isl_ast_op_call:
    case isl_ast_op_member:
      break;
    case isl_ast_op_access:
      break;
    case isl_ast_op_max:
    case isl_ast_op_min:
      break;
    case isl_ast_op_add:
    case isl_ast_op_sub:
    case isl_ast_op_mul:
    case isl_ast_op_div:
    case isl_ast_op_fdiv_q: // Round towards -infty
    case isl_ast_op_pdiv_q: // Dividend is non-negative
    case isl_ast_op_pdiv_r: // Dividend is non-negative
    case isl_ast_op_zdiv_r: // Result only compared against zero
      return createOpBin(Expr);
    case isl_ast_op_minus:
      return createOpUnary(Expr);
    case isl_ast_op_select:
      break;
    case isl_ast_op_and:
    case isl_ast_op_or:
      break;
    case isl_ast_op_and_then:
    case isl_ast_op_or_else:
      break;
    case isl_ast_op_eq:
    case isl_ast_op_le:
    case isl_ast_op_lt:
    case isl_ast_op_ge:
    case isl_ast_op_gt:
      break;
    case isl_ast_op_address_of:
      break;
    }
    isl_ast_expr_free(Expr);
    return nullptr;
  }

  APInt APIntFromVal(__isl_take isl_val *Val) {
    uint64_t *Data;
    int NumChunks;
    const static int ChunkSize = sizeof(uint64_t);

    assert(isl_val_is_int(Val) && "Only integers can be converted to APInt");

    NumChunks = isl_val_n_abs_num_chunks(Val, ChunkSize);
    Data = (uint64_t *)malloc(NumChunks * ChunkSize);
    isl_val_get_abs_num_chunks(Val, ChunkSize, Data);
    int NumBits = CHAR_BIT * ChunkSize * NumChunks;
    APInt A(NumBits, ArrayRef<uint64_t>(Data, NumChunks));

    // As isl provides only an interface to obtain data that describes the
    // absolute value of an isl_val, A at this point always contains a positive
    // number. In case Val was originally negative, we expand the size of A by
    // one and negate the value (in two's complement representation). As a
    // result, the new value in A corresponds now with Val.
    if (isl_val_is_neg(Val)) {
      A = A.zext(A.getBitWidth() + 1);
      A = -A;
    }

    // isl may represent small numbers with more than the minimal number of
    // bits. We truncate the APInt to the minimal number of bits needed to
    // represent the signed value it contains, to ensure that the bitwidth is
    // always minimal.
    if (A.getSignificantBits() < A.getBitWidth())
      A = A.trunc(A.getSignificantBits());

    free(Data);
    isl_val_free(Val);
    return A;
  }

  AffineExpr createInt(__isl_take isl_ast_expr *Expr) {
    assert(isl_ast_expr_get_type(Expr) == isl_ast_expr_int &&
           "Expression not of type isl_ast_expr_int");
    isl_val *Val;
    APInt APValue;
    Val = isl_ast_expr_get_val(Expr);
    APValue = APIntFromVal(Val);

    AffineExpr V = getAffineConstantExpr(APValue.getSExtValue(), mlirContext);
    isl_ast_expr_free(Expr);
    return V;
  }

  AffineExpr createId(__isl_take isl_ast_expr *Expr) {
    assert(isl_ast_expr_get_type(Expr) == isl_ast_expr_id &&
           "Expression not of type isl_ast_expr_ident");

    isl_id *Id;
    AffineExpr V;

    Id = isl_ast_expr_get_id(Expr);

    unsigned id = (uintptr_t)isl_id_get_user(Id);
    id = id - 1;
    PosMapTy &posMap = id < symOffset ? dimPosMap : symPosMap;
    auto pos = posMap.find(id < symOffset ? id : id - symOffset);
    assert(pos != posMap.end() && "isl identifier outside the domain");
    if (id < symOffset)
      V = getAffineDimExpr(pos->second, mlirContext);
    else
      V = getAffineSymbolExpr(pos->second, mlirContext);

    isl_id_free(Id);
    isl_ast_expr_free(Expr);

    return V;
  }

  AffineExpr create(__isl_take isl_ast_expr *Expr) {
    switch (isl_ast_expr_get_type(Expr)) {
    case isl_ast_expr_error:
      break;
    case isl_ast_expr_op:
      return createOp(Expr);
    case isl_ast_expr_int:
      return createInt(Expr);
    case isl_ast_expr_id:
      return createId(Expr);
    }
    isl_ast_expr_free(Expr);
    return nullptr;
  }
};

namespace mlir {
AffineValueMap getAVM(Operation *op) {
  if (auto cop = dyn_cast<AffineLoadOp>(op))
    return AffineValueMap(cop.getMap(), cop.getMapOperands(), {});
  else if (auto cop = dyn_cast<AffineStoreOp>(op))
    return AffineValueMap(cop.getMap(), cop.getMapOperands(), {});
  else if (auto cop = dyn_cast<AffineVectorLoadOp>(op))
    return AffineValueMap(cop.getMap(), cop.getMapOperands(), {});
  else if (auto cop = dyn_cast<AffineVectorStoreOp>(op))
    return AffineValueMap(cop.getMap(), cop.getMapOperands(), {});
  llvm_unreachable("Called with non affine op");
}
} // namespace mlir

isl_set *IslAnalysis::getMemrefShape(MemRefType ty) {
  // TODO we can support params in some cases
  if (!ty.hasStaticShape())
    return nullptr;
  isl_space *space = isl_space_set_alloc(ctx, 0, ty.getRank());
  isl_multi_aff *ma =
      isl_multi_aff_identity_on_domain_space(isl_space_copy(space));
  isl_set *set = isl_set_universe(isl_space_copy(space));
  for (unsigned i = 0; i < ty.getRank(); i++) {
    isl_aff *dim = isl_multi_aff_get_at(ma, i);
    isl_aff *lb = isl_aff_val_on_domain_space(isl_space_copy(space),
                                              isl_val_int_from_si(ctx, 0));
    isl_aff *ub = isl_aff_val_on_domain_space(
        isl_space_copy(space), isl_val_int_from_si(ctx, ty.getDimSize(i)));

    set = isl_set_intersect(set, isl_aff_ge_set(isl_aff_copy(dim), lb));
    set = isl_set_intersect(set, isl_aff_lt_set(dim, ub));
  }
  isl_space_free(space);
  isl_multi_aff_free(ma);

  return set;
}

isl_map *IslAnalysis::getAccessMap(mlir::Operation *op) {
  auto exprs = getAffExprs(op);
  if (!exprs)
    return nullptr;
  if (exprs->size() == 0)
    return nullptr;
  isl_aff_list *list = isl_aff_list_alloc(ctx, exprs->size());
  isl_space *domain = isl_space_domain(isl_aff_get_space((*exprs)[0]));
  isl_space *range = isl_space_set_alloc(ctx, 0, exprs->size());
  isl_space *space = isl_space_map_from_domain_and_range(domain, range);
  for (auto aff : *exprs) {
#ifndef NDEBUG
    isl_space *affSpace = isl_aff_get_space(aff);
    assert(isl_space_dim(affSpace, isl_dim_param) == 0 &&
           "only no-parameter aff supported currently");
    isl_space_free(affSpace);
#endif
    list = isl_aff_list_add(list, aff);
  }
  isl_multi_aff *maff = isl_multi_aff_from_aff_list(space, list);
  return isl_map_from_multi_aff(maff);
}

std::optional<SmallVector<isl_aff *>>
IslAnalysis::getAffExprs(Operation *op, AffineValueMap avm) {
  LLVM_DEBUG(llvm::dbgs() << "Got domain\n");
  auto [domain, cst] = ::getDomain(ctx, op, true);
  if (!domain)
    return std::nullopt;
  LLVM_DEBUG(isl_set_dump(domain));
  LLVM_DEBUG(cst.dump());
  AffineMap map = avm.getAffineMap();

  LLVM_DEBUG(llvm::dbgs() << "Mapping dims:\n");
  PosMapTy dimPosMap;
  PosMapTy dimPosMapReverse;
  for (unsigned i = 0; i < cst.getNumDimVars(); i++) {
    Value cstVal = cst.getValue(i);
    LLVM_DEBUG(llvm::dbgs() << "cstVal " << cstVal << "\n");
    for (unsigned origDim = 0; origDim < map.getNumDims(); origDim++) {
      Value dim = avm.getOperand(origDim);
      LLVM_DEBUG(llvm::dbgs() << "dim " << dim << "\n");
      if (cstVal == dim) {
        LLVM_DEBUG(llvm::dbgs() << origDim << " <--> " << i << "\n");
        dimPosMap[origDim] = i;
        dimPosMapReverse[i] = origDim;
        break;
      }
    }
  }

  if (avm.getNumSymbols() != 0 || cst.getNumSymbolVars() != 0) {
    // TODO While the fact that all dims from the map _must_ appear in the cst,
    // this is not the case for symbols. We do not handle that case correctly
    // currently, thus we abort early.
    domain = isl_set_free(domain);
    return std::nullopt;
  }

  LLVM_DEBUG(llvm::dbgs() << "Mapping syms:\n");
  PosMapTy symPosMap;
  PosMapTy symPosMapReverse;
  for (unsigned i = 0; i < cst.getNumSymbolVars(); i++) {
    for (unsigned origSym = 0; origSym < map.getNumSymbols(); origSym++) {
      Value dim = avm.getOperand(origSym + map.getNumDims());
      if (cst.getValue(i + cst.getNumDimVars()) == dim) {
        LLVM_DEBUG(llvm::dbgs() << origSym << " <--> " << i << "\n");
        symPosMap[origSym] = i;
        symPosMapReverse[i] = origSym;
        break;
      }
    }
  }

  isl_space *space =
      isl_space_set_alloc(ctx, cst.getNumSymbolVars(), cst.getNumDimVars());
  for (unsigned i = 0; i < cst.getNumDimVars(); i++) {
    isl_id *id = isl_id_alloc(ctx, "dim", (void *)(size_t)(i + 1));
    space = isl_space_set_dim_id(space, isl_dim_set, i, id);
  }
  unsigned symOffset = cst.getNumDimVars();
  for (unsigned i = 0; i < cst.getNumSymbolVars(); i++) {
    isl_id *id = isl_id_alloc(ctx, "sym", (void *)(size_t)(symOffset + i + 1));
    space = isl_space_set_dim_id(space, isl_dim_set, i, id);
  }

  isl_local_space *ls = isl_local_space_from_space(isl_space_copy(space));
  space = isl_space_free(space);
  AffineExprToIslAffConverter m2i{dimPosMap, symPosMap, ls, ctx};
  SmallVector<isl_aff *> affVec;
  for (unsigned i = 0; i < map.getNumResults(); i++) {
    AffineExpr mlirExpr = map.getResult(i);
    LLVM_DEBUG(llvm::dbgs() << "Handling AffineExpr\n" << mlirExpr << "\n");
    LLVM_DEBUG(llvm::dbgs() << "Got aff\n");
    isl_aff *aff = m2i.getIslAff(mlirExpr);
    affVec.push_back(aff);
  }
  ls = isl_local_space_free(ls);
  domain = isl_set_free(domain);

  return affVec;
}

isl_set *IslAnalysis::getDomain(Operation *op) {
  auto [domain, cst] = ::getDomain(ctx, op);

  return domain;
}

std::tuple<isl_set *, FlatAffineValueConstraints>
IslAnalysis::getDomainAndValueConstraints(Operation *op) {
  return ::getDomain(ctx, op);
}

std::optional<SmallVector<isl_aff *>> IslAnalysis::getAffExprs(Operation *op) {
  return getAffExprs(op, getAVM(op));
}

IslAnalysis::IslAnalysis() {
  ctx = isl_ctx_alloc();
  [[maybe_unused]] isl_stat r =
      isl_options_set_ast_build_exploit_nested_bounds(ctx, 1);
  assert(r == isl_stat_ok);
}

IslAnalysis::~IslAnalysis() { isl_ctx_free(ctx); }

// Simplifies the results of `avm` against `domain`, the enclosing loop and
// branch constraints over the variables of `cst`. Map operands the domain does
// not know become unconstrained variables of it, so a map with its own symbol
// operands, or one nested in a loop with a symbolic bound, still folds against
// the bounds it is nested in. A simplified result may read a domain variable
// the map had no operand for (a domain equality between two loop ivs lets
// the gist express one through the other); such variables become new
// operands, so the returned value map may have more operands than `avm`.
std::optional<AffineValueMap>
handleAffineValueMap(IslAnalysis &islAnalysis, AffineValueMap avm,
                     isl_set *domain, FlatAffineValueConstraints cst) {
  isl_ctx *ctx = islAnalysis.getCtx();
  AffineMap map = avm.getAffineMap();
  LLVM_DEBUG(llvm::dbgs() << "Mapping dims:\n");
  PosMapTy dimPosMap;
  PosMapTy dimPosMapReverse;
  unsigned numDomainDims = cst.getNumDimVars();
  unsigned numDomainSymbols = cst.getNumSymbolVars();
  for (unsigned origDim = 0, numDims = map.getNumDims(); origDim < numDims;
       origDim++) {
    Value dim = avm.getOperand(origDim);
    unsigned pos;
    if (!cst.findVar(dim, &pos) || pos >= cst.getNumDimVars())
      pos = cst.appendDimVar(dim);
    LLVM_DEBUG(llvm::dbgs() << origDim << " <--> " << pos << "\n");
    dimPosMap[origDim] = pos;
    dimPosMapReverse[pos] = origDim;
  }

  bool changed = false;

  LLVM_DEBUG(llvm::dbgs() << "Mapping syms:\n");
  PosMapTy symPosMap;
  PosMapTy symPosMapReverse;
  for (unsigned origSym = 0, numSymbols = map.getNumSymbols();
       origSym < numSymbols; origSym++) {
    Value sym = avm.getOperand(origSym + map.getNumDims());
    unsigned pos;
    if (!cst.findVar(sym, &pos) || pos < cst.getNumDimVars() ||
        pos >= cst.getNumDimAndSymbolVars())
      pos = cst.appendSymbolVar(sym);
    pos -= cst.getNumDimVars();
    LLVM_DEBUG(llvm::dbgs() << origSym << " <--> " << pos << "\n");
    symPosMap[origSym] = pos;
    symPosMapReverse[pos] = origSym;
  }
  // Every other domain variable decodes to a position past the map's own,
  // backed by the value the domain associates with it; the ones a result
  // actually reads are appended as operands below.
  SmallVector<Value> extraDims, extraSymbols;
  for (unsigned pos = 0, e = cst.getNumDimVars(); pos < e; ++pos)
    if (!dimPosMapReverse.count(pos)) {
      dimPosMapReverse[pos] = map.getNumDims() + extraDims.size();
      extraDims.push_back(cst.getValue(pos));
    }
  for (unsigned pos = 0, e = cst.getNumSymbolVars(); pos < e; ++pos)
    if (!symPosMapReverse.count(pos)) {
      symPosMapReverse[pos] = map.getNumSymbols() + extraSymbols.size();
      extraSymbols.push_back(cst.getValue(cst.getNumDimVars() + pos));
    }

  isl_space *space =
      isl_space_set_alloc(ctx, cst.getNumSymbolVars(), cst.getNumDimVars());
  for (unsigned i = 0; i < cst.getNumDimVars(); i++) {
    isl_id *id = isl_id_alloc(ctx, "dim", (void *)(size_t)(i + 1));
    space = isl_space_set_dim_id(space, isl_dim_set, i, id);
  }
  // isl aligns the parameters of the expression and the domain by identifier
  // (name and user pointer together), and refuses to add parameters to a set
  // whose existing ones are unnamed.
  unsigned symOffset = cst.getNumDimVars();
  auto symbolId = [&](unsigned i) {
    return isl_id_alloc(ctx, "sym", (void *)(size_t)(symOffset + i + 1));
  };
  domain = isl_set_add_dims(domain, isl_dim_set,
                            cst.getNumDimVars() - numDomainDims);
  for (unsigned i = 0; i < numDomainSymbols; i++)
    domain = isl_set_set_dim_id(domain, isl_dim_param, i, symbolId(i));
  domain = isl_set_add_dims(domain, isl_dim_param,
                            cst.getNumSymbolVars() - numDomainSymbols);
  for (unsigned i = numDomainSymbols; i < cst.getNumSymbolVars(); i++)
    domain = isl_set_set_dim_id(domain, isl_dim_param, i, symbolId(i));
  for (unsigned i = 0; i < cst.getNumSymbolVars(); i++)
    space = isl_space_set_dim_id(space, isl_dim_param, i, symbolId(i));

  isl_ast_build *build =
      isl_ast_build_from_context(isl_set_universe(isl_space_copy(space)));
  isl_local_space *ls = isl_local_space_from_space(isl_space_copy(space));
  space = isl_space_free(space);
  AffineExprToIslAffConverter m2i{dimPosMap, symPosMap, ls, ctx};
  IslToAffineExprConverter i2m{map.getContext(), symOffset, dimPosMapReverse,
                               symPosMapReverse};
  SmallVector<AffineExpr> newExprs;
  for (unsigned i = 0; i < map.getNumResults(); i++) {
    AffineExpr mlirExpr = map.getResult(i);
    LLVM_DEBUG(llvm::dbgs() << "Handling AffineExpr\n" << mlirExpr << "\n");
    LLVM_DEBUG(llvm::dbgs() << "Got aff\n");
    isl_aff *aff = m2i.getIslAff(mlirExpr);
    if (!aff) {
      i2m.incomplete = true;
      newExprs.push_back(mlirExpr);
      continue;
    }
    LLVM_DEBUG(isl_aff_dump(aff));
    aff = isl_aff_gist(aff, isl_set_copy(domain));
    LLVM_DEBUG(llvm::dbgs() << "Gisted aff\n");
    LLVM_DEBUG(isl_aff_dump(aff));
    isl_ast_expr *expr = isl_ast_expr_from_aff(aff, build);
    LLVM_DEBUG(llvm::dbgs() << "ast expr\n");
    LLVM_DEBUG(isl_ast_expr_dump(expr));
    LLVM_DEBUG(llvm::dbgs() << "Back to AffineExpr\n");
    AffineExpr newMlirExpr = i2m.create(expr);
    LLVM_DEBUG(llvm::dbgs() << newMlirExpr << "\n");
    if (!newMlirExpr)
      i2m.incomplete = true;
    // isl writes the expression with its common factor outside, which the
    // affine simplifier of the other patterns multiplies back in: the
    // expression is written as they would, and is a change only if that
    // differs from the original, or the two would trade it forever.
    if (newMlirExpr)
      newMlirExpr = sortSum(mlir::enzyme::recreateExpr(
          simplifyAffineExpr(newMlirExpr, map.getNumDims() + extraDims.size(),
                             map.getNumSymbols() + extraSymbols.size())));
    newExprs.push_back(newMlirExpr);
    if (mlirExpr != newMlirExpr)
      changed = true;
  }
  ls = isl_local_space_free(ls);
  domain = isl_set_free(domain);
  build = isl_ast_build_free(build);

  if (!changed || i2m.incomplete)
    return std::nullopt;

  // Keep only the extra variables some result reads, numbered contiguously
  // after the map's own.
  SmallVector<Value> operands(avm.getOperands().take_front(map.getNumDims()));
  SmallVector<AffineExpr> dimReplacements, symbolReplacements;
  auto compact = [&](unsigned own, ArrayRef<Value> extra, bool isDim,
                     SmallVectorImpl<AffineExpr> &replacements) {
    llvm::SmallBitVector used(extra.size());
    for (AffineExpr expr : newExprs)
      expr.walk([&](AffineExpr e) {
        unsigned pos;
        if (auto d = dyn_cast<AffineDimExpr>(e); d && isDim)
          pos = d.getPosition();
        else if (auto sy = dyn_cast<AffineSymbolExpr>(e); sy && !isDim)
          pos = sy.getPosition();
        else
          return;
        if (pos >= own)
          used.set(pos - own);
      });
    for (unsigned i = 0; i < own; ++i)
      replacements.push_back(isDim ? getAffineDimExpr(i, map.getContext())
                                   : getAffineSymbolExpr(i, map.getContext()));
    unsigned next = own;
    for (unsigned i = 0; i < extra.size(); ++i) {
      if (used[i])
        operands.push_back(extra[i]);
      replacements.push_back(
          isDim ? getAffineDimExpr(used[i] ? next : 0, map.getContext())
                : getAffineSymbolExpr(used[i] ? next : 0, map.getContext()));
      next += used[i];
    }
    return next;
  };
  unsigned numDims =
      compact(map.getNumDims(), extraDims, true, dimReplacements);
  operands.append(avm.getOperands().begin() + map.getNumDims(),
                  avm.getOperands().end());
  unsigned numSymbols =
      compact(map.getNumSymbols(), extraSymbols, false, symbolReplacements);
  for (AffineExpr &expr : newExprs)
    expr = expr.replaceDimsAndSymbols(dimReplacements, symbolReplacements);

  AffineMap newMap =
      AffineMap::get(numDims, numSymbols, newExprs, map.getContext());
  newMap = mlir::enzyme::recreateExpr(newMap);

  if (map == newMap)
    return {};

  return AffineValueMap(newMap, operands);
}

template <typename T>
LogicalResult handleAffineAccessOp(IslAnalysis &islAnalysis, T access) {
  isl_ctx *ctx = islAnalysis.getCtx();
  LLVM_DEBUG(llvm::dbgs() << "Got domain\n");
  auto [domain, cst] = ::getDomain(ctx, access, true);
  if (!domain)
    return failure();
  LLVM_DEBUG(isl_set_dump(domain));
  LLVM_DEBUG(cst.dump());
  AffineMap map = access.getMap();
  AffineValueMap avm(map, access.getMapOperands(), {});

  auto simplified = handleAffineValueMap(islAnalysis, avm, domain, cst);
  if (!simplified)
    return failure();

  // The operands ahead of the indices (the memref, and the value of a store)
  // stay; the indices are the value map's operands.
  SmallVector<Value> operands(
      access->getOperands().drop_back(access.getMapOperands().size()));
  operands.append(simplified->getOperands().begin(),
                  simplified->getOperands().end());
  access->setOperands(operands);
  access.setMap(simplified->getAffineMap());
  return success();
}

// Simplifies the condition of `ifOp` against its domain and rebuilds its
// constraints in the pass's canonical form, which applies even where the domain
// is unavailable.
LogicalResult handleAffineIfOp(IslAnalysis &islAnalysis, AffineIfOp ifOp) {
  isl_ctx *ctx = islAnalysis.getCtx();
  IntegerSet set = ifOp.getCondition();
  IntegerSet newSet = set;
  SmallVector<Value> operands(ifOp.getOperands());
  LLVM_DEBUG(llvm::dbgs() << "Got domain\n");
  auto [domain, cst] = ::getDomain(ctx, ifOp, true);
  if (domain) {
    LLVM_DEBUG(isl_set_dump(domain));
    LLVM_DEBUG(cst.dump());
    auto csts = set.getConstraints();
    AffineMap map = AffineMap::get(set.getNumDims(), set.getNumSymbols(), csts,
                                   ifOp.getContext());
    AffineValueMap avm(map, ifOp.getOperands(), {});
    if (auto simplified = handleAffineValueMap(islAnalysis, avm, domain, cst)) {
      AffineMap newMap = simplified->getAffineMap();
      newSet = IntegerSet::get(newMap.getNumDims(), newMap.getNumSymbols(),
                               newMap.getResults(), set.getEqFlags());
      operands.assign(simplified->getOperands().begin(),
                      simplified->getOperands().end());
    }
  }
  newSet = mlir::enzyme::recreateExpr(newSet);
  if (newSet == set)
    return failure();
  ifOp.setConditional(newSet, operands);
  return success();
}

// The domain of the affine loop and conditional structure around an
// operation, for the folds below.
//
// A domain is the `getDomain` set above (the enclosing affine.for/parallel
// bounds and affine.if integer sets, conditions that do not convert dropped):
// one set dimension per induction variable, one parameter per symbol the
// bounds and conditions depend on. On top of that, every symbol is composed
// through the arithmetic defining it, as `pruneBoundMap` composes bound
// operands, and equated with the composition; the values composition stops at
// are further parameters. A queried value composes the same way, so
// `blockIdx + gridDim` compared against an extent whose bound shares
// `gridDim`'s base meets the bound on `blockIdx` in the same parameters.
//
// Built per query, as the access simplifications above build theirs: the
// patterns run under drivers with and without a listener.
namespace {
class LoopDomain {
public:
  // The domain of the operations in `op`'s block; false when no affine op
  // encloses the block (unless `allowEmptyEnclosing` is set, in which case an
  // unconstrained 0-dim universe is used) or its structure does not convert.
  LoopDomain(isl_ctx *ctx, Operation *op, bool allowEmptyEnclosing = false);
  ~LoopDomain() { isl_set_free(set); }
  LoopDomain(const LoopDomain &) = delete;
  LoopDomain &operator=(const LoopDomain &) = delete;
  explicit operator bool() const { return set != nullptr; }

  // The results of `map` on `operands` as expressions over the dimensions and
  // parameters of the domain, each operand composed through the arithmetic
  // defining it; a value composition stops at that is not an induction
  // variable or a known parameter becomes a new parameter. A value keyed in
  // `substitution` reads as the value it maps to. Fails when the composition
  // could not run to completion.
  FailureOr<SmallVector<AffineExpr>>
  compose(AffineMap map, ValueRange operands,
          const DenseMap<Value, Value> *substitution = nullptr);

  // `exprs` over the dimensions and parameters of the domain as isl functions.
  // Fails when some expression has no affine form (a modulo by a
  // non-constant). The caller frees the functions.
  FailureOr<SmallVector<isl_aff *>> getAffs(ArrayRef<AffineExpr> exprs);

  // `values` composed as `compose` describes, as isl functions.
  FailureOr<SmallVector<isl_aff *>>
  getAffs(ArrayRef<Value> values,
          const DenseMap<Value, Value> *substitution = nullptr) {
    SmallVector<AffineExpr> exprs;
    for (Value value : values) {
      FailureOr<AffineExpr> expr = compose(value, substitution);
      if (failed(expr))
        return failure();
      exprs.push_back(*expr);
    }
    return getAffs(exprs);
  }

  // Whether `other` has no point in the domain.
  bool emptyOnDomain(__isl_take isl_set *other) const {
    isl_set *inDomain = isl_set_intersect(isl_set_copy(set), other);
    bool empty = isl_set_is_empty(inDomain) == isl_bool_true;
    isl_set_free(inDomain);
    return empty;
  }

  // Whether `aff` is non-negative on every point of the domain.
  bool nonNegOnDomain(__isl_keep isl_aff *aff) const {
    isl_aff *zero = isl_aff_val_on_domain(isl_aff_get_domain_local_space(aff),
                                          isl_val_zero(ctx));
    return emptyOnDomain(isl_aff_lt_set(isl_aff_copy(aff), zero));
  }

  // Whether `aff` is strictly positive on every point of the domain.
  bool posOnDomain(__isl_keep isl_aff *aff) const {
    isl_aff *zero = isl_aff_val_on_domain(isl_aff_get_domain_local_space(aff),
                                          isl_val_zero(ctx));
    return emptyOnDomain(isl_aff_le_set(isl_aff_copy(aff), zero));
  }

  // Set dimensions are the induction variables, parameters the symbols and
  // the values compositions stopped at.
  isl_set *set = nullptr;

private:
  // `value` composed as `compose` describes.
  FailureOr<AffineExpr> compose(Value value,
                                const DenseMap<Value, Value> *substitution) {
    AffineMap map =
        AffineMap::get(0, 1, getAffineSymbolExpr(0, value.getContext()));
    FailureOr<SmallVector<AffineExpr>> exprs =
        compose(map, value, substitution);
    if (failed(exprs))
      return failure();
    return (*exprs)[0];
  }

  // Collects into `opaqueValues` any `divsi`/`remsi`/`divui`/`remui`/`shrui`/
  // `extui`/`index_castui` or lowered-div `select` reachable from `value`
  // whose operands are not proven to agree with Euclidean `floordiv`/`mod` or
  // value-preserving cast semantics on this domain. Opaque values stay as
  // unconstrained leaf parameters instead of failing composition outright.
  void collectOpaqueValues(Value value,
                           const DenseMap<Value, Value> *substitution,
                           DenseSet<Value> &visited,
                           DenseSet<Value> &opaqueValues);

  bool valueHasValidSign(Value value,
                         const DenseMap<Value, Value> *substitution,
                         const DenseSet<Value> &opaqueValues, bool strict);

  FailureOr<SmallVector<AffineExpr>>
  composeWithOpaque(AffineMap map, ValueRange operands,
                    const DenseMap<Value, Value> *substitution,
                    const DenseSet<Value> &opaqueValues);

  isl_ctx *ctx;
  // Induction variable to set dimension.
  DenseMap<Value, unsigned> dimPos;
  // Symbol or leaf value to parameter.
  DenseMap<Value, unsigned> paramPos;
  // The affine scope compositions stay within.
  Region *scope = nullptr;
};

LoopDomain::LoopDomain(isl_ctx *ctx, Operation *op, bool allowEmptyEnclosing)
    : ctx(ctx) {
  SmallVector<Operation *> enclosing;
  affine::getEnclosingAffineOps(*op, &enclosing);
  scope = getLocalAffineScope(op);
  if (!scope)
    return;
  if (enclosing.empty()) {
    if (!allowEmptyEnclosing)
      return;
    set = isl_set_universe(isl_space_set_alloc(ctx, 0, 0));
    return;
  }
  auto [domain, cst] = ::getDomain(ctx, op, /*overApproximationAllowed=*/true);
  if (!domain)
    return;
  set = domain;

  unsigned numDims = cst.getNumDimVars();
  for (unsigned pos : llvm::seq(numDims))
    dimPos[cst.getValue(pos)] = pos;
  for (auto [pos, symbol] :
       llvm::enumerate(cst.getMaybeValues(presburger::VarKind::Symbol)))
    if (symbol)
      paramPos[*symbol] = pos;

  // Tie each symbol to what it composes to. A symbol composition stops at, or
  // fails on, is its own parameter and gets no tie. Compose everything before
  // converting: compositions add parameters, and the conversion works in the
  // final space.
  SmallVector<std::pair<Value, unsigned>> symbols(paramPos.begin(),
                                                  paramPos.end());
  SmallVector<std::pair<unsigned, AffineExpr>> symbolExprs;
  for (auto [symbol, pos] : symbols)
    if (FailureOr<AffineExpr> expr = compose(symbol, /*substitution=*/nullptr);
        succeeded(expr))
      symbolExprs.emplace_back(pos, *expr);
  isl_local_space *localSpace =
      isl_local_space_from_space(isl_set_get_space(set));
  llvm::scope_exit freeLocalSpace([&] { isl_local_space_free(localSpace); });
  AffineExprToIslAffConverter converter{{}, {}, localSpace, ctx};
  for (unsigned pos : llvm::seq(numDims))
    converter.dimPosMap[pos] = pos;
  for (unsigned pos : llvm::seq(isl_set_dim(set, isl_dim_param)))
    converter.symPosMap[pos] = pos;
  for (auto [pos, expr] : symbolExprs) {
    if (expr == getAffineSymbolExpr(pos, expr.getContext()))
      continue;
    isl_aff *composedAff = converter.getIslAff(expr);
    if (!composedAff)
      continue;
    isl_aff *symbolAff = isl_aff_var_on_domain(isl_local_space_copy(localSpace),
                                               isl_dim_param, pos);
    set = isl_set_intersect(set, isl_aff_eq_set(symbolAff, composedAff));
  }
}

bool LoopDomain::valueHasValidSign(Value value,
                                   const DenseMap<Value, Value> *substitution,
                                   const DenseSet<Value> &opaqueValues,
                                   bool strict) {
  AffineMap map =
      AffineMap::get(0, 1, getAffineSymbolExpr(0, value.getContext()));
  FailureOr<SmallVector<AffineExpr>> exprs =
      composeWithOpaque(map, value, substitution, opaqueValues);
  if (failed(exprs))
    return false;
  FailureOr<SmallVector<isl_aff *>> affs = getAffs(*exprs);
  if (failed(affs))
    return false;
  bool ok = strict ? posOnDomain((*affs)[0]) : nonNegOnDomain((*affs)[0]);
  isl_aff_free((*affs)[0]);
  return ok;
}

void LoopDomain::collectOpaqueValues(Value value,
                                     const DenseMap<Value, Value> *substitution,
                                     DenseSet<Value> &visited,
                                     DenseSet<Value> &opaqueValues) {
  if (!visited.insert(value).second)
    return;
  if (substitution && substitution->contains(value)) {
    collectOpaqueValues(substitution->lookup(value), substitution, visited,
                        opaqueValues);
    return;
  }
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return;
  if (isa<arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp>(
          defOp)) {
    collectOpaqueValues(defOp->getOperand(0), substitution, visited,
                        opaqueValues);
    collectOpaqueValues(defOp->getOperand(1), substitution, visited,
                        opaqueValues);
    if (!valueHasValidSign(defOp->getOperand(0), substitution, opaqueValues,
                           /*strict=*/false) ||
        !valueHasValidSign(defOp->getOperand(1), substitution, opaqueValues,
                           /*strict=*/true))
      opaqueValues.insert(value);
    return;
  }
  if (isa<arith::ShRUIOp>(defOp)) {
    APInt amt;
    if (matchPattern(defOp->getOperand(1), m_ConstantInt(&amt)) &&
        amt.ult(63)) {
      collectOpaqueValues(defOp->getOperand(0), substitution, visited,
                          opaqueValues);
      if (!valueHasValidSign(defOp->getOperand(0), substitution, opaqueValues,
                             /*strict=*/false))
        opaqueValues.insert(value);
    }
    return;
  }
  if (isa<arith::ExtUIOp, arith::IndexCastUIOp>(defOp)) {
    Value in = defOp->getOperand(0);
    if (in.getType().isInteger(1)) {
      opaqueValues.insert(value);
      return;
    }
    collectOpaqueValues(in, substitution, visited, opaqueValues);
    if (!valueHasValidSign(in, substitution, opaqueValues, /*strict=*/false))
      opaqueValues.insert(value);
    return;
  }
  if (isa<arith::SelectOp>(defOp)) {
    Value lhs, rhs;
    if (matchLoweredDivSelect(value, lhs, rhs)) {
      collectOpaqueValues(lhs, substitution, visited, opaqueValues);
      collectOpaqueValues(rhs, substitution, visited, opaqueValues);
      if (!valueHasValidSign(rhs, substitution, opaqueValues, /*strict=*/true))
        opaqueValues.insert(value);
    }
    return;
  }
  if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::AddIOp, arith::SubIOp,
          arith::MulIOp, arith::OrIOp, arith::ShLIOp, affine::AffineApplyOp>(
          defOp)) {
    for (Value operand : defOp->getOperands())
      collectOpaqueValues(operand, substitution, visited, opaqueValues);
  }
}

FailureOr<SmallVector<AffineExpr>>
LoopDomain::compose(AffineMap map, ValueRange operands,
                    const DenseMap<Value, Value> *substitution) {
  DenseSet<Value> visited;
  DenseSet<Value> opaqueValues;
  for (Value operand : operands)
    collectOpaqueValues(operand, substitution, visited, opaqueValues);
  return composeWithOpaque(map, operands, substitution, opaqueValues);
}

FailureOr<SmallVector<AffineExpr>>
LoopDomain::composeWithOpaque(AffineMap map, ValueRange operands,
                              const DenseMap<Value, Value> *substitution,
                              const DenseSet<Value> &opaqueValues) {
  MLIRContext *mlirCtx = map.getContext();
  SmallVector<Value> composedOperands(operands);
  // Without a rewriter the composition stops at an operand it would have to
  // hoist (see composeAffineMapAndOperands).
  if (!fully2ComposeAffineMapAndOperands(
          &map, &composedOperands, scope, /*throughSymbols=*/true,
          opaqueValues.empty() ? nullptr : &opaqueValues))
    return failure();
  SmallVector<AffineExpr> dimReplacements, symbolReplacements;
  for (auto [index, operand] : llvm::enumerate(composedOperands)) {
    AffineExpr replacement;
    auto dim = dimPos.find(operand);
    if (dim != dimPos.end()) {
      replacement = getAffineDimExpr(dim->second, mlirCtx);
    } else if (substitution && substitution->contains(operand)) {
      AffineMap idMap =
          AffineMap::get(0, 1, getAffineSymbolExpr(0, operand.getContext()));
      FailureOr<SmallVector<AffineExpr>> composed = composeWithOpaque(
          idMap, substitution->lookup(operand), substitution, opaqueValues);
      if (failed(composed))
        return failure();
      replacement = (*composed)[0];
    } else {
      auto param = paramPos.find(operand);
      if (param == paramPos.end()) {
        unsigned pos = isl_set_dim(set, isl_dim_param);
        set = isl_set_add_dims(set, isl_dim_param, 1);
        param = paramPos.try_emplace(operand, pos).first;
      }
      replacement = getAffineSymbolExpr(param->second, mlirCtx);
    }
    (index < map.getNumDims() ? dimReplacements : symbolReplacements)
        .push_back(replacement);
  }
  SmallVector<AffineExpr> exprs;
  for (AffineExpr result : map.getResults())
    exprs.push_back(
        result.replaceDimsAndSymbols(dimReplacements, symbolReplacements));
  return exprs;
}

FailureOr<SmallVector<isl_aff *>>
LoopDomain::getAffs(ArrayRef<AffineExpr> exprs) {
  isl_local_space *localSpace =
      isl_local_space_from_space(isl_set_get_space(set));
  llvm::scope_exit freeLocalSpace([&] { isl_local_space_free(localSpace); });
  AffineExprToIslAffConverter converter{{}, {}, localSpace, ctx};
  for (unsigned pos : llvm::seq(isl_set_dim(set, isl_dim_set)))
    converter.dimPosMap[pos] = pos;
  for (unsigned pos : llvm::seq(isl_set_dim(set, isl_dim_param)))
    converter.symPosMap[pos] = pos;
  SmallVector<isl_aff *> affs;
  for (AffineExpr expr : exprs)
    affs.push_back(converter.getIslAff(expr));
  if (llvm::is_contained(affs, nullptr)) {
    for (isl_aff *aff : affs)
      isl_aff_free(aff);
    return failure();
  }
  return affs;
}

// Drop bound expressions another expression makes redundant: an upper bound
// min(a, b) where b >= a whenever the loop has at least one iteration under
// a is min(a), and a lower bound max is its dual. Bound operands are composed
// through `LoopDomain` so div/rem/shift/unsigned-cast ops are only expanded
// when their operand signs are proven on the active bound domain.
static std::optional<std::pair<AffineMap, SmallVector<int32_t>>>
pruneBoundMap(LoopDomain &domain, AffineMap map, ValueRange operands,
              ArrayRef<int32_t> groups, AffineMap otherMap,
              ValueRange otherOperands, ArrayRef<int32_t> otherGroups,
              bool isUpper) {
  auto composedMap = domain.compose(map, operands);
  if (failed(composedMap))
    return std::nullopt;
  auto composedOther = domain.compose(otherMap, otherOperands);

  SmallVector<AffineExpr> keptExprs;
  SmallVector<int32_t> keptGroups;
  bool changed = false;
  unsigned start = 0;
  unsigned otherStart = 0;
  for (unsigned g = 0; g < groups.size(); ++g) {
    unsigned size = groups[g];
    unsigned otherSize = otherGroups[g];
    ArrayRef<AffineExpr> origGroup = map.getResults().slice(start, size);
    ArrayRef<AffineExpr> compGroup =
        ArrayRef<AffineExpr>(*composedMap).slice(start, size);
    start += size;
    unsigned curOtherStart = otherStart;
    otherStart += otherSize;

    if (size <= 1) {
      for (AffineExpr expr : origGroup)
        keptExprs.push_back(expr);
      keptGroups.push_back(size);
      continue;
    }

    SmallVector<bool> kept(size, true);
    for (unsigned j = 0; j < size; ++j) {
      for (unsigned i = 0; i < size; ++i) {
        if (i == j || !kept[i])
          continue;
        bool redundant = false;
        auto baseAffs = domain.getAffs({compGroup[i], compGroup[j]});
        if (succeeded(baseAffs)) {
          isl_set *fails = isUpper
                               ? isl_aff_lt_set(isl_aff_copy((*baseAffs)[1]),
                                                isl_aff_copy((*baseAffs)[0]))
                               : isl_aff_gt_set(isl_aff_copy((*baseAffs)[1]),
                                                isl_aff_copy((*baseAffs)[0]));
          redundant = domain.emptyOnDomain(fails);
          isl_aff_free((*baseAffs)[0]);
          isl_aff_free((*baseAffs)[1]);
        }
        // Dropping `origGroup[j]` in favor of `origGroup[i]` only affects
        // points where the loop executes under `origGroup[i]`, i.e. where
        // every opposite-side bound is strictly ordered against `compGroup[i]`.
        // Re-composing `origGroup[j]` under that active subdomain allows
        // proving non-negativity of div/rem operands (e.g. `(n + 255) / 256`
        // under `0 < n`).
        if (!redundant && succeeded(composedOther) && otherSize > 0) {
          ArrayRef<AffineExpr> otherGroup =
              ArrayRef<AffineExpr>(*composedOther)
                  .slice(curOtherStart, otherSize);
          auto affI = domain.getAffs({compGroup[i]});
          if (succeeded(affI)) {
            isl_set *savedSet = isl_set_copy(domain.set);
            unsigned savedParams = isl_set_dim(savedSet, isl_dim_param);
            bool narrowed = false;
            for (AffineExpr otherExpr : otherGroup) {
              auto otherAff = domain.getAffs({otherExpr});
              if (failed(otherAff))
                continue;
              isl_set *active =
                  isUpper ? isl_aff_lt_set(isl_aff_copy((*otherAff)[0]),
                                           isl_aff_copy((*affI)[0]))
                          : isl_aff_lt_set(isl_aff_copy((*affI)[0]),
                                           isl_aff_copy((*otherAff)[0]));
              domain.set = isl_set_intersect(domain.set, active);
              isl_aff_free((*otherAff)[0]);
              narrowed = true;
            }
            isl_aff_free((*affI)[0]);
            if (narrowed) {
              AffineMap singleJ = AffineMap::get(
                  map.getNumDims(), map.getNumSymbols(), origGroup[j]);
              auto recompJ = domain.compose(singleJ, operands);
              if (succeeded(recompJ)) {
                auto pairAffs = domain.getAffs({compGroup[i], (*recompJ)[0]});
                if (succeeded(pairAffs)) {
                  isl_set *fails =
                      isUpper ? isl_aff_lt_set(isl_aff_copy((*pairAffs)[1]),
                                               isl_aff_copy((*pairAffs)[0]))
                              : isl_aff_gt_set(isl_aff_copy((*pairAffs)[1]),
                                               isl_aff_copy((*pairAffs)[0]));
                  redundant = domain.emptyOnDomain(fails);
                  isl_aff_free((*pairAffs)[0]);
                  isl_aff_free((*pairAffs)[1]);
                }
              }
            }
            unsigned curParams = isl_set_dim(domain.set, isl_dim_param);
            if (curParams > savedParams)
              savedSet = isl_set_add_dims(savedSet, isl_dim_param,
                                          curParams - savedParams);
            isl_set_free(domain.set);
            domain.set = savedSet;
          }
        }
        if (redundant) {
          kept[j] = false;
          break;
        }
      }
    }
    unsigned keptCount = 0;
    for (unsigned j = 0; j < size; ++j) {
      if (!kept[j])
        continue;
      keptExprs.push_back(origGroup[j]);
      keptCount++;
    }
    keptGroups.push_back(keptCount);
    changed |= keptCount != size;
  }
  if (!changed)
    return std::nullopt;
  return std::make_pair(AffineMap::get(map.getNumDims(), map.getNumSymbols(),
                                       keptExprs, map.getContext()),
                        std::move(keptGroups));
}

LogicalResult pruneParallelBounds(IslAnalysis &islAnalysis,
                                  affine::AffineParallelOp op,
                                  RewriterBase &rewriter) {
  LoopDomain domain(islAnalysis.getCtx(), op, /*allowEmptyEnclosing=*/true);
  if (!domain)
    return failure();
  SmallVector<int32_t> lowerGroups(
      op.getLowerBoundsGroups().getValues<int32_t>());
  SmallVector<int32_t> upperGroups(
      op.getUpperBoundsGroups().getValues<int32_t>());
  auto lower = pruneBoundMap(
      domain, op.getLowerBoundsMap(), op.getLowerBoundsOperands(), lowerGroups,
      op.getUpperBoundsMap(), op.getUpperBoundsOperands(), upperGroups,
      /*isUpper=*/false);
  AffineMap activeLowerMap = lower ? lower->first : op.getLowerBoundsMap();
  ArrayRef<int32_t> activeLowerGroups =
      lower ? ArrayRef<int32_t>(lower->second) : ArrayRef<int32_t>(lowerGroups);
  auto upper =
      pruneBoundMap(domain, op.getUpperBoundsMap(), op.getUpperBoundsOperands(),
                    upperGroups, activeLowerMap, op.getLowerBoundsOperands(),
                    activeLowerGroups, /*isUpper=*/true);
  if (!lower && !upper)
    return failure();
  rewriter.modifyOpInPlace(op, [&] {
    if (lower) {
      op.setLowerBoundsMapAttr(AffineMapAttr::get(lower->first));
      op.setLowerBoundsGroupsAttr(rewriter.getI32TensorAttr(lower->second));
    }
    if (upper) {
      op.setUpperBoundsMapAttr(AffineMapAttr::get(upper->first));
      op.setUpperBoundsGroupsAttr(rewriter.getI32TensorAttr(upper->second));
    }
  });
  return success();
}

// The points where `lhs pred rhs` holds; isl compares integers, so an
// unsigned predicate fails.
FailureOr<isl_set *> comparisonSet(arith::CmpIPredicate pred,
                                   __isl_take isl_aff *lhs,
                                   __isl_take isl_aff *rhs) {
  using Pred = arith::CmpIPredicate;
  switch (pred) {
  case Pred::eq:
    return isl_aff_eq_set(lhs, rhs);
  case Pred::ne:
    return isl_aff_ne_set(lhs, rhs);
  case Pred::slt:
    return isl_aff_lt_set(lhs, rhs);
  case Pred::sle:
    return isl_aff_le_set(lhs, rhs);
  case Pred::sgt:
    return isl_aff_gt_set(lhs, rhs);
  case Pred::sge:
    return isl_aff_ge_set(lhs, rhs);
  case Pred::ult:
  case Pred::ule:
  case Pred::ugt:
  case Pred::uge:
    break;
  }
  isl_aff_free(lhs);
  isl_aff_free(rhs);
  return failure();
}

// Collapse a min/max whose order the enclosing loop bounds already decide
// (maxsi(tid + 2, 2) under tid >= 0), so a loop bound built from it is
// affine and the loop raises.
template <typename MinMaxOp>
struct FoldMinMaxUsingLoopBounds : public OpRewritePattern<MinMaxOp> {
  IslAnalysis &islAnalysis;
  FoldMinMaxUsingLoopBounds(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<MinMaxOp>(&context), islAnalysis(islAnalysis) {}

  LogicalResult matchAndRewrite(MinMaxOp op,
                                PatternRewriter &rewriter) const override {
    bool isMax = std::is_same_v<MinMaxOp, arith::MaxSIOp> ||
                 std::is_same_v<MinMaxOp, arith::MaxUIOp>;
    bool isUnsigned = std::is_same_v<MinMaxOp, arith::MaxUIOp> ||
                      std::is_same_v<MinMaxOp, arith::MinUIOp>;
    Value lhs = op.getLhs(), rhs = op.getRhs();
    LoopDomain domain(islAnalysis.getCtx(), op);
    if (!domain)
      return failure();
    FailureOr<SmallVector<isl_aff *>> affs = domain.getAffs({lhs, rhs});
    if (failed(affs))
      return failure();
    isl_aff *lhsAff = (*affs)[0], *rhsAff = (*affs)[1];
    llvm::scope_exit freeAffs([&] {
      isl_aff_free(lhsAff);
      isl_aff_free(rhsAff);
    });
    if (isUnsigned &&
        !(domain.nonNegOnDomain(lhsAff) && domain.nonNegOnDomain(rhsAff)))
      return failure();
    bool lhsGeRhs = domain.emptyOnDomain(
        isl_aff_lt_set(isl_aff_copy(lhsAff), isl_aff_copy(rhsAff)));
    bool rhsGeLhs =
        !lhsGeRhs && domain.emptyOnDomain(isl_aff_lt_set(isl_aff_copy(rhsAff),
                                                         isl_aff_copy(lhsAff)));
    if (!lhsGeRhs && !rhsGeLhs)
      return failure();
    rewriter.replaceOp(op, (lhsGeRhs == isMax) ? lhs : rhs);
    return success();
  }
};

// The value `lhs pred rhs` has on every point of `domain`, the operands read
// through `substitution`; fails when the domain does not decide it. Values are
// mathematical integers (no wraparound); an unsigned predicate is only decided
// when both sides are provably non-negative on the domain.
FailureOr<bool>
decideOnDomain(LoopDomain &domain, arith::CmpIPredicate pred, Value lhs,
               Value rhs,
               const DenseMap<Value, Value> *substitution = nullptr) {
  FailureOr<SmallVector<isl_aff *>> affs =
      domain.getAffs({lhs, rhs}, substitution);
  if (failed(affs))
    return failure();
  isl_aff *lhsAff = (*affs)[0], *rhsAff = (*affs)[1];
  llvm::scope_exit freeAffs([&] {
    isl_aff_free(lhsAff);
    isl_aff_free(rhsAff);
  });
  if (mlir::enzyme::isUnsignedPredicate(pred)) {
    if (!(domain.nonNegOnDomain(lhsAff) && domain.nonNegOnDomain(rhsAff)))
      return failure();
    pred = mlir::enzyme::signedPredicate(pred);
  }

  FailureOr<isl_set *> fails = comparisonSet(
      arith::invertPredicate(pred), isl_aff_copy(lhsAff), isl_aff_copy(rhsAff));
  FailureOr<isl_set *> holds =
      comparisonSet(pred, isl_aff_copy(lhsAff), isl_aff_copy(rhsAff));
  if (failed(fails) || failed(holds)) {
    if (succeeded(fails))
      isl_set_free(*fails);
    if (succeeded(holds))
      isl_set_free(*holds);
    return failure();
  }
  if (domain.emptyOnDomain(*fails)) {
    isl_set_free(*holds);
    return true;
  }
  if (domain.emptyOnDomain(*holds))
    return false;
  return failure();
}

// The bounds of a for loop as expressions over `domain`: the loop runs while
// every lower bound is below every upper bound, stepping by `step`.
LogicalResult loopBounds(LoopDomain &domain, scf::ForOp forOp,
                         SmallVectorImpl<AffineExpr> &lbs,
                         SmallVectorImpl<AffineExpr> &ubs, AffineExpr &step) {
  AffineMap identity =
      AffineMap::get(0, 1, getAffineSymbolExpr(0, forOp.getContext()));
  FailureOr<SmallVector<AffineExpr>> lb =
      domain.compose(identity, forOp.getLowerBound());
  FailureOr<SmallVector<AffineExpr>> ub =
      domain.compose(identity, forOp.getUpperBound());
  FailureOr<SmallVector<AffineExpr>> st =
      domain.compose(identity, forOp.getStep());
  if (failed(lb) || failed(ub) || failed(st))
    return failure();
  lbs = *lb;
  ubs = *ub;
  step = (*st)[0];
  return success();
}
LogicalResult loopBounds(LoopDomain &domain, AffineForOp forOp,
                         SmallVectorImpl<AffineExpr> &lbs,
                         SmallVectorImpl<AffineExpr> &ubs, AffineExpr &step) {
  FailureOr<SmallVector<AffineExpr>> lb =
      domain.compose(forOp.getLowerBoundMap(), forOp.getLowerBoundOperands());
  FailureOr<SmallVector<AffineExpr>> ub =
      domain.compose(forOp.getUpperBoundMap(), forOp.getUpperBoundOperands());
  if (failed(lb) || failed(ub))
    return failure();
  lbs = *lb;
  ubs = *ub;
  step = getAffineConstantExpr(forOp.getStepAsInt(), forOp.getContext());
  return success();
}

// The value the induction variable takes on the loop's only trip.
Value firstIterationValue(RewriterBase &rewriter, scf::ForOp forOp) {
  return forOp.getLowerBound();
}
Value firstIterationValue(RewriterBase &rewriter, AffineForOp forOp) {
  AffineMap lbMap = forOp.getLowerBoundMap();
  ValueRange operands = forOp.getLowerBoundOperands();
  if (lbMap.getNumResults() != 1)
    return AffineMaxOp::create(rewriter, forOp.getLoc(), lbMap, operands);
  if (auto dim = dyn_cast<AffineDimExpr>(lbMap.getResult(0)))
    return operands[dim.getPosition()];
  if (auto symbol = dyn_cast<AffineSymbolExpr>(lbMap.getResult(0)))
    return operands[lbMap.getNumDims() + symbol.getPosition()];
  return AffineApplyOp::create(rewriter, forOp.getLoc(), lbMap, operands);
}

// A for loop whose bounds prove exactly one trip for every point of the
// enclosing loop nest inlines its body at the lower bound (a strided-copy
// remainder loop whose extent the propagated block size made constant);
// a provably zero-trip loop folds to its inits. Applies to scf.for and to
// the affine.for it raises to.
template <typename ForOp>
struct UnrollDecidedFor : public OpRewritePattern<ForOp> {
  IslAnalysis &islAnalysis;
  UnrollDecidedFor(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<ForOp>(&context), islAnalysis(islAnalysis) {}

  LogicalResult matchAndRewrite(ForOp forOp,
                                PatternRewriter &rewriter) const override {
    LoopDomain domain(islAnalysis.getCtx(), forOp);
    if (!domain)
      return failure();
    SmallVector<AffineExpr> lbs, ubs;
    AffineExpr step;
    if (failed(loopBounds(domain, forOp, lbs, ubs, step)))
      return failure();
    SmallVector<AffineExpr> exprs(lbs);
    llvm::append_range(exprs, ubs);
    exprs.push_back(step);
    FailureOr<SmallVector<isl_aff *>> affs = domain.getAffs(exprs);
    if (failed(affs))
      return failure();
    llvm::scope_exit freeAffs([&] {
      for (isl_aff *aff : *affs)
        isl_aff_free(aff);
    });
    ArrayRef<isl_aff *> lbAffs(*affs), ubAffs(*affs);
    lbAffs = lbAffs.take_front(lbs.size());
    ubAffs = ubAffs.slice(lbs.size(), ubs.size());
    isl_aff *stepAff = affs->back();

    isl_aff *zero =
        isl_aff_val_on_domain(isl_aff_get_domain_local_space(stepAff),
                              isl_val_zero(isl_aff_get_ctx(stepAff)));
    bool stepPositive =
        domain.emptyOnDomain(isl_aff_le_set(isl_aff_copy(stepAff), zero));
    if (!stepPositive)
      return failure();
    // The points where the loop runs, and where it takes a second trip.
    isl_set *runs = isl_set_universe(isl_set_get_space(domain.set));
    isl_set *runsTwice = isl_set_copy(runs);
    bool alwaysRuns = true;
    for (isl_aff *lbAff : lbAffs) {
      for (isl_aff *ubAff : ubAffs) {
        runs = isl_set_intersect(
            runs, isl_aff_lt_set(isl_aff_copy(lbAff), isl_aff_copy(ubAff)));
        runsTwice = isl_set_intersect(
            runsTwice, isl_aff_lt_set(isl_aff_add(isl_aff_copy(lbAff),
                                                  isl_aff_copy(stepAff)),
                                      isl_aff_copy(ubAff)));
        alwaysRuns &= domain.emptyOnDomain(
            isl_aff_ge_set(isl_aff_copy(lbAff), isl_aff_copy(ubAff)));
      }
    }
    bool neverRuns = domain.emptyOnDomain(runs);
    bool hasSecondTrip = !domain.emptyOnDomain(runsTwice);
    if (neverRuns) {
      rewriter.replaceOp(forOp, forOp.getInits());
      return success();
    }
    if (!alwaysRuns || hasSecondTrip)
      return failure();

    Block *body = forOp.getBody();
    Operation *yield = body->getTerminator();
    rewriter.setInsertionPoint(forOp);
    SmallVector<Value> argReplacements{firstIterationValue(rewriter, forOp)};
    llvm::append_range(argReplacements, forOp.getInits());
    SmallVector<Value> results;
    for (Value result : yield->getOperands()) {
      auto arg = dyn_cast<BlockArgument>(result);
      if (arg && arg.getOwner() == body)
        result = argReplacements[arg.getArgNumber()];
      results.push_back(result);
    }
    rewriter.eraseOp(yield);
    rewriter.inlineBlockBefore(body, forOp, argReplacements);
    rewriter.replaceOp(forOp, results);
    return success();
  }
};

// Fold an integer comparison to a constant when the enclosing affine loop
// bounds already decide it — e.g. a peeled grid-stride residual's guard
// (blockIdx + gridDim compared against an extent sharing gridDim's base) or
// a thread-id test under a constant-extent axis.
struct FoldCmpUsingLoopBounds : public OpRewritePattern<arith::CmpIOp> {
  IslAnalysis &islAnalysis;
  FoldCmpUsingLoopBounds(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<arith::CmpIOp>(&context), islAnalysis(islAnalysis) {}

  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    LoopDomain domain(islAnalysis.getCtx(), cmp);
    if (!domain)
      return failure();
    FailureOr<bool> decided =
        decideOnDomain(domain, cmp.getPredicate(), cmp.getLhs(), cmp.getRhs());
    if (failed(decided))
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        cmp, rewriter.getBoolAttr(*decided));
    return success();
  }
};

// An scf.while's condition is evaluated first with the inits as the before
// arguments, and only evaluated again if it held. So when the enclosing loop
// bounds show it false on the inits it is false whenever evaluated, and the
// while is one execution of its before region (InlineNeverLoopingWhile). This
// is how a rotated do-while remainder loop that the propagated block size
// made single-shot disappears.
struct FoldNeverLoopingSCFWhileCondition
    : public OpRewritePattern<scf::WhileOp> {
  IslAnalysis &islAnalysis;
  FoldNeverLoopingSCFWhileCondition(MLIRContext &context,
                                    IslAnalysis &islAnalysis)
      : OpRewritePattern<scf::WhileOp>(&context), islAnalysis(islAnalysis) {}

  LogicalResult matchAndRewrite(scf::WhileOp whileOp,
                                PatternRewriter &rewriter) const override {
    scf::ConditionOp condOp = whileOp.getConditionOp();
    auto cmp = condOp.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return failure();
    LoopDomain domain(islAnalysis.getCtx(), whileOp);
    if (!domain)
      return failure();
    DenseMap<Value, Value> initOfArg;
    for (auto [arg, init] :
         llvm::zip(whileOp.getBeforeArguments(), whileOp.getInits()))
      initOfArg[arg] = init;
    FailureOr<bool> decided = decideOnDomain(
        domain, cmp.getPredicate(), cmp.getLhs(), cmp.getRhs(), &initOfArg);
    // Holding on the first evaluation says nothing about the next.
    if (failed(decided) || *decided)
      return failure();
    rewriter.setInsertionPoint(condOp);
    Value falseValue = arith::ConstantOp::create(rewriter, condOp.getLoc(),
                                                 rewriter.getBoolAttr(false));
    rewriter.modifyOpInPlace(
        condOp, [&] { condOp.getConditionMutable().assign(falseValue); });
    return success();
  }
};

// (a | b) `ult` 2^k holds exactly when every operand is under 2^k, and
// (a | b) `uge` 2^k when any operand is: bitwise-or sets a bit at or above
// position k exactly when some operand does, whatever the bit patterns. The or
// itself is not affine, but the loop bounds may decide an operand's own
// comparison: an operand decided under 2^k drops out of an `ult` and one
// decided at least 2^k drops out of a `uge`, while the opposite decision
// settles the whole comparison.
struct FoldOrCmpUsingLoopBounds : public OpRewritePattern<arith::CmpIOp> {
  IslAnalysis &islAnalysis;
  FoldOrCmpUsingLoopBounds(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<arith::CmpIOp>(&context), islAnalysis(islAnalysis) {}

  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    using Pred = arith::CmpIPredicate;
    Pred pred = cmp.getPredicate();
    if (pred != Pred::ult && pred != Pred::uge)
      return failure();
    APInt rhsCst;
    if (!matchPattern(cmp.getRhs(), m_ConstantInt(&rhsCst)) ||
        !rhsCst.isPowerOf2() || !cmp.getLhs().getDefiningOp<arith::OrIOp>())
      return failure();
    LoopDomain domain(islAnalysis.getCtx(), cmp);
    if (!domain)
      return failure();
    SmallVector<Value> leaves;
    SmallVector<Value> worklist{cmp.getLhs()};
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (auto orOp = value.getDefiningOp<arith::OrIOp>()) {
        worklist.push_back(orOp.getRhs());
        worklist.push_back(orOp.getLhs());
      } else {
        leaves.push_back(value);
      }
    }
    // Under `ult` an operand decided true contributes nothing; under `uge` an
    // operand decided false does.
    bool dropsWhen = pred == Pred::ult;
    SmallVector<Value> kept;
    for (Value leaf : leaves) {
      FailureOr<bool> decided =
          decideOnDomain(domain, pred, leaf, cmp.getRhs());
      if (failed(decided)) {
        kept.push_back(leaf);
        continue;
      }
      if (*decided != dropsWhen) {
        rewriter.replaceOpWithNewOp<arith::ConstantOp>(
            cmp, rewriter.getBoolAttr(*decided));
        return success();
      }
    }
    if (kept.size() == leaves.size())
      return failure();
    if (kept.empty()) {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(
          cmp, rewriter.getBoolAttr(dropsWhen));
      return success();
    }
    Value lhs = kept.front();
    for (Value leaf : llvm::drop_begin(kept))
      lhs = arith::OrIOp::create(rewriter, cmp.getLoc(), lhs, leaf);
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(cmp, pred, lhs, cmp.getRhs());
    return success();
  }
};

} // namespace

struct SimplifyAffineExprsPass
    : public enzyme::impl::SimplifyAffineExprsPassBase<
          SimplifyAffineExprsPass> {
  using SimplifyAffineExprsPassBase::SimplifyAffineExprsPassBase;
  void runOnOperation() override {
    IslAnalysis ia;

    Operation *op = getOperation();
    // Constants stay where they are.
    RewritePatternSet patterns(op->getContext());
    populateAffineExprSimplificationPatterns(ia, patterns);
    GreedyRewriteConfig config;
    config.enableConstantCSE(false);
    // The canonicalizer's default: no identical-block merging. Merging adds
    // successor operands for the values the blocks differed in, and e.g.
    // llvm.invoke cannot carry an index-typed successor operand.
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    if (failed(applyPatternsGreedily(op, std::move(patterns), config)))
      signalPassFailure();
  }
};

template <class T>
struct SimplifyAccessAffineExprs : public OpRewritePattern<T> {
  using OpRewritePattern<T>::OpRewritePattern;
  IslAnalysis &islAnalysis;
  SimplifyAccessAffineExprs(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<T>(&context), islAnalysis(islAnalysis) {}
  LogicalResult matchAndRewrite(T access,
                                PatternRewriter &rewriter) const override {
    return handleAffineAccessOp(islAnalysis, access);
  }
};

// Checks whether replacing an `affine.apply` with `vals` preserves how
// downstream affine ops can use it as a symbol or dim. Note that in MLIR
// `isValidSymbol(v, scope)` implies `isValidDim(v, scope)`, so
// `!wasValidSym && !wasDimOnly` means the original op was not a valid dim.
static bool preservesAffineSymbolRole(ArrayRef<Value> vals, Region *scope,
                                      bool wasValidSym, bool wasDimOnly) {
  if (wasValidSym) {
    for (Value v : vals)
      if (!affine::isValidSymbol(v, scope))
        return false;
    return true;
  }
  if (wasDimOnly)
    return true;
  bool allDims = true;
  bool anyNonSym = false;
  for (Value v : vals) {
    if (!affine::isValidDim(v, scope)) {
      allDims = false;
      break;
    }
    if (!affine::isValidSymbol(v, scope))
      anyNonSym = true;
  }
  return !(allDims && anyNonSym);
}

struct SimplifyApplyAffineExprs
    : public OpRewritePattern<affine::AffineApplyOp> {
  using OpRewritePattern<affine::AffineApplyOp>::OpRewritePattern;
  IslAnalysis &islAnalysis;
  SimplifyApplyAffineExprs(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<affine::AffineApplyOp>(&context),
        islAnalysis(islAnalysis) {}
  LogicalResult matchAndRewrite(affine::AffineApplyOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Operation *> enclosing;
    affine::getEnclosingAffineOps(*op, &enclosing);
    if (enclosing.empty())
      return failure();
    isl_ctx *ctx = islAnalysis.getCtx();
    auto [domain, cst] =
        ::getDomain(ctx, op, /*overApproximationAllowed=*/true);
    if (!domain)
      return failure();
    AffineMap inMap = op.getAffineMap();
    SmallVector<Value> inOperands(op.getMapOperands().begin(),
                                  op.getMapOperands().end());
    affine::canonicalizeMapAndOperands(&inMap, &inOperands);
    AffineValueMap avm(inMap, inOperands, {});
    auto simplified = handleAffineValueMap(islAnalysis, avm, domain, cst);
    if (!simplified)
      return failure();
    AffineMap newMap = simplified->getAffineMap();
    SmallVector<Value> newOperands(simplified->getOperands().begin(),
                                   simplified->getOperands().end());
    affine::canonicalizeMapAndOperands(&newMap, &newOperands);
    newMap = mlir::enzyme::recreateExpr(newMap);
    if (newMap.isSingleConstant()) {
      rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(
          op, newMap.getSingleConstantResult());
      return success();
    }

    // Do not rewrite when `isl_aff_gist` simplified nothing and only `sortSum`
    // reordered the original expression (which would swap operand order).
    AffineExpr origNormExpr =
        sortSum(mlir::enzyme::recreateExpr(simplifyAffineExpr(
            inMap.getResult(0), inMap.getNumDims(), inMap.getNumSymbols())));
    AffineMap origNormMap =
        AffineMap::get(inMap.getNumDims(), inMap.getNumSymbols(), origNormExpr,
                       op.getContext());
    SmallVector<Value> origNormOperands(inOperands.begin(), inOperands.end());
    affine::canonicalizeMapAndOperands(&origNormMap, &origNormOperands);
    origNormMap = mlir::enzyme::recreateExpr(origNormMap);
    if (newMap == origNormMap && llvm::equal(newOperands, origNormOperands))
      return failure();

    // Replacing `op` with a dim-only value breaks downstream affine users that
    // legally used `op` in a symbol position (either as a valid symbol or as a
    // non-dim value). Reject rewrites that turn a non-dim-only `affine.apply`
    // into a dim-only result, or demote a valid symbol to a non-symbol.
    Region *scope = affine::getAffineScope(op);
    bool wasValidSym = affine::isValidSymbol(op, scope);
    bool wasDimOnly = affine::isValidDim(op, scope) && !wasValidSym;

    AffineExpr res = newMap.getResult(0);
    if (auto dim = dyn_cast<AffineDimExpr>(res)) {
      Value repl = newOperands[dim.getPosition()];
      if (!preservesAffineSymbolRole(repl, scope, wasValidSym, wasDimOnly))
        return failure();
      rewriter.replaceOp(op, repl);
      return success();
    }
    if (auto sym = dyn_cast<AffineSymbolExpr>(res)) {
      Value repl = newOperands[newMap.getNumDims() + sym.getPosition()];
      if (!preservesAffineSymbolRole(repl, scope, wasValidSym, wasDimOnly))
        return failure();
      rewriter.replaceOp(op, repl);
      return success();
    }
    if (!preservesAffineSymbolRole(newOperands, scope, wasValidSym, wasDimOnly))
      return failure();
    if (newMap == op.getAffineMap() &&
        llvm::equal(newOperands, op.getMapOperands()))
      return failure();
    rewriter.replaceOpWithNewOp<affine::AffineApplyOp>(op, newMap, newOperands);
    return success();
  }
};

struct SimplifyIfAffineExprs : public OpRewritePattern<AffineIfOp> {
  using OpRewritePattern<AffineIfOp>::OpRewritePattern;
  IslAnalysis &islAnalysis;
  SimplifyIfAffineExprs(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<AffineIfOp>(&context), islAnalysis(islAnalysis) {}
  LogicalResult matchAndRewrite(AffineIfOp op,
                                PatternRewriter &rewriter) const override {
    return handleAffineIfOp(islAnalysis, op);
  }
};

struct PruneParallelBounds : public OpRewritePattern<AffineParallelOp> {
  using OpRewritePattern<AffineParallelOp>::OpRewritePattern;
  IslAnalysis &islAnalysis;
  PruneParallelBounds(MLIRContext &context, IslAnalysis &islAnalysis)
      : OpRewritePattern<AffineParallelOp>(&context), islAnalysis(islAnalysis) {
  }
  LogicalResult matchAndRewrite(AffineParallelOp op,
                                PatternRewriter &rewriter) const override {
    return pruneParallelBounds(islAnalysis, op, rewriter);
  }
};

void mlir::populateAffineExprSimplificationPatterns(
    IslAnalysis &islAnalysis, RewritePatternSet &patterns) {
  // clang-format off
  patterns.insert<
    SimplifyAccessAffineExprs<affine::AffineLoadOp>,
    SimplifyAccessAffineExprs<affine::AffineStoreOp>,
    SimplifyAccessAffineExprs<affine::AffineVectorLoadOp>,
    SimplifyAccessAffineExprs<affine::AffineVectorStoreOp>,
    SimplifyApplyAffineExprs,
    SimplifyIfAffineExprs,
    PruneParallelBounds,
    FoldCmpUsingLoopBounds,
    FoldOrCmpUsingLoopBounds,
    FoldMinMaxUsingLoopBounds<arith::MaxSIOp>,
    FoldMinMaxUsingLoopBounds<arith::MinSIOp>,
    FoldMinMaxUsingLoopBounds<arith::MaxUIOp>,
    FoldMinMaxUsingLoopBounds<arith::MinUIOp>,
    FoldNeverLoopingSCFWhileCondition,
    UnrollDecidedFor<scf::ForOp>,
    UnrollDecidedFor<AffineForOp>
  >(*patterns.getContext(), islAnalysis);
  // clang-format on
  mlir::enzyme::populateInlineNeverLoopingWhilePattern(patterns);
}
