//===- AffineToStableHLORaising.cpp - Raise affine loops to stablehlo -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass to raise affine loops functions to stablehlo.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/AffineUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeHLOUnroll.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <numeric>

#include "Interfaces/AutoDiffTypeInterface.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"

#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <isl/ctx.h>
#include <isl/ilp.h>
#include <isl/map.h>
#include <isl/set.h>
#include <isl/space.h>
#include <isl/val.h>
#include <limits>
#include <optional>

namespace mlir {

namespace enzyme {
#define GEN_PASS_DEF_AFFINETOSTABLEHLORAISING
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
#include <deque>
} // namespace enzyme
} // namespace mlir

#define DEBUG_TYPE "raise-affine-to-stablehlo"

using namespace mlir;
using namespace mlir::enzyme;

bool isXLACompatiblePrimitive(Type ty) {
  if (isa<FloatType>(ty))
    return true;
  if (isa<IntegerType>(ty))
    return true;
  if (isa<ComplexType>(ty))
    return true;
  return false;
}

Type makeIndexToI64(Type ty) {
  if (isa<IndexType>(ty))
    return IntegerType::get(ty.getContext(), 64);

  if (auto tenTy = dyn_cast<RankedTensorType>(ty))
    return RankedTensorType::get(tenTy.getShape(),
                                 makeIndexToI64(tenTy.getElementType()));

  return ty;
}

mlir::Location rewriteLocation(mlir::Location loc, bool strip_llvm_debuginfo) {
  if (auto csl = dyn_cast<CallSiteLoc>(loc)) {
    auto callee = rewriteLocation(csl.getCallee(), strip_llvm_debuginfo);
    auto caller = rewriteLocation(csl.getCaller(), strip_llvm_debuginfo);
    if (isa<UnknownLoc>(callee)) {
      return caller;
    }
    return CallSiteLoc::get(callee, caller);
  }
  if (auto si = dyn_cast<FusedLocWith<LLVM::DISubprogramAttr>>(loc)) {
    if (strip_llvm_debuginfo)
      return UnknownLoc::get(si.getContext());
    auto attr = si.getMetadata();
    auto fl = FileLineColLoc::get(attr.getContext(), attr.getFile().getName(),
                                  attr.getLine(), 0);
    return Location(NameLoc::get(attr.getName(), fl));
  }
  return loc;
}

// This represents the values taken from an induction variable with the
// following syntax: [lb:ub:step]. ub is non-inclusive.
struct InductionVariableRange {
  int64_t lb;
  int64_t ub;
  int64_t step;

  int64_t getNumIters() const {
    if (ub <= lb) {
      if (step < 0)
        return (lb - ub + (-step) - 1) / (-step);
      return 0;
    }
    return (ub - lb + step - 1) / step;
  }
};

static unsigned getIVPos(affine::AffineValueMap map, AffineExpr expr) {
  assert(!expr.isSymbolicOrConstant());
  unsigned pos;
  expr.walk([&pos](AffineExpr expr) {
    if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
      pos = dimExpr.getPosition();
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return pos;
}

// Assumes a single IV per Expr. (i) -> (i * 3 + 2)
static Value getIVForExpr(affine::AffineValueMap map, AffineExpr expr) {
  unsigned pos = getIVPos(map, expr);
  return map.getOperand(pos);
}

static std::optional<int64_t> getConstant(AffineMap map) {
  if (map.isSingleConstant())
    return map.getSingleConstantResult();
  return std::nullopt;
}

static std::optional<InductionVariableRange> getIVRange(Value iv) {
  assert(affine::isAffineInductionVar(iv));

  if (auto owner = affine::getAffineParallelInductionVarOwner(iv)) {

    auto ivPos = cast<BlockArgument>(iv).getArgNumber();
    auto lb = getConstant(owner.getLowerBoundMap(ivPos));
    auto ub = getConstant(owner.getUpperBoundMap(ivPos));
    auto step = owner.getSteps()[ivPos];
    if (!lb || !ub)
      return std::nullopt;
    return InductionVariableRange{*lb, *ub, step};
  }
  if (auto owner = affine::getForInductionVarOwner(iv)) {
    auto lb = getConstant(owner.getLowerBoundMap());
    auto ub = getConstant(owner.getUpperBoundMap());
    auto step = owner.getStep();
    if (!lb || !ub)
      return std::nullopt;
    return InductionVariableRange{*lb, *ub, step.getSExtValue()};
  }

  llvm_unreachable("Not affine iv");
}

static std::optional<InductionVariableRange>
computeExprRange(affine::AffineValueMap map, AffineExpr expr) {
  InductionVariableRange range;

  if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
    Value iv = map.getOperand(dimExpr.getPosition());
    auto range_ = getIVRange(iv);

    if (!range_.has_value())
      return std::nullopt;

    range = *range_;
  } else if (auto binExpr = dyn_cast<AffineBinaryOpExpr>(expr)) {
    auto rhs = binExpr.getRHS();
    auto lhs = binExpr.getLHS();

    auto rhsConst = dyn_cast<AffineConstantExpr>(rhs);
    auto constantSide = rhsConst ? rhsConst : dyn_cast<AffineConstantExpr>(lhs);
    auto kind = expr.getKind();
    if (constantSide) {
      auto dynSide = rhsConst ? lhs : rhs;
      auto rangeDyn = computeExprRange(map, dynSide);
      if (!rangeDyn)
        return std::nullopt;

      auto const_ = constantSide.getValue();
      switch (kind) {
      case AffineExprKind::Add:
        range.lb = rangeDyn->lb + const_;
        range.ub = rangeDyn->ub + const_;
        range.step = rangeDyn->step;
        break;
      case AffineExprKind::Mul:
        range.lb = rangeDyn->lb * const_;
        range.ub = rangeDyn->ub * const_;
        range.step = rangeDyn->step * const_;
        break;
      default:
        return std::nullopt;
      }
    } else if (kind == AffineExprKind::Add) {
      auto lhsRange = computeExprRange(map, lhs);
      auto rhsRange = computeExprRange(map, rhs);
      if (!lhsRange || !rhsRange)
        return std::nullopt;

      int64_t lhsIters = lhsRange->getNumIters();
      int64_t rhsIters = rhsRange->getNumIters();

      // One range must exactly fill the gap between values of the other.
      if (lhsRange->step * lhsIters == rhsRange->step)
        range.step = lhsRange->step;
      else if (rhsRange->step * rhsIters == lhsRange->step)
        range.step = rhsRange->step;
      else
        return std::nullopt;

      range.lb = lhsRange->lb + rhsRange->lb;
      range.ub = range.lb + range.step * lhsIters * rhsIters;
    } else {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }

  return std::optional<InductionVariableRange>{range};
}

static bool isContinuousAlongIVs(affine::AffineValueMap map, AffineExpr E) {
  return computeExprRange(map, E).has_value();
}

static void
emitIVToStableHLO(OpBuilder &builder, Value iv, InductionVariableRange range,
                  IRMapping &mapping,
                  llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                  bool strip_llvm_debuginfo) {
  auto ET = builder.getI64Type();
  auto Ty = RankedTensorType::get({range.getNumIters()}, ET);
  Value iota =
      stablehlo::IotaOp::create(
          builder, rewriteLocation(iv.getLoc(), strip_llvm_debuginfo), Ty, 0)
          .getResult();
  iota = stablehlo::AddOp::create(
      builder, rewriteLocation(iv.getLoc(), strip_llvm_debuginfo), Ty, iota,
      stablehlo::ConstantOp::create(
          builder, rewriteLocation(iv.getLoc(), strip_llvm_debuginfo), Ty,
          SplatElementsAttr::get(
              Ty, ArrayRef<Attribute>(IntegerAttr::get(ET, range.lb)))));
  iota = stablehlo::MulOp::create(
      builder, rewriteLocation(iv.getLoc(), strip_llvm_debuginfo), Ty, iota,
      stablehlo::ConstantOp::create(
          builder, rewriteLocation(iv.getLoc(), strip_llvm_debuginfo), Ty,
          SplatElementsAttr::get(
              Ty, ArrayRef<Attribute>(IntegerAttr::get(ET, range.step)))));
  mapping.map(iv, iota);

  // contiguous with respect to itself: (d0) -> (d0)
  affine::AffineValueMap accessMap(
      AffineMap::getMultiDimIdentityMap(1, iv.getContext()), {iv});
  maps[iota] = accessMap;
}

// The name is parallel context but a more accurate description would be
// LockStepContext
struct ParallelContext {
  struct Options {
    bool enableLockstepFor = true;
    bool dump_failed_lockstep = false;
    bool preferWhileRaising = true;
    bool strip_llvm_debuginfo = false;
    int64_t unrollBudget = 1 << 16;
    bool raiseTridiagonalSolve = true;
  } options;

  explicit ParallelContext(Options &options) : options(options) {}

  SmallVector<InductionVariableRange, 8> ranges;
  SmallVector<Value, 8> ivs;
  Value mask = nullptr;

  bool isParallelIV(Value iv) { return llvm::is_contained(ivs, iv); }

  RankedTensorType getTensorType(Type elTy) {
    SmallVector<int64_t> shape = llvm::map_to_vector(
        ranges, [&](auto range) { return range.getNumIters(); });
    assert(isXLACompatiblePrimitive(elTy) &&
           "unsupported element type for XLA");
    return RankedTensorType::get(shape, elTy);
  }

  struct Broadcast {
    Value v;
    affine::AffineValueMap avm;
  };

  std::optional<Broadcast> getBroadcast(OpBuilder &b,
                                        affine::AffineValueMap avm, Value v) {
    auto CTT = dyn_cast<RankedTensorType>(v.getType());
    if (!CTT)
      return std::nullopt;
    auto TT = getTensorType(CTT.getElementType());
    assert(TT.getElementType() == CTT.getElementType());
    if (CTT.getRank() > TT.getRank())
      return std::nullopt;

    SmallVector<int64_t> broadcastDims(CTT.getRank(), -1);

    for (auto [i, E] : llvm::enumerate(avm.getAffineMap().getResults())) {
      if (E.isSymbolicOrConstant())
        return std::nullopt;

      Value iv = nullptr;
      for (auto [j, I] : llvm::enumerate(avm.getOperands())) {
        if (E.isFunctionOfDim(j)) {
          if (!iv)
            iv = I;
          else
            return std::nullopt;
        }
      }

      int64_t pos = 0;

      for (auto I : ivs) {
        if (iv == I)
          break;
        pos++;
      }

      if (pos == ivs.size())
        return std::nullopt;

      // broadcast_in_dim requires unique dimensions, so a diagonal such as
      // (d0, d0) cannot be expressed.
      if (llvm::is_contained(broadcastDims, pos))
        return std::nullopt;

      broadcastDims[i] = pos;
    }

    for (auto bdim : broadcastDims)
      if (bdim == -1)
        return std::nullopt;

    Value br = stablehlo::BroadcastInDimOpCreate(b, v.getLoc(), v,
                                                 TT.getShape(), broadcastDims);

    affine::AffineValueMap TMap(
        AffineMap::getMultiDimIdentityMap(TT.getRank(), b.getContext()), ivs);
    return Broadcast{.v = br, .avm = TMap};
  }

  std::optional<ParallelContext> add(affine::AffineForOp forOp) {
    ParallelContext newPc = *this;
    auto iv = forOp.getInductionVar();
    auto ivr = getIVRange(iv);
    if (!ivr)
      return std::nullopt;
    newPc.ranges.push_back(*ivr);
    newPc.ivs.push_back(iv);
    return newPc;
  }

  std::optional<ParallelContext> add(affine::AffineParallelOp parallelOp) {
    ParallelContext newPc = *this;
    for (auto iv : parallelOp.getIVs()) {
      auto ivr = getIVRange(iv);
      if (!ivr)
        return std::nullopt;
      newPc.ranges.push_back(*ivr);
      newPc.ivs.push_back(iv);
    }
    return newPc;
  }

  static std::optional<ParallelContext> get(affine::AffineParallelOp parallelOp,
                                            Options &options) {
    ParallelContext pc(options);
    return pc.add(parallelOp);
  }
  static ParallelContext getEmpty(Options &options) {
    return ParallelContext(options);
  }
};

// has single (or zero) iv per dim, or a contiguous pair of batched ivs.
// iv are present only at one dim.
static bool needsGeneralScatterGather(affine::AffineValueMap accessValueMap,
                                      ParallelContext &pc) {
  bool repeatingIV = false;
  auto map = accessValueMap.getAffineMap();
  auto sz = map.getNumDims();
  SmallVector<bool> ivseen(sz, false);
  for (auto E : map.getResults()) {
    if (E.isSymbolicOrConstant())
      continue;
    int numIVs = 0;
    for (int iv = 0; iv < sz; ++iv) {
      if (!E.isFunctionOfDim(iv))
        continue;
      if (ivseen[iv]) {
        repeatingIV = true;
        break;
      }
      if (numIVs == 1) {
        if (!isContinuousAlongIVs(accessValueMap, E))
          return true;
        // A contiguous pair is one slice only when both inductions are
        // batched. With one of them scalar in this iteration (`%t + %k * 8`,
        // a lane reading its row of a scratch inside a sequential loop) the
        // access is a per-lane index, which only the gather expresses.
        for (int d = 0; d < sz; ++d)
          if (E.isFunctionOfDim(d) &&
              !pc.isParallelIV(accessValueMap.getOperand(d)))
            return true;
      } else if (numIVs >= 2)
        return true;
      numIVs++;
      ivseen[iv] = true;
    }
  }
  return repeatingIV;
}

struct ExpandedAffineDim {
  unsigned operandPosition;
  int64_t size;
  int64_t linearStep;
};

// Return the coefficient of d`position` in a linear affine expression.
// computeExprRange supports the same add/constant-multiply subset, so keep
// this deliberately small as well.
static std::optional<int64_t> getDimCoefficient(AffineExpr expr,
                                                unsigned position) {
  if (auto dim = dyn_cast<AffineDimExpr>(expr))
    return dim.getPosition() == position ? 1 : 0;
  if (isa<AffineConstantExpr>(expr))
    return 0;

  auto binary = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binary)
    return std::nullopt;

  if (expr.getKind() == AffineExprKind::Add) {
    auto lhs = getDimCoefficient(binary.getLHS(), position);
    auto rhs = getDimCoefficient(binary.getRHS(), position);
    if (!lhs || !rhs)
      return std::nullopt;
    return *lhs + *rhs;
  }

  if (expr.getKind() != AffineExprKind::Mul)
    return std::nullopt;

  if (auto lhs = dyn_cast<AffineConstantExpr>(binary.getLHS())) {
    auto rhs = getDimCoefficient(binary.getRHS(), position);
    if (!rhs)
      return std::nullopt;
    return lhs.getValue() * *rhs;
  }
  if (auto rhs = dyn_cast<AffineConstantExpr>(binary.getRHS())) {
    auto lhs = getDimCoefficient(binary.getLHS(), position);
    if (!lhs)
      return std::nullopt;
    return rhs.getValue() * *lhs;
  }
  return std::nullopt;
}

// A contiguous expression such as d0 * 16 + d1 is represented by one tensor
// dimension after slicing. For IV-based alignment, temporarily recover the
// row-major dimensions [d0, d1].
static FailureOr<SmallVector<ExpandedAffineDim>>
getExpandedAffineDims(affine::AffineValueMap map, AffineExpr expr,
                      ParallelContext pc) {
  SmallVector<ExpandedAffineDim> dims;
  for (unsigned i = 0, e = map.getNumDims(); i < e; ++i) {
    if (!expr.isFunctionOfDim(i))
      continue;

    Value iv = map.getOperand(i);
    if (!affine::isAffineInductionVar(iv) || !pc.isParallelIV(iv))
      return failure();
    auto range = getIVRange(iv);
    auto coefficient = getDimCoefficient(expr, i);
    if (!range || !coefficient)
      return failure();
    dims.push_back(
        {i, range->getNumIters(), std::abs(*coefficient * range->step)});
  }

  if (dims.size() <= 1)
    return dims;

  auto expressionRange = computeExprRange(map, expr);
  if (!expressionRange)
    return failure();

  llvm::sort(dims,
             [](const ExpandedAffineDim &lhs, const ExpandedAffineDim &rhs) {
               return lhs.linearStep > rhs.linearStep;
             });

  int64_t product = 1;
  for (auto dim : dims)
    product *= dim.size;
  if (product != expressionRange->getNumIters())
    return failure();

  // In row-major order, each outer IV advances by exactly the number of
  // elements spanned by all dimensions inside it. A dimension of one
  // element (an induction the context sizes to a single iteration) spans
  // nothing and constrains no step.
  int64_t expectedStep = dims.back().linearStep;
  for (auto dim : llvm::reverse(dims)) {
    if (dim.size == 1)
      continue;
    if (dim.linearStep != expectedStep)
      return failure();
    expectedStep *= dim.size;
  }
  return dims;
}

// Reshape flattened contiguous affine dimensions into one dimension per IV
// and return the corresponding map. This is only an alignment view; callers
// that target a memory access collapse the view again before emitting a DUS.
static FailureOr<affine::AffineValueMap>
expandAffineValueMap(Value &value, affine::AffineValueMap map,
                     OpBuilder &builder, ParallelContext pc) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != map.getNumResults())
    return failure();

  SmallVector<int64_t> expandedShape;
  SmallVector<AffineExpr> expandedExprs;
  bool changed = false;
  for (auto [i, expr] : llvm::enumerate(map.getAffineMap().getResults())) {
    auto dims = getExpandedAffineDims(map, expr, pc);
    if (failed(dims) || dims->size() <= 1) {
      expandedShape.push_back(type.getDimSize(i));
      expandedExprs.push_back(expr);
      continue;
    }

    int64_t product = 1;
    for (auto dim : *dims)
      product *= dim.size;
    if (type.isDynamicDim(i) || type.getDimSize(i) != product)
      return failure();

    changed = true;
    for (auto dim : *dims) {
      expandedShape.push_back(dim.size);
      expandedExprs.push_back(
          getAffineDimExpr(dim.operandPosition, value.getContext()));
    }
  }

  if (changed)
    value = stablehlo::ReshapeOpCreate(
        builder,
        rewriteLocation(value.getLoc(), pc.options.strip_llvm_debuginfo), value,
        expandedShape);

  return affine::AffineValueMap(
      AffineMap::get(map.getAffineMap().getNumDims(),
                     map.getAffineMap().getNumSymbols(), expandedExprs,
                     value.getContext()),
      map.getOperands());
}

// getBroadcast, after expanding flattened dims (d0 * 16 + d1) to one per IV.
static std::optional<ParallelContext::Broadcast>
expandAndBroadcast(OpBuilder &builder, Value value, affine::AffineValueMap map,
                   ParallelContext &pc) {
  auto expanded = expandAffineValueMap(value, map, builder, pc);
  if (failed(expanded))
    return std::nullopt;
  return pc.getBroadcast(builder, *expanded, value);
}

// Given an affine map for a load/store operation, compute the startIndices,
// limitIndices and strides corresponding in the memref based on the loop
// induction variables.
//
// (i) -> (0, i, 10) will give [0:1:1, begin:end:step, 10:11:1]
// (i) -> (2 * i, i + 2, 10) will give [begin*2:end*2:2*step,
// begin+2:end+2:step, 10:11:1]
//
// with begin:end:step corresponding to the range of the iv i.
static LogicalResult affineMapToSlice(affine::AffineValueMap accessValueMap,
                                      SmallVectorImpl<int64_t> &strides,
                                      SmallVectorImpl<int64_t> &reverseDims,
                                      ParallelContext pc) {
  auto rank = accessValueMap.getNumResults();

  strides.reserve(rank);

  for (unsigned i = 0; i < rank; i++) {
    auto expr = accessValueMap.getResult(i);

    if (auto constExpr = dyn_cast<AffineConstantExpr>(expr)) {
      strides.push_back(1);
      continue;
    }
    if (expr.walk([](AffineExpr e) {
              if (isa<AffineSymbolExpr>(e))
                return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      return failure();
    }

    Value iv = getIVForExpr(accessValueMap, expr);
    if (affine::isAffineForInductionVar(iv) && !pc.isParallelIV(iv)) {
      strides.push_back(1);
      continue;
    }

    auto range = computeExprRange(accessValueMap, expr);

    if (!range.has_value())
      return failure();

    if (range->step < 0) {
      // 0:-1:-180 -> -179:1:1
      strides.push_back(-range->step);
      reverseDims.push_back(i);
    } else {
      strides.push_back(range->step);
    }
  }

  return success();
}

// The tensor shape an access map reads: one extent per result, 1 for the
// results that do not vary along a parallel axis. Fails on an access it
// cannot size (an IV with no static range).
static FailureOr<SmallVector<int64_t>>
affineMapShape(affine::AffineValueMap accessValueMap, ParallelContext pc) {
  AffineMap map = accessValueMap.getAffineMap();

  SmallVector<int64_t> shape;
  shape.reserve(map.getNumResults());

  for (auto E : map.getResults()) {
    if (E.isSymbolicOrConstant()) {
      shape.push_back(1);
      continue;
    }

    Value iv = getIVForExpr(accessValueMap, E);
    if (!iv)
      return failure();
    if (affine::isAffineForInductionVar(iv) && !pc.isParallelIV(iv)) {
      shape.push_back(1);
      continue;
    }
    if (!affine::isAffineInductionVar(iv))
      return failure();

    auto range = computeExprRange(accessValueMap, E);
    if (!range)
      range = getIVRange(iv);
    if (!range)
      return failure();

    shape.push_back(range->getNumIters());
  }

  return shape;
}

static FailureOr<affine::AffineValueMap>
alignMemoryAccess(Value &a, affine::AffineValueMap src, Value *bs,
                  ArrayRef<affine::AffineValueMap> dsts, OpBuilder &builder,
                  ParallelContext pc) {
  // NOTE a default-constructed AffineValueMap holds a null context, so its
  // getAffineMap() cannot even be probed; inputs must be maps the caller
  // actually recorded.
  if (!a)
    return failure();
  for (unsigned qi = 0; qi < dsts.size(); ++qi)
    if (!bs[qi])
      return failure();

  auto expandedSrc = expandAffineValueMap(a, src, builder, pc);
  if (failed(expandedSrc))
    return failure();
  src = *expandedSrc;

  SmallVector<affine::AffineValueMap> expandedDsts;
  expandedDsts.reserve(dsts.size());
  for (auto [i, dst] : llvm::enumerate(dsts)) {
    auto expandedDst = expandAffineValueMap(bs[i], dst, builder, pc);
    if (failed(expandedDst))
      return failure();
    expandedDsts.push_back(*expandedDst);
  }
  dsts = expandedDsts;
  // -> tensor<10x1xf32> loaded from (i) -> (i, 0)
  // -> to tensor<1x10xf32> written as (i) -> (0, i)

  // An access the map cannot size rejects the alignment.
  auto shapeAOr = affineMapShape(src, pc);
  if (failed(shapeAOr) ||
      shapeAOr->size() != cast<RankedTensorType>(a.getType()).getShape().size())
    return failure();
  SmallVector<int64_t> shapeA = *shapeAOr;
  SmallVector<SmallVector<int64_t>> shapeBs;
  for (size_t i = 0; i < dsts.size(); i++) {
    auto shapeBOr = affineMapShape(dsts[i], pc);
    if (failed(shapeBOr) ||
        shapeBOr->size() !=
            cast<RankedTensorType>(bs[i].getType()).getShape().size())
      return failure();
    shapeBs.push_back(*shapeBOr);
  }

  SmallVector<int64_t> outputShape;

  SmallVector<int64_t> broadcastDimensionsA(shapeA.size(), -1);
  SmallVector<SmallVector<int64_t>> broadcastDimensionsBs;
  for (auto shapeB : shapeBs)
    broadcastDimensionsBs.emplace_back(shapeB.size(), -1);

  SmallVector<AffineExpr> exprs;
  SmallVector<Value> mapOperands;

  bool needsBroadcastA = false;
  SmallVector<bool> needsBroadcastBs(shapeBs.size(), false);

  for (auto [i, EA] : llvm::enumerate(src.getAffineMap().getResults())) {
    broadcastDimensionsA[i] = outputShape.size();

    Value ivA = getIVForExpr(src, EA);

    for (auto [dst, broadcastDimensionsB] :
         llvm::zip(dsts, broadcastDimensionsBs)) {

      for (unsigned j = 0, e = dst.getNumResults(); j < e; ++j) {
        auto EB = dst.getAffineMap().getResult(j);
        if (getIVForExpr(dst, EB) == ivA) {
          broadcastDimensionsB[j] = outputShape.size();
        }
      }
    }

    outputShape.push_back(shapeA[i]);

    // A result with no induction variable -- a constant or symbolic access
    // -- is a unit dimension: nothing iterates it, so nothing maps to it.
    if (ivA) {
      exprs.push_back(
          mlir::getAffineDimExpr(mapOperands.size(), ivA.getContext()));
      mapOperands.push_back(ivA);
    } else {
      exprs.push_back(
          mlir::getAffineConstantExpr(0, src.getAffineMap().getContext()));
    }
  }

  for (auto &&[dst, broadcastDimensionsB, shapeB] :
       llvm::zip(dsts, broadcastDimensionsBs, shapeBs)) {
    for (auto [i, EB] : llvm::enumerate(dst.getAffineMap().getResults())) {
      if (broadcastDimensionsB[i] != -1)
        continue; // dim already set in A

      needsBroadcastA = true;

      Value ivB = getIVForExpr(dst, EB);

      for (auto &&[dst2, broadcastDimensionsB2] :
           llvm::zip(dsts, broadcastDimensionsBs)) {
        for (unsigned j = 0, e = dst2.getNumResults(); j < e; ++j) {
          auto EB2 = dst2.getAffineMap().getResult(j);
          if (getIVForExpr(dst2, EB2) == ivB) {
            broadcastDimensionsB2[j] = outputShape.size();
          }
        }
      }

      outputShape.push_back(shapeB[i]);

      if (ivB) {
        exprs.push_back(
            mlir::getAffineDimExpr(mapOperands.size(), ivB.getContext()));
        mapOperands.push_back(ivB);
      } else {
        exprs.push_back(
            mlir::getAffineConstantExpr(0, src.getAffineMap().getContext()));
      }
    }
  }

  if (needsBroadcastA) {
    a = stablehlo::BroadcastInDimOpCreate(
        builder, rewriteLocation(a.getLoc(), pc.options.strip_llvm_debuginfo),
        a, outputShape, broadcastDimensionsA);
  }

  for (size_t i = 0; i < dsts.size(); i++) {
    auto TB = cast<RankedTensorType>(bs[i].getType());

    bool needsBroadcast = false;
    if (TB.getShape().size() == outputShape.size()) {
      for (auto bdim : llvm::enumerate(broadcastDimensionsBs[i])) {
        if (bdim.index() != bdim.value()) {
          needsBroadcast = true;
          break;
        }
      }
    } else
      needsBroadcast = true;

    if (needsBroadcast)
      bs[i] = stablehlo::BroadcastInDimOpCreate(
          builder,
          rewriteLocation(bs[i].getLoc(), pc.options.strip_llvm_debuginfo),
          bs[i], outputShape, broadcastDimensionsBs[i]);
  }

  // One result per output dimension: an identity dim for each operand, a
  // constant for each unit dimension nothing iterates.
  affine::AffineValueMap outputMap(
      AffineMap::get(mapOperands.size(), 0, exprs, a.getContext()),
      mapOperands);

  return outputMap;
}

static FailureOr<affine::AffineValueMap>
alignMemoryAccess(Value &a, affine::AffineValueMap src, Value &b,
                  affine::AffineValueMap dst, OpBuilder &builder,
                  ParallelContext pc) {
  Value bs[] = {b};
  affine::AffineValueMap dsts[] = {dst};
  auto res = alignMemoryAccess(a, src, bs, dsts, builder, pc);
  b = bs[0];
  return res;
}

// like affine::expandAffineExpr but with stablehlo ops and returning
// the corresponding AffineValueMap for the produced value.
static FailureOr<std::tuple<Value, affine::AffineValueMap>>
expandAffineExpr(OpBuilder &builder, Location loc, AffineExpr expr,
                 ValueRange operands, IRMapping &mapping,
                 llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                 unsigned numDims, ParallelContext pc) {
  using Expanded = std::tuple<Value, affine::AffineValueMap>;
  if (auto constExpr = dyn_cast<AffineConstantExpr>(expr)) {
    auto ET = builder.getI64Type();
    auto TT = RankedTensorType::get({}, ET);
    Value res = stablehlo::ConstantOp::create(
        builder, loc, TT,
        SplatElementsAttr::get(TT, ArrayRef<Attribute>(IntegerAttr::get(
                                       ET, constExpr.getValue()))));
    return Expanded{
        res, affine::AffineValueMap(AffineMap::get(expr.getContext()), {})};
  }

  if (auto binExpr = dyn_cast<AffineBinaryOpExpr>(expr)) {
    AffineExpr lhsExpr = binExpr.getLHS(), rhsExpr = binExpr.getRHS();
    auto lhsExpanded = expandAffineExpr(builder, loc, lhsExpr, operands,
                                        mapping, maps, numDims, pc);
    if (failed(lhsExpanded))
      return failure();
    auto rhsExpanded = expandAffineExpr(builder, loc, rhsExpr, operands,
                                        mapping, maps, numDims, pc);
    if (failed(rhsExpanded))
      return failure();
    auto [lhs, lhsMap] = *lhsExpanded;
    auto [rhs, rhsMap] = *rhsExpanded;

    auto aligned = alignMemoryAccess(lhs, lhsMap, rhs, rhsMap, builder, pc);
    if (failed(aligned))
      return failure();
    affine::AffineValueMap outputMap = *aligned;

    auto makeI64Constant = [loc, &builder](ShapedType ty,
                                           int64_t cst) -> Value {
      return stablehlo::ConstantOp::create(
                 builder, loc, ty,

                 SplatElementsAttr::get(
                     ty, ArrayRef<Attribute>(
                             IntegerAttr::get(ty.getElementType(), cst))))
          .getResult();
    };

    Value result;
    switch (expr.getKind()) {
    case AffineExprKind::Add:
      result = stablehlo::AddOp::create(builder, loc, lhs, rhs);
      break;
    case AffineExprKind::Mul:
      result = stablehlo::MulOp::create(builder, loc, lhs, rhs);
      break;
    case AffineExprKind::Mod:
      // a mod b =
      //     let remainder = srem a, b;
      //         negative = remainder < 0 in
      //     select negative, remainder + b, remainder.
      // The test is on the remainder, not on a: srem of a negative exact
      // multiple is 0, and adding b to it would give b (out of range).
      {
        Value remainder = stablehlo::RemOp::create(builder, loc, lhs, rhs);
        Value negative = stablehlo::CompareOp::create(
            builder, loc, remainder,
            makeI64Constant(cast<ShapedType>(remainder.getType()), 0),
            stablehlo::ComparisonDirection::LT);
        result = stablehlo::SelectOp::create(
            builder, loc, negative,
            stablehlo::AddOp::create(builder, loc, remainder, rhs), remainder);
      };
      break;
    case AffineExprKind::FloorDiv:
      // a floordiv b =
      //     let negative = a < 0 in
      //     let absolute = negative ? -a - 1 : a in
      //     let quotient = absolute / b in
      //         negative ? -quotient - 1 : quotient
      {
        Value negative = stablehlo::CompareOp::create(
            builder, loc, lhs,
            makeI64Constant(cast<ShapedType>(lhs.getType()), 0),
            stablehlo::ComparisonDirection::LT);
        Value one = makeI64Constant(cast<ShapedType>(lhs.getType()), 1);
        Value absolute = stablehlo::SelectOp::create(
            builder, loc, negative,
            stablehlo::SubtractOp::create(
                builder, loc, stablehlo::NegOp::create(builder, loc, lhs), one),
            lhs);
        Value quotient = stablehlo::DivOp::create(builder, loc, absolute, rhs);
        result = stablehlo::SelectOp::create(
            builder, loc, negative,
            stablehlo::SubtractOp::create(
                builder, loc, stablehlo::NegOp::create(builder, loc, quotient),
                one),
            quotient);
      };
      break;
    case AffineExprKind::CeilDiv:
      // a ceildiv b =
      //     let negative = a <= 0 in
      //     let absolute = negative ? -a : a - 1 in
      //     let quotient = absolute / b in
      //         negative ? -quotient : quotient + 1
      {
        Value negative = stablehlo::CompareOp::create(
            builder, loc, lhs,
            makeI64Constant(cast<ShapedType>(lhs.getType()), 0),
            stablehlo::ComparisonDirection::LE);
        Value one = makeI64Constant(cast<ShapedType>(lhs.getType()), 1);
        Value negLhs = stablehlo::NegOp::create(builder, loc, lhs);
        Value lhsPlusOne = stablehlo::AddOp::create(builder, loc, lhs, one);
        Value absolute = stablehlo::SelectOp::create(builder, loc, negative,
                                                     negLhs, lhsPlusOne);
        Value quotient = stablehlo::DivOp::create(builder, loc, absolute, rhs);
        Value negQuotient = stablehlo::NegOp::create(builder, loc, quotient);
        Value quotientPlusOne =
            stablehlo::AddOp::create(builder, loc, quotient, one);
        result = stablehlo::SelectOp::create(builder, loc, negative,
                                             negQuotient, quotientPlusOne);
      };
      break;
    default:
      llvm_unreachable("unsupported expansion of expr");
    }
    return Expanded{result, outputMap};
  }

  if (auto symExpr = dyn_cast<AffineSymbolExpr>(expr)) {
    Value sym = operands[symExpr.getPosition() + numDims];
    Value mapped = mapping.lookupOrNull(sym);
    if (!mapped)
      return failure();
    if (maps.count(mapped))
      return Expanded{mapped, maps.lookup(mapped)};
    return Expanded{
        mapped, affine::AffineValueMap(AffineMap::get(sym.getContext()), {})};
  }

  if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
    Value dim = operands[dimExpr.getPosition()];
    Value mapped = mapping.lookupOrNull(dim);
    if (!mapped)
      return failure();

    if (!pc.isParallelIV(dim)) {
      // A masked loop's induction variable maps to a lane tensor carrying
      // its own access map; a uniform while counter maps to a scalar.
      if (maps.count(mapped))
        return Expanded{mapped, maps.lookup(mapped)};
      return Expanded{
          mapped, affine::AffineValueMap(AffineMap::get(dim.getContext()), {})};
    }

    return Expanded{
        mapped,
        affine::AffineValueMap(
            AffineMap::getMultiDimIdentityMap(1, expr.getContext()), {dim})};
  }

  llvm_unreachable("unreachable");
}

// A for-loop induction variable whose raised value is a lane tensor (a
// masked while over per-lane bounds) cannot use the slice path: its start
// index is not a scalar.
static bool usesLaneTensorIV(affine::AffineValueMap &avm, IRMapping &mapping,
                             ParallelContext &pc) {
  for (Value opnd : avm.getOperands()) {
    if (!affine::isAffineForInductionVar(opnd) || pc.isParallelIV(opnd))
      continue;
    Value mapped = mapping.lookupOrNull(opnd);
    if (!mapped)
      continue;
    auto tt = dyn_cast<RankedTensorType>(mapped.getType());
    if (tt && tt.getRank() > 0)
      return true;
  }
  return false;
}

/// scope is an operation _in_ the scope we are interested in
bool isSafeToSpeculativelyExecuteAtScope(Operation *scope, Operation *op) {
  if (mlir::isPure(op))
    return true;

  MemRefType ty = nullptr;
  if (auto read = dyn_cast<affine::AffineReadOpInterface>(op))
    ty = read.getMemRefType();
  if (!ty)
    return false;

  // 0-dim memrefs are always legal to speculate (assuming non-null)
  if (ty.getShape().size() == 0)
    return true;

  IslAnalysis ia;

  isl_set *array = ia.getMemrefShape(ty);
  if (!array)
    return false;

  isl_map *accessMap = ia.getAccessMap(op);
  if (!accessMap) {
    isl_set_free(array);
    return false;
  }

  isl_set *domain = ia.getDomain(scope);
  if (!domain) {
    isl_set_free(array);
    isl_map_free(accessMap);
    return false;
  }
  isl_set *accessed = isl_set_apply(domain, accessMap);
  isl_bool inBounds = isl_set_is_subset(accessed, array);
  isl_set_free(array);
  isl_set_free(accessed);
  if (inBounds == isl_bool_error)
    return false;
  return inBounds;
}

// A buffer raised with leading lane dimensions (see the memref.alloca case)
// is indexed by the lane induction variables before its own indices.
static void prependLaneDims(Value memref, affine::AffineValueMap &avm,
                            DenseMap<Value, affine::AffineValueMap> &maps) {
  auto it = maps.find(memref);
  if (it == maps.end())
    return;
  const affine::AffineValueMap &lane = it->second;
  unsigned K = lane.getNumResults();
  AffineMap map = avm.getAffineMap();
  unsigned nd = map.getNumDims();
  SmallVector<AffineExpr> exprs;
  for (unsigned k = 0; k < K; ++k)
    exprs.push_back(getAffineDimExpr(k, map.getContext()));
  for (AffineExpr e : map.getResults())
    exprs.push_back(e.shiftDims(nd, K));
  SmallVector<Value> operands(lane.getOperands().begin(),
                              lane.getOperands().end());
  operands.append(avm.getOperands().begin(), avm.getOperands().begin() + nd);
  operands.append(avm.getOperands().begin() + nd, avm.getOperands().end());
  avm = affine::AffineValueMap(
      AffineMap::get(nd + K, map.getNumSymbols(), exprs, map.getContext()),
      operands);
}

// The lane induction variables' raised values, to prepend to a memref.load
// or memref.store's indices; nullopt when one is not raised.
static std::optional<SmallVector<Value>>
laneIndices(Value memref, IRMapping &mapping,
            DenseMap<Value, affine::AffineValueMap> &maps) {
  SmallVector<Value> indices;
  auto it = maps.find(memref);
  if (it == maps.end())
    return indices;
  for (Value iv : it->second.getOperands()) {
    Value mapped = mapping.lookupOrNull(iv);
    if (!mapped || !maps.count(mapped))
      return std::nullopt;
    indices.push_back(mapped);
  }
  return indices;
}

static LogicalResult
tryRaisingOpToStableHLO(Operation *op, IRMapping &mapping, OpBuilder &builder,
                        llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                        ParallelContext pc);

// The buffers a loop must carry are the arguments of the block being raised
// from: the kernel function's entry, or the gpu_wrapper region's block when
// raising a wrapper in place.
static Block *getRaisedEntryBlock(Operation *op) {
  while (op->getParentOp() &&
         !isa<func::FuncOp, enzymexla::GPUWrapperOp>(op->getParentOp()))
    op = op->getParentOp();
  return &op->getParentRegion()->front();
}

// A loop-carried value can be yielded with fewer attributed axes than the
// carried argument (a uniform chain through an index-table gather loses its
// lane attribution): broadcast the yield up to the carried layout before
// matching the permutation.
static bool
broadcastYieldToCarried(Value &yielded, Value carried, OpBuilder &builder,
                        llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                        ParallelContext &pc) {
  if (yielded.getType() == carried.getType())
    return true;
  Value a = carried;
  Value b = yielded;
  auto outMap = alignMemoryAccess(a, maps.lookup(carried), b,
                                  maps.lookup(yielded), builder, pc);
  if (failed(outMap) || a.getType() != carried.getType())
    return false;
  maps[b] = *outMap;
  yielded = b;
  return true;
}

static LogicalResult tryRaisingForOpToStableHLOWhile(
    affine::AffineForOp forOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc,
    stablehlo::WhileOp *createdWhileOp = nullptr,
    SmallVectorImpl<Value> *carriedBuffers = nullptr);

// Blocks guaranteed to reach llvm.unreachable (abort branches), mirroring
// Enzyme's getGuaranteedUnreachable in FunctionUtils.h.
static DenseSet<Block *> getGuaranteedUnreachable(Region &r) {
  DenseSet<Block *> knownUnreachable;
  std::deque<Block *> todo;
  for (Block &b : r)
    todo.push_back(&b);

  while (!todo.empty()) {
    Block *next = todo.front();
    todo.pop_front();

    if (knownUnreachable.contains(next))
      continue;

    bool unreachable = isa<LLVM::UnreachableOp>(next->getTerminator());
    if (!unreachable) {
      auto succs = next->getSuccessors();
      unreachable = !succs.empty();
      for (Block *succ : succs) {
        if (!knownUnreachable.contains(succ)) {
          unreachable = false;
          break;
        }
      }
    }
    if (!unreachable)
      continue;

    knownUnreachable.insert(next);
    for (Block *pred : next->getPredecessors())
      todo.push_back(pred);
  }

  return knownUnreachable;
}

static LogicalResult
emitIfAsSelect(Operation *ifOp, Value cond, affine::AffineValueMap map,
               OpBuilder &builder, IRMapping &mapping,
               DenseMap<Value, affine::AffineValueMap> &maps,
               ParallelContext pc) {
  Block *thenBlock = &ifOp->getRegion(0).front();
  Block *elseBlock =
      ifOp->getRegion(1).empty() ? nullptr : &ifOp->getRegion(1).front();

  auto getMaskedCond = [&](Value cond, Value mask) {
    if (mask) {
      // merge mask and current cond
      affine::AffineValueMap maskMap = maps.lookup(mask),
                             condMap = maps.lookup(cond);
      auto newMaskMap =
          alignMemoryAccess(mask, maskMap, cond, condMap, builder, pc);
      if (failed(newMaskMap))
        return Value();

      mask = stablehlo::AndOp::create(
          builder,
          rewriteLocation(ifOp->getLoc(), pc.options.strip_llvm_debuginfo),
          mask, cond);
      maps[mask] = *newMaskMap;
    } else {
      mask = cond;
    }
    return mask;
  };

  Value mask = getMaskedCond(cond, pc.mask);
  if (pc.mask && !mask)
    return failure();

  ParallelContext thenPc(pc.options);
  thenPc.ranges = pc.ranges;
  thenPc.ivs = pc.ivs;
  thenPc.mask = mask;

  for (auto &innerOp : thenBlock->without_terminator()) {
    if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, thenPc)
            .failed())
      return failure();
  }

  ParallelContext elsePc(pc.options);
  elsePc.ranges = pc.ranges;
  elsePc.ivs = pc.ivs;

  if (elseBlock) {
    Value elseCond = stablehlo::NotOp::create(
        builder,
        rewriteLocation(ifOp->getLoc(), pc.options.strip_llvm_debuginfo), cond);
    maps[elseCond] = maps.lookup(cond);

    Value elseMask = getMaskedCond(elseCond, pc.mask);
    if (pc.mask && !elseMask)
      return failure();
    assert(maps.contains(elseMask));
    elsePc.mask = elseMask;

    for (auto &innerOp : elseBlock->without_terminator()) {
      if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, elsePc)
              .failed())
        return failure();
    }
  }

  Operation *thenTerm = thenBlock->getTerminator();
  Operation *elseTerm = elseBlock ? elseBlock->getTerminator() : nullptr;

  if (ifOp->getNumResults() > 0) {
    for (auto [thenVal, elseVal, res] :
         llvm::zip_equal(thenTerm->getOperands(), elseTerm->getOperands(),
                         ifOp->getResults())) {
      Value a = cond;
      if (isa<MemRefType, LLVM::LLVMPointerType>(res.getType()) &&
          res.use_empty())
        continue;
      if (isa<MemRefType, LLVM::LLVMPointerType>(res.getType())) {
        // A branch choosing between whole buffers raises as a select of the
        // whole tensors when the choice is uniform and nothing writes through
        // it; a write would have to fan back out into both source buffers.
        Value thenBuf = mapping.lookupOrNull(thenVal);
        Value elseBuf = mapping.lookupOrNull(elseVal);
        auto condTy = dyn_cast<RankedTensorType>(cond.getType());
        // The select captures the buffers as of this point, so nothing may
        // write to them (through the select or directly) or later reads
        // through the select would miss the write.
        auto loadOnly = [&](Value buf) {
          return llvm::all_of(buf.getUsers(), [&](Operation *user) {
            return isa<affine::AffineLoadOp, memref::LoadOp,
                       affine::AffineVectorLoadOp>(user) ||
                   user == ifOp || user == thenTerm || user == elseTerm;
          });
        };
        bool readOnly = loadOnly(res) && loadOnly(thenVal) && loadOnly(elseVal);
        if (!thenBuf || !elseBuf || thenBuf.getType() != elseBuf.getType() ||
            !condTy || condTy.getRank() != 0 || !readOnly)
          return ifOp->emitError(
              "cannot raise a branch choosing between buffers");
        auto sel = stablehlo::SelectOp::create(
            builder,
            rewriteLocation(ifOp->getLoc(), pc.options.strip_llvm_debuginfo),
            cond, thenBuf, elseBuf);
        mapping.map(res, sel.getResult());
        if (auto it = maps.find(thenBuf); it != maps.end())
          maps[sel.getResult()] = it->second;
        continue;
      }
      Value b = mapping.lookupOrNull(thenVal);
      Value c = mapping.lookupOrNull(elseVal);
      if (!b || !c)
        return ifOp->emitError(
            "cannot raise branch result without an access map");
      auto itB = maps.find(b), itC = maps.find(c);
      if (itB == maps.end() || itC == maps.end())
        return ifOp->emitError(
            "cannot raise branch result without an access map");

      auto mapA = map;
      Value dsts[] = {b, c};
      affine::AffineValueMap submaps[] = {itB->second, itC->second};
      auto outputMap = alignMemoryAccess(a, mapA, dsts, submaps, builder, pc);
      if (failed(outputMap))
        return ifOp->emitError(
            "cannot raise branch result without an access map");
      b = dsts[0];
      c = dsts[1];
      assert(b.getType() == c.getType());

      auto newOp = stablehlo::SelectOp::create(
          builder,
          rewriteLocation(ifOp->getLoc(), pc.options.strip_llvm_debuginfo), a,
          b, c);
      mapping.map(res, newOp.getResult());
      maps[newOp.getResult()] = *outputMap;
    }
  }

  return success();
}

// Builds a `[gridShape..., numColumns]` index tensor from per-dimension index
// columns, deduplicating induction variables: when the same IV indexes more
// than one column, the columns share a single grid axis instead of forming a
// cartesian product. `ivs` is filled with the distinct IVs (one per grid axis,
// in first-appearance order) and `gridShape` with the extent of each axis.
// The grid axes are kept multi-dimensional (used as implicit batch dims with
// index_vector_dim = rank - 1) rather than flattened to a single dimension,
// whose extent could overflow for large grids.
static Value buildGatherScatterIndices(
    Location loc, ValueRange indexColumns, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps,
    SmallVectorImpl<Value> &ivs, SmallVectorImpl<int64_t> &gridShape,
    ParallelContext pc) {
  Value indices = nullptr;

  for (Value raisedIdx : indexColumns) {
    SmallVector<int64_t> dimsToBroadcast;

    if (!maps.count(raisedIdx))
      return nullptr;
    auto map = maps.lookup(raisedIdx);
    // An index loaded through a contiguous pair of inductions (`t + u * 2`)
    // carries the pair as one flattened dimension; the grid has one axis per
    // induction, so recover them first.
    auto expanded = expandAffineValueMap(raisedIdx, map, builder, pc);
    if (failed(expanded))
      return nullptr;
    map = *expanded;
    maps[raisedIdx] = map;
    auto Ty = cast<RankedTensorType>(raisedIdx.getType());

    for (auto [i, E] : llvm::enumerate(map.getAffineMap().getResults())) {
      auto iv = getIVForExpr(map, E);

      unsigned ivPos = 0;
      for (unsigned e = ivs.size(); ivPos < e; ++ivPos) {
        if (ivs[ivPos] == iv) {
          break;
        }
      }

      if (ivPos == ivs.size()) {
        gridShape.push_back(Ty.getShape()[i]);
        dimsToBroadcast.push_back(ivs.size());
        ivs.push_back(iv);
      } else {
        // this dim is already present
        dimsToBroadcast.push_back((int64_t)ivPos);
      }
    }

    if (indices) {
      auto indicesTy = cast<RankedTensorType>(indices.getType());

      SmallVector<int64_t> raisedIdxShape(
          indicesTy.getShape().drop_back().begin(),
          indicesTy.getShape().drop_back().end());

      for (auto [dim, bdim] : llvm::enumerate(dimsToBroadcast)) {
        if (bdim >= raisedIdxShape.size()) {
          raisedIdxShape.push_back(Ty.getShape()[dim]);
        }
      }

      raisedIdxShape.push_back(1);

      raisedIdx = stablehlo::BroadcastInDimOpCreate(
          builder, loc, raisedIdx, raisedIdxShape, dimsToBroadcast);

      SmallVector<int64_t> shape(indicesTy.getShape().drop_back().begin(),
                                 indicesTy.getShape().drop_back().end());

      for (auto [dim, bdim] : llvm::enumerate(dimsToBroadcast)) {
        if (bdim >= shape.size()) {
          shape.push_back(Ty.getShape()[dim]);
        }
      }

      shape.push_back(indicesTy.getShape()[indicesTy.getShape().size() - 1]);
      SmallVector<int64_t> bDims;
      for (int i = 0, e = indicesTy.getShape().size() - 1; i < e; ++i)
        bDims.push_back(i);
      bDims.push_back(shape.size() - 1);

      indices = stablehlo::BroadcastInDimOpCreate(builder, loc, indices, shape,
                                                  bDims);

      indicesTy = cast<RankedTensorType>(indices.getType());
      SmallVector<int64_t> newIndicesShape(
          indicesTy.getShape().drop_back().begin(),
          indicesTy.getShape().drop_back().end());
      newIndicesShape.push_back(
          indicesTy.getShape()[indicesTy.getShape().size() - 1] + 1);

      indices = stablehlo::ConcatenateOpCreate(
          builder, loc, ArrayRef<Value>{indices, raisedIdx},
          (int64_t)newIndicesShape.size() - 1);
    } else {

      auto S = cast<RankedTensorType>(raisedIdx.getType()).getShape();
      SmallVector<int64_t> shape(S.begin(), S.end());
      shape.push_back(1);

      indices = stablehlo::ReshapeOpCreate(builder, loc, raisedIdx, shape);
    }
  }

  return indices;
}

namespace {

/// One parallel induction variable paired with a non-constant clamped-affine
/// function over that variable's iteration range.
struct SeparableAxisTerm {
  /// Parallel loop induction variable for this term.
  Value inductionVar;
  /// Non-constant clamped-affine axis evaluated over `inductionVar`.
  enzyme::ClampedAffineAxis axis;
};

/// Sum of a constant offset and pairwise-independent clamped-affine terms over
/// distinct parallel induction variables.
struct SeparableIndexExpr {
  /// Constant term summed with all axis terms.
  int64_t constant = 0;
  /// Non-constant per-induction-variable terms (each IV appears at most once).
  SmallVector<SeparableAxisTerm> terms;
  /// True if any clamping operation contributed to this expression.
  bool sawClamp = false;

  /// Creates a purely constant separable expression.
  static SeparableIndexExpr fromConst(int64_t value) {
    SeparableIndexExpr expr;
    expr.constant = value;
    return expr;
  }

  /// Returns the inclusive `[min, max]` range over all loop iterations, or
  /// `std::nullopt` if any term is invalid or the summed range overflows
  /// `int64_t`.
  std::optional<std::pair<int64_t, int64_t>> getRange() const;
};

/// Euclidean quotient and remainder of a `SeparableIndexExpr`.
struct SeparableDivRem {
  /// Quotient expression satisfying `expr == quotient * divisor + remainder`.
  SeparableIndexExpr quotient;
  /// Remainder expression bounded in `[0, divisor)`.
  SeparableIndexExpr remainder;
};

} // namespace

/// Bit width used for overflow-free intermediate integer arithmetic.
static constexpr unsigned kWideIntBits = 128;

/// Sign-extends `value` to a 128-bit `APInt` for overflow-free arithmetic.
static APInt toWideAPInt(int64_t value) {
  return APInt(kWideIntBits, static_cast<uint64_t>(value), /*isSigned=*/true);
}

std::optional<std::pair<int64_t, int64_t>>
SeparableIndexExpr::getRange() const {
  APInt rangeMin = toWideAPInt(constant);
  APInt rangeMax = toWideAPInt(constant);
  for (const SeparableAxisTerm &term : terms) {
    auto termRange = term.axis.getRange();
    if (!termRange)
      return std::nullopt;
    rangeMin += toWideAPInt(termRange->first);
    rangeMax += toWideAPInt(termRange->second);
  }
  std::optional<int64_t> minVal = rangeMin.trySExtValue();
  std::optional<int64_t> maxVal = rangeMax.trySExtValue();
  if (!minVal || !maxVal)
    return std::nullopt;
  return std::make_pair(*minVal, *maxVal);
}

/// Returns the integer bit width of `type` (`64` for `IndexType`), or
/// `std::nullopt` if `type` is not an `IndexType` or signless `IntegerType` of
/// width in `[2, 64]`.
static std::optional<unsigned> getSupportedIndexIntWidth(Type type) {
  unsigned width = 0;
  if (isa<IndexType>(type))
    width = 64;
  else if (auto intType = dyn_cast<IntegerType>(type);
           intType && intType.isSignless())
    width = intType.getWidth();
  else
    return std::nullopt;
  if (width <= 1 || width > 64)
    return std::nullopt;
  return width;
}

/// Returns true if `[lowerBound, upperBound]` fits without wrapping in an
/// `IndexType` or signless `IntegerType` of width in `[2, 64]`, optionally
/// requiring `lowerBound >= 0`.
static bool fitsIndexIntType(Type type, int64_t lowerBound, int64_t upperBound,
                             bool requireNonNegative) {
  std::optional<unsigned> width = getSupportedIndexIntWidth(type);
  if (!width)
    return false;
  if (requireNonNegative && lowerBound < 0)
    return false;
  return llvm::isIntN(*width, lowerBound) && llvm::isIntN(*width, upperBound);
}

/// Adds two separable index expressions, merging unclamped terms on shared IVs.
/// Returns `std::nullopt` on overflow or if two clamped terms share an IV.
static std::optional<SeparableIndexExpr>
addSeparable(const SeparableIndexExpr &lhs, const SeparableIndexExpr &rhs) {
  std::optional<int64_t> sumConst =
      (toWideAPInt(lhs.constant) + toWideAPInt(rhs.constant)).trySExtValue();
  if (!sumConst)
    return std::nullopt;

  SeparableIndexExpr sum;
  sum.constant = *sumConst;
  sum.terms = lhs.terms;
  sum.sawClamp = lhs.sawClamp || rhs.sawClamp;

  for (const SeparableAxisTerm &rhsTerm : rhs.terms) {
    bool merged = false;
    for (size_t termIdx = 0; termIdx < sum.terms.size(); ++termIdx) {
      if (sum.terms[termIdx].inductionVar != rhsTerm.inductionVar)
        continue;
      enzyme::ClampedAffineAxis &lhsAxis = sum.terms[termIdx].axis;
      if (lhsAxis.isClamped() || rhsTerm.axis.isClamped())
        return std::nullopt;
      std::optional<int64_t> sumStride =
          (toWideAPInt(lhsAxis.stride) + toWideAPInt(rhsTerm.axis.stride))
              .trySExtValue();
      std::optional<int64_t> sumOffset =
          (toWideAPInt(lhsAxis.offset) + toWideAPInt(rhsTerm.axis.offset))
              .trySExtValue();
      if (!sumStride || !sumOffset)
        return std::nullopt;
      lhsAxis.stride = *sumStride;
      lhsAxis.offset = *sumOffset;
      if (failed(lhsAxis.normalize()))
        return std::nullopt;
      if (lhsAxis.isConstant()) {
        std::optional<int64_t> mergedConst =
            (toWideAPInt(sum.constant) + toWideAPInt(lhsAxis.offset))
                .trySExtValue();
        if (!mergedConst)
          return std::nullopt;
        sum.constant = *mergedConst;
        sum.terms.erase(sum.terms.begin() + termIdx);
      }
      merged = true;
      break;
    }
    if (!merged)
      sum.terms.push_back(rhsTerm);
  }
  return sum;
}

/// Scales `expr` by `factor`, returning `std::nullopt` on signed 64-bit
/// overflow or invalid axis normalization.
static std::optional<SeparableIndexExpr>
mulSeparable(const SeparableIndexExpr &expr, int64_t factor) {
  if (factor == 0) {
    SeparableIndexExpr zeroExpr = SeparableIndexExpr::fromConst(0);
    zeroExpr.sawClamp = expr.sawClamp;
    return zeroExpr;
  }
  std::optional<int64_t> scaledConst =
      (toWideAPInt(expr.constant) * toWideAPInt(factor)).trySExtValue();
  if (!scaledConst)
    return std::nullopt;

  SeparableIndexExpr product;
  product.constant = *scaledConst;
  product.sawClamp = expr.sawClamp;
  for (const SeparableAxisTerm &term : expr.terms) {
    enzyme::ClampedAffineAxis scaledAxis = term.axis;
    if (failed(scaledAxis.mulConst(factor)))
      return std::nullopt;
    if (scaledAxis.isConstant()) {
      std::optional<int64_t> updatedConst =
          (toWideAPInt(product.constant) + toWideAPInt(scaledAxis.offset))
              .trySExtValue();
      if (!updatedConst)
        return std::nullopt;
      product.constant = *updatedConst;
    } else {
      product.terms.push_back({term.inductionVar, scaledAxis});
    }
  }
  return product;
}

/// Applies an inclusive lower (`isLower`) or upper clamp at `bound` to a
/// constant or single-IV expression, returning `std::nullopt` for multi-IV
/// expressions or on overflow.
static std::optional<SeparableIndexExpr>
clampSeparable(const SeparableIndexExpr &expr, int64_t bound, bool isLower) {
  if (expr.terms.size() > 1)
    return std::nullopt;
  if (expr.terms.empty()) {
    SeparableIndexExpr folded =
        SeparableIndexExpr::fromConst(isLower ? std::max(expr.constant, bound)
                                              : std::min(expr.constant, bound));
    folded.sawClamp = true;
    return folded;
  }
  Value inductionVar = expr.terms[0].inductionVar;
  enzyme::ClampedAffineAxis axis = expr.terms[0].axis;
  if (failed(axis.addConst(expr.constant)))
    return std::nullopt;
  LogicalResult clampStatus =
      isLower ? axis.applyLowerClamp(bound) : axis.applyUpperClamp(bound);
  if (failed(clampStatus))
    return std::nullopt;
  SeparableIndexExpr clamped;
  clamped.sawClamp = true;
  if (axis.isConstant())
    clamped.constant = axis.offset;
  else
    clamped.terms.push_back({inductionVar, axis});
  return clamped;
}

/// Splits a non-negative `expr` into Euclidean quotient and remainder modulo
/// `divisor > 0` by factoring terms divisible by `divisor`. Returns
/// `std::nullopt` unless `quotient >= 0` and `remainder` lies in `[0,
/// divisor)`.
static std::optional<SeparableDivRem>
divRemSeparable(const SeparableIndexExpr &expr, int64_t divisor) {
  if (divisor <= 0)
    return std::nullopt;
  auto exprRange = expr.getRange();
  if (!exprRange || exprRange->first < 0)
    return std::nullopt;

  APInt wideConst = toWideAPInt(expr.constant);
  APInt wideDivisor = toWideAPInt(divisor);
  APInt constQuotAP = llvm::APIntOps::RoundingSDiv(wideConst, wideDivisor,
                                                   APInt::Rounding::DOWN);
  APInt constRemAP = wideConst - constQuotAP * wideDivisor;
  std::optional<int64_t> constQuot = constQuotAP.trySExtValue();
  std::optional<int64_t> constRem = constRemAP.trySExtValue();
  if (!constQuot || !constRem)
    return std::nullopt;

  SeparableIndexExpr quot;
  quot.constant = *constQuot;
  quot.sawClamp = expr.sawClamp;
  SeparableIndexExpr rem;
  rem.constant = *constRem;
  rem.sawClamp = expr.sawClamp;

  for (const SeparableAxisTerm &term : expr.terms) {
    if (auto quotAxis = term.axis.divExact(divisor)) {
      if (quotAxis->isConstant()) {
        std::optional<int64_t> updatedConst =
            (toWideAPInt(quot.constant) + toWideAPInt(quotAxis->offset))
                .trySExtValue();
        if (!updatedConst)
          return std::nullopt;
        quot.constant = *updatedConst;
      } else {
        quot.terms.push_back({term.inductionVar, *quotAxis});
      }
    } else {
      rem.terms.push_back(term);
    }
  }

  auto quotRange = quot.getRange();
  auto remRange = rem.getRange();
  if (!quotRange || !remRange)
    return std::nullopt;
  if (quotRange->first < 0 || remRange->first < 0 ||
      remRange->second >= divisor)
    return std::nullopt;
  return SeparableDivRem{std::move(quot), std::move(rem)};
}

/// Maps an `arith::CmpIPredicate` to a `stablehlo::ComparisonDirection` and
/// sets `isUnsigned` for unsigned comparison predicates.
static stablehlo::ComparisonDirection
toComparisonDirection(arith::CmpIPredicate predicate, bool &isUnsigned) {
  isUnsigned = false;
  switch (predicate) {
  case arith::CmpIPredicate::eq:
    return stablehlo::ComparisonDirection::EQ;
  case arith::CmpIPredicate::ne:
    return stablehlo::ComparisonDirection::NE;
  case arith::CmpIPredicate::slt:
    return stablehlo::ComparisonDirection::LT;
  case arith::CmpIPredicate::sle:
    return stablehlo::ComparisonDirection::LE;
  case arith::CmpIPredicate::sgt:
    return stablehlo::ComparisonDirection::GT;
  case arith::CmpIPredicate::sge:
    return stablehlo::ComparisonDirection::GE;
  case arith::CmpIPredicate::ult:
    isUnsigned = true;
    return stablehlo::ComparisonDirection::LT;
  case arith::CmpIPredicate::ule:
    isUnsigned = true;
    return stablehlo::ComparisonDirection::LE;
  case arith::CmpIPredicate::ugt:
    isUnsigned = true;
    return stablehlo::ComparisonDirection::GT;
  case arith::CmpIPredicate::uge:
    isUnsigned = true;
    return stablehlo::ComparisonDirection::GE;
  }
  llvm_unreachable("unhandled CmpIPredicate");
}

/// Evaluates `affineExpr` over `mapOperands` into a `SeparableIndexExpr`,
/// delegating leaf operand analysis to `analyzeOperand`. Returns `std::nullopt`
/// for unsupported affine operations or overflow.
static std::optional<SeparableIndexExpr>
evalAffineExpr(AffineExpr affineExpr, ValueRange mapOperands, unsigned numDims,
               llvm::function_ref<std::optional<SeparableIndexExpr>(Value)>
                   analyzeOperand) {
  if (auto constExpr = dyn_cast<AffineConstantExpr>(affineExpr))
    return SeparableIndexExpr::fromConst(constExpr.getValue());
  if (auto dimExpr = dyn_cast<AffineDimExpr>(affineExpr))
    return analyzeOperand(mapOperands[dimExpr.getPosition()]);
  if (auto symExpr = dyn_cast<AffineSymbolExpr>(affineExpr))
    return analyzeOperand(mapOperands[numDims + symExpr.getPosition()]);
  auto binExpr = dyn_cast<AffineBinaryOpExpr>(affineExpr);
  if (!binExpr)
    return std::nullopt;
  auto lhs =
      evalAffineExpr(binExpr.getLHS(), mapOperands, numDims, analyzeOperand);
  auto rhs =
      evalAffineExpr(binExpr.getRHS(), mapOperands, numDims, analyzeOperand);
  if (!lhs || !rhs)
    return std::nullopt;
  switch (binExpr.getKind()) {
  case AffineExprKind::Add:
    return addSeparable(*lhs, *rhs);
  case AffineExprKind::Mul:
    if (lhs->terms.empty())
      return mulSeparable(*rhs, lhs->constant);
    if (rhs->terms.empty())
      return mulSeparable(*lhs, rhs->constant);
    return std::nullopt;
  case AffineExprKind::FloorDiv:
  case AffineExprKind::Mod: {
    if (!rhs->terms.empty() || rhs->constant <= 0)
      return std::nullopt;
    auto divRem = divRemSeparable(*lhs, rhs->constant);
    if (!divRem)
      return std::nullopt;
    return binExpr.getKind() == AffineExprKind::FloorDiv ? divRem->quotient
                                                         : divRem->remainder;
  }
  default:
    return std::nullopt;
  }
}

/// Analyzes `value` as a `SeparableIndexExpr` over the parallel IVs in `pc`,
/// memoizing results in `memo` up to a fixed recursion depth. Returns
/// `std::nullopt` if `value` cannot be proven wrap-free and separable.
static std::optional<SeparableIndexExpr>
analyzeSeparableIndex(Value value, const ParallelContext &pc,
                      DenseMap<Value, std::optional<SeparableIndexExpr>> &memo,
                      unsigned depth = 0) {
  if (depth > 32)
    return std::nullopt;
  if (auto it = memo.find(value); it != memo.end())
    return it->second;

  auto cache = [&](std::optional<SeparableIndexExpr> result) {
    memo[value] = result;
    return result;
  };

  for (size_t ivIdx = 0; ivIdx < pc.ivs.size(); ++ivIdx) {
    if (pc.ivs[ivIdx] != value)
      continue;
    InductionVariableRange ivRange = pc.ranges[ivIdx];
    int64_t numIters = ivRange.getNumIters();
    if (ivRange.step <= 0 || numIters < 1)
      return cache(std::nullopt);
    enzyme::ClampedAffineAxis axis{numIters, ivRange.step, ivRange.lb,
                                   std::nullopt, std::nullopt};
    if (failed(axis.normalize()))
      return cache(std::nullopt);
    SeparableIndexExpr expr;
    if (axis.isConstant())
      expr.constant = axis.offset;
    else
      expr.terms.push_back({value, axis});
    return cache(expr);
  }

  APInt constVal;
  if (matchPattern(value, m_ConstantInt(&constVal))) {
    if (constVal.getBitWidth() == 0 || constVal.getBitWidth() > 64)
      return cache(std::nullopt);
    return cache(SeparableIndexExpr::fromConst(constVal.getSExtValue()));
  }

  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return cache(std::nullopt);

  auto checkResult =
      [&](std::optional<SeparableIndexExpr> expr,
          bool requireNonNegative) -> std::optional<SeparableIndexExpr> {
    if (!expr)
      return cache(std::nullopt);
    auto range = expr->getRange();
    if (!range || !fitsIndexIntType(value.getType(), range->first,
                                    range->second, requireNonNegative))
      return cache(std::nullopt);
    return cache(expr);
  };

  if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(defOp)) {
    return checkResult(
        analyzeSeparableIndex(defOp->getOperand(0), pc, memo, depth + 1),
        /*requireNonNegative=*/false);
  }

  if (isa<arith::IndexCastUIOp, arith::ExtUIOp>(defOp)) {
    Value input = defOp->getOperand(0);
    auto inner = analyzeSeparableIndex(input, pc, memo, depth + 1);
    if (!inner)
      return cache(std::nullopt);
    auto range = inner->getRange();
    if (!range || !fitsIndexIntType(input.getType(), range->first,
                                    range->second, /*requireNonNegative=*/true))
      return cache(std::nullopt);
    return checkResult(inner, /*requireNonNegative=*/true);
  }

  if (auto addOp = dyn_cast<arith::AddIOp>(defOp)) {
    auto lhs = analyzeSeparableIndex(addOp.getLhs(), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(addOp.getRhs(), pc, memo, depth + 1);
    if (!lhs || !rhs)
      return cache(std::nullopt);
    return checkResult(addSeparable(*lhs, *rhs), /*requireNonNegative=*/false);
  }

  if (auto subOp = dyn_cast<arith::SubIOp>(defOp)) {
    auto lhs = analyzeSeparableIndex(subOp.getLhs(), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(subOp.getRhs(), pc, memo, depth + 1);
    if (!lhs || !rhs)
      return cache(std::nullopt);
    auto negRhs = mulSeparable(*rhs, -1);
    if (!negRhs)
      return cache(std::nullopt);
    return checkResult(addSeparable(*lhs, *negRhs),
                       /*requireNonNegative=*/false);
  }

  if (auto mulOp = dyn_cast<arith::MulIOp>(defOp)) {
    auto lhs = analyzeSeparableIndex(mulOp.getLhs(), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(mulOp.getRhs(), pc, memo, depth + 1);
    if (!lhs || !rhs)
      return cache(std::nullopt);
    if (lhs->terms.empty()) {
      auto scaled = mulSeparable(*rhs, lhs->constant);
      if (scaled)
        scaled->sawClamp |= lhs->sawClamp;
      return checkResult(scaled, /*requireNonNegative=*/false);
    }
    if (rhs->terms.empty()) {
      auto scaled = mulSeparable(*lhs, rhs->constant);
      if (scaled)
        scaled->sawClamp |= rhs->sawClamp;
      return checkResult(scaled, /*requireNonNegative=*/false);
    }
    return cache(std::nullopt);
  }

  if (auto shlOp = dyn_cast<arith::ShLIOp>(defOp)) {
    std::optional<unsigned> width = getSupportedIndexIntWidth(value.getType());
    if (!width)
      return cache(std::nullopt);
    auto lhs = analyzeSeparableIndex(shlOp.getLhs(), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(shlOp.getRhs(), pc, memo, depth + 1);
    if (!lhs || !rhs || !rhs->terms.empty() || rhs->constant < 0 ||
        rhs->constant >= 63 || rhs->constant >= static_cast<int64_t>(*width))
      return cache(std::nullopt);
    auto scaled = mulSeparable(*lhs, int64_t{1} << rhs->constant);
    if (scaled)
      scaled->sawClamp |= rhs->sawClamp;
    return checkResult(scaled, /*requireNonNegative=*/false);
  }

  if (auto applyOp = dyn_cast<affine::AffineApplyOp>(defOp)) {
    AffineMap map = applyOp.getAffineMap();
    if (map.getNumResults() != 1)
      return cache(std::nullopt);
    auto analyzeOperand = [&](Value operand) {
      return analyzeSeparableIndex(operand, pc, memo, depth + 1);
    };
    return checkResult(evalAffineExpr(map.getResult(0),
                                      applyOp.getMapOperands(),
                                      map.getNumDims(), analyzeOperand),
                       /*requireNonNegative=*/false);
  }

  if (isa<arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(
          defOp)) {
    bool isLower = isa<arith::MaxSIOp, arith::MaxUIOp>(defOp);
    bool isUnsigned = isa<arith::MaxUIOp, arith::MinUIOp>(defOp);
    auto lhs = analyzeSeparableIndex(defOp->getOperand(0), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(defOp->getOperand(1), pc, memo, depth + 1);
    if (!lhs || !rhs)
      return cache(std::nullopt);
    if (isUnsigned) {
      auto lhsRange = lhs->getRange();
      auto rhsRange = rhs->getRange();
      if (!lhsRange || !rhsRange ||
          !fitsIndexIntType(value.getType(), lhsRange->first, lhsRange->second,
                            /*requireNonNegative=*/true) ||
          !fitsIndexIntType(value.getType(), rhsRange->first, rhsRange->second,
                            /*requireNonNegative=*/true))
        return cache(std::nullopt);
    }
    if (lhs->terms.empty())
      return checkResult(clampSeparable(*rhs, lhs->constant, isLower),
                         isUnsigned);
    if (rhs->terms.empty())
      return checkResult(clampSeparable(*lhs, rhs->constant, isLower),
                         isUnsigned);
    return cache(std::nullopt);
  }

  if (auto selOp = dyn_cast<arith::SelectOp>(defOp)) {
    auto cmpOp = selOp.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmpOp)
      return cache(std::nullopt);
    bool isUnsigned = false;
    stablehlo::ComparisonDirection cmpDir =
        toComparisonDirection(cmpOp.getPredicate(), isUnsigned);

    auto lhsExpr = analyzeSeparableIndex(cmpOp.getLhs(), pc, memo, depth + 1);
    auto rhsExpr = analyzeSeparableIndex(cmpOp.getRhs(), pc, memo, depth + 1);
    auto trueExpr =
        analyzeSeparableIndex(selOp.getTrueValue(), pc, memo, depth + 1);
    auto falseExpr =
        analyzeSeparableIndex(selOp.getFalseValue(), pc, memo, depth + 1);
    if (!lhsExpr || !rhsExpr || !trueExpr || !falseExpr)
      return cache(std::nullopt);

    auto lhsRange = lhsExpr->getRange();
    auto rhsRange = rhsExpr->getRange();
    if (!lhsRange || !rhsRange ||
        !fitsIndexIntType(cmpOp.getLhs().getType(), lhsRange->first,
                          lhsRange->second, isUnsigned) ||
        !fitsIndexIntType(cmpOp.getRhs().getType(), rhsRange->first,
                          rhsRange->second, isUnsigned))
      return cache(std::nullopt);

    Value commonIV = nullptr;
    int64_t numIters = 1;
    for (const SeparableIndexExpr *operandExpr :
         {&*lhsExpr, &*rhsExpr, &*trueExpr, &*falseExpr}) {
      if (operandExpr->terms.size() > 1)
        return cache(std::nullopt);
      if (operandExpr->terms.size() == 1) {
        if (!commonIV) {
          commonIV = operandExpr->terms[0].inductionVar;
          numIters = operandExpr->terms[0].axis.numIters;
        } else if (commonIV != operandExpr->terms[0].inductionVar) {
          return cache(std::nullopt);
        }
      }
    }

    auto toAxis = [&](const SeparableIndexExpr &operandExpr)
        -> std::optional<enzyme::ClampedAffineAxis> {
      if (operandExpr.terms.empty())
        return enzyme::ClampedAffineAxis::constant(operandExpr.constant,
                                                   numIters);
      enzyme::ClampedAffineAxis axis = operandExpr.terms[0].axis;
      if (failed(axis.addConst(operandExpr.constant)))
        return std::nullopt;
      return axis;
    };
    auto lhsAxis = toAxis(*lhsExpr);
    auto rhsAxis = toAxis(*rhsExpr);
    auto trueAxis = toAxis(*trueExpr);
    auto falseAxis = toAxis(*falseExpr);
    if (!lhsAxis || !rhsAxis || !trueAxis || !falseAxis)
      return cache(std::nullopt);

    auto matched = enzyme::matchClampedAffineSelect(
        numIters, *lhsAxis, *rhsAxis, cmpDir, *trueAxis, *falseAxis);
    if (!matched)
      return cache(std::nullopt);

    SeparableIndexExpr result;
    result.sawClamp = true;
    if (matched->isConstant()) {
      result.constant = matched->offset;
    } else {
      assert(commonIV && "non-constant matched select requires an IV");
      result.terms.push_back({commonIV, *matched});
    }
    return checkResult(result, /*requireNonNegative=*/false);
  }

  if (isa<arith::DivUIOp, arith::RemUIOp, arith::DivSIOp, arith::RemSIOp>(
          defOp)) {
    bool isDiv = isa<arith::DivUIOp, arith::DivSIOp>(defOp);
    bool isUnsigned = isa<arith::DivUIOp, arith::RemUIOp>(defOp);
    auto lhs = analyzeSeparableIndex(defOp->getOperand(0), pc, memo, depth + 1);
    auto rhs = analyzeSeparableIndex(defOp->getOperand(1), pc, memo, depth + 1);
    if (!lhs || !rhs || !rhs->terms.empty() || rhs->constant <= 0)
      return cache(std::nullopt);
    auto lhsRange = lhs->getRange();
    if (!lhsRange ||
        !fitsIndexIntType(value.getType(), lhsRange->first, lhsRange->second,
                          /*requireNonNegative=*/true) ||
        !fitsIndexIntType(value.getType(), rhs->constant, rhs->constant,
                          /*requireNonNegative=*/true))
      return cache(std::nullopt);
    auto divRem = divRemSeparable(*lhs, rhs->constant);
    if (!divRem)
      return cache(std::nullopt);
    return checkResult(isDiv ? divRem->quotient : divRem->remainder,
                       isUnsigned);
  }

  return cache(std::nullopt);
}

/// Raises a `memref.load` with at least one clamped-affine index expression to
/// `emitClampedAxesView` + reshape, avoiding `stablehlo.gather` fallback.
static Value
tryEmitClampedAffineLoad(Location loc, Value mappedMemref,
                         memref::LoadOp loadOp, OpBuilder &builder,
                         llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                         const ParallelContext &pc) {
  auto memTy = dyn_cast<RankedTensorType>(mappedMemref.getType());
  if (!memTy || !memTy.hasStaticShape())
    return nullptr;

  SmallVector<Value> axisIVs;
  SmallVector<enzyme::ClampedAffineAxis> axes;
  SmallPtrSet<Value, 4> usedIVs;

  // Prepend lane dimensions if `memref` is a lane-private scratch allocation.
  if (auto it = maps.find(loadOp.getMemref()); it != maps.end()) {
    for (Value laneIV : it->second.getOperands()) {
      int64_t ivPos = -1;
      for (size_t ivIdx = 0; ivIdx < pc.ivs.size(); ++ivIdx) {
        if (pc.ivs[ivIdx] == laneIV) {
          ivPos = static_cast<int64_t>(ivIdx);
          break;
        }
      }
      if (ivPos < 0)
        return nullptr;
      int64_t numIters = pc.ranges[ivPos].getNumIters();
      if (numIters < 1 || !usedIVs.insert(laneIV).second)
        return nullptr;
      axisIVs.push_back(laneIV);
      axes.push_back(enzyme::ClampedAffineAxis{numIters, 1, 0, std::nullopt,
                                               std::nullopt});
    }
  }

  DenseMap<Value, std::optional<SeparableIndexExpr>> memo;
  bool anySawClamp = false;
  for (Value idx : loadOp.getIndices()) {
    auto expr = analyzeSeparableIndex(idx, pc, memo);
    if (!expr || expr->terms.size() > 1)
      return nullptr;
    anySawClamp |= expr->sawClamp;
    if (expr->terms.empty()) {
      axisIVs.push_back(nullptr);
      axes.push_back(enzyme::ClampedAffineAxis::constant(expr->constant));
    } else {
      Value inductionVar = expr->terms[0].inductionVar;
      enzyme::ClampedAffineAxis axis = expr->terms[0].axis;
      if (failed(axis.addConst(expr->constant)))
        return nullptr;
      if (axis.isConstant()) {
        axisIVs.push_back(nullptr);
        axes.push_back(axis);
      } else {
        if (!usedIVs.insert(inductionVar).second)
          return nullptr;
        axisIVs.push_back(inductionVar);
        axes.push_back(axis);
      }
    }
  }

  // Only handle clamped loads so unclamped raising stays unchanged.
  if (!anySawClamp || static_cast<int64_t>(axes.size()) != memTy.getRank())
    return nullptr;

  Value view = enzyme::emitClampedAxesView(builder, loc, mappedMemref, axes);
  if (!view)
    return nullptr;

  SmallVector<int64_t> dynShape;
  SmallVector<Value> dynIVs;
  ArrayRef<int64_t> viewShape =
      cast<RankedTensorType>(view.getType()).getShape();
  for (size_t dim = 0; dim < axes.size(); ++dim) {
    if (axisIVs[dim] && !axes[dim].isConstant()) {
      dynShape.push_back(viewShape[dim]);
      dynIVs.push_back(axisIVs[dim]);
    }
  }

  Value result = stablehlo::ReshapeOpCreate(builder, loc, view, dynShape);
  affine::AffineValueMap outputMap(
      AffineMap::getMultiDimIdentityMap(dynIVs.size(), loc.getContext()),
      dynIVs);
  auto recorded = maps.find(result);
  if (recorded != maps.end() &&
      (recorded->second.getAffineMap() != outputMap.getAffineMap() ||
       recorded->second.getOperands() != outputMap.getOperands())) {
    result =
        stablehlo::ReshapeOp::create(builder, loc, result.getType(), result);
  }
  maps[result] = outputMap;
  return result;
}

static Value emitLoadAsGather(
    Location loc, Value mappedMemref, ValueRange lIndices, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  SmallVector<int64_t> sliceSizes(lIndices.size(), 1);
  SmallVector<int64_t> startIndexMap;
  for (int64_t i = 0, e = lIndices.size(); i < e; ++i)
    startIndexMap.push_back(i);

  SmallVector<int64_t> outputShape;
  SmallVector<Value> ivs;

  Value indices = buildGatherScatterIndices(loc, lIndices, builder, maps, ivs,
                                            outputShape, pc);
  if (!indices)
    return nullptr;

  // The grid axes of `indices` act as implicit batch dimensions, so the
  // gather result directly has shape `outputShape`.
  Value res =
      stablehlo::GatherOp::create(builder, loc, mappedMemref, indices,
                                  stablehlo::GatherDimensionNumbersAttr::get(
                                      loc.getContext(),
                                      /*offsetDims*/ {},
                                      /*collapsedSliceDims*/ startIndexMap,
                                      /*operandBatchingDims*/ {},
                                      /*startIndicesBatchingDims*/ {},
                                      /*startIndexMap*/ startIndexMap,
                                      /*indexVectorDim*/
                                      (int64_t)outputShape.size()),
                                  sliceSizes);

  affine::AffineValueMap outputMap(
      AffineMap::getMultiDimIdentityMap(ivs.size(), loc.getContext()), ivs);

  maps[res] = outputMap;

  return res;
}

static Value
emitStoreAsScatter(Location loc, Value update, Value input, ValueRange sIndices,
                   OpBuilder &builder,
                   llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                   const ParallelContext &pc, bool accumulate = false) {
  if (!maps.count(update))
    return nullptr;
  affine::AffineValueMap updateValueMap = maps.lookup(update);

  auto expandedUpdateMap =
      expandAffineValueMap(update, updateValueMap, builder, pc);
  if (failed(expandedUpdateMap))
    return nullptr;
  updateValueMap = *expandedUpdateMap;
  maps[update] = updateValueMap;

  auto UTy = cast<RankedTensorType>(update.getType());

  // Build the scatter indices the same way the gather path does: one grid axis
  // per distinct induction variable, so an IV that indexes several memref
  // dimensions reuses a single axis instead of forming a cartesian product.
  SmallVector<Value> ivs;
  SmallVector<int64_t> gridShape;
  Value indices = buildGatherScatterIndices(loc, sIndices, builder, maps, ivs,
                                            gridShape, pc);
  if (!indices)
    return nullptr;

  SmallVector<int64_t> scatterDimsToOperandDims;
  for (int64_t i = 0, e = sIndices.size(); i < e; ++i)
    scatterDimsToOperandDims.push_back(i);

  // Map each dimension of the stored value to the grid axis of the induction
  // variable that indexes it. Grid axes not targeted by any update dimension
  // are broadcast across (the stored value is constant along them).
  SmallVector<int64_t> broadcastDims(UTy.getShape().size(), -1);
  for (auto [updateIdx, E] :
       llvm::enumerate(updateValueMap.getAffineMap().getResults())) {
    Value updateIV = getIVForExpr(updateValueMap, E);
    for (auto [k, iv] : llvm::enumerate(ivs)) {
      if (iv == updateIV) {
        broadcastDims[updateIdx] = (int64_t)k;
        break;
      }
    }
  }

  // A value varying along an axis the store indices do not cover is a racy
  // write. With no mask along the axis, lane 0 is a sound refinement; with a
  // mask covering the update's space, pick any admitted lane's value.
  {
    SmallVector<int64_t> raceDims;
    for (auto [updateIdx, dim] : llvm::enumerate(broadcastDims))
      if (dim == -1)
        raceDims.push_back((int64_t)updateIdx);
    if (!raceDims.empty()) {
      emitWarning(loc) << "racy store: the stored value varies along a "
                          "parallel axis the destination does not index; "
                          "raising one lane's write";
      bool maskVaries = false;
      if (pc.mask) {
        affine::AffineValueMap mm = maps.lookup(pc.mask);
        for (int64_t ri : raceDims) {
          Value riv = getIVForExpr(updateValueMap,
                                   updateValueMap.getAffineMap().getResult(ri));
          for (auto E : mm.getAffineMap().getResults())
            if (getIVForExpr(mm, E) == riv)
              maskVaries = true;
        }
      }
      Value newUpdate;
      if (!maskVaries) {
        SmallVector<int64_t> starts(UTy.getRank(), 0);
        SmallVector<int64_t> limits(UTy.getShape().begin(),
                                    UTy.getShape().end());
        SmallVector<int64_t> ones(UTy.getRank(), 1);
        for (int64_t ri : raceDims)
          limits[ri] = 1;
        newUpdate = stablehlo::SliceOpCreate(builder, loc, update, starts,
                                             limits, ones);
        SmallVector<int64_t> keptShape;
        SmallVector<AffineExpr> keptExprs;
        SmallVector<int64_t> keptBroadcastDims;
        for (auto [updateIdx, dim] : llvm::enumerate(broadcastDims)) {
          if (llvm::is_contained(raceDims, (int64_t)updateIdx))
            continue;
          keptShape.push_back(UTy.getShape()[updateIdx]);
          keptExprs.push_back(
              updateValueMap.getAffineMap().getResult(updateIdx));
          keptBroadcastDims.push_back(dim);
        }
        update = stablehlo::ReshapeOpCreate(builder, loc, newUpdate, keptShape);
        updateValueMap = affine::AffineValueMap(
            AffineMap::get(updateValueMap.getAffineMap().getNumDims(),
                           updateValueMap.getAffineMap().getNumSymbols(),
                           keptExprs, loc.getContext()),
            updateValueMap.getOperands());
        updateValueMap.composeSimplifyAndCanonicalize();
        broadcastDims.assign(keptBroadcastDims.begin(),
                             keptBroadcastDims.end());
      } else {
        // The mask can span axes the update lacks: work in their union.
        Value mAligned = pc.mask;
        Value updAligned = update;
        affine::AffineValueMap mm = maps.lookup(pc.mask);
        auto aligned = alignMemoryAccess(mAligned, mm, updAligned,
                                         updateValueMap, builder, pc);
        if (failed(aligned))
          return nullptr;
        affine::AffineValueMap unionMap = *aligned;
        auto AT = cast<RankedTensorType>(updAligned.getType());
        if (mAligned.getType() !=
            RankedTensorType::get(AT.getShape(), builder.getI1Type()))
          return nullptr;
        // Reduce every union axis the scatter grid does not carry; a unit
        // axis (no IV) reduces harmlessly too.
        SmallVector<int64_t> unionRace;
        SmallVector<int64_t> keptShape;
        SmallVector<AffineExpr> keptExprs;
        SmallVector<int64_t> keptBroadcastDims;
        for (auto [i, E] :
             llvm::enumerate(unionMap.getAffineMap().getResults())) {
          Value uiv = getIVForExpr(unionMap, E);
          int64_t gridAxis = -1;
          for (auto [k, giv] : llvm::enumerate(ivs))
            if (giv == uiv)
              gridAxis = (int64_t)k;
          if (uiv && gridAxis != -1) {
            keptShape.push_back(AT.getShape()[i]);
            keptExprs.push_back(E);
            keptBroadcastDims.push_back(gridAxis);
          } else {
            unionRace.push_back((int64_t)i);
          }
        }
        if (unionRace.empty())
          return nullptr;
        auto elemTy = RankedTensorType::get({}, AT.getElementType());
        auto boolTy = RankedTensorType::get({}, builder.getI1Type());
        Value zeroInit = stablehlo::ConstantOp::create(
            builder, loc, elemTy, cast<ElementsAttr>(makeAttr(elemTy, 0)));
        Value falseInit = stablehlo::ConstantOp::create(
            builder, loc, boolTy,
            SplatElementsAttr::get(boolTy, builder.getBoolAttr(false)));
        auto reduce = stablehlo::ReduceOp::create(
            builder, loc, ValueRange{updAligned, mAligned},
            ValueRange{zeroInit, falseInit},
            builder.getDenseI64ArrayAttr(unionRace));
        {
          Block *rb = new Block();
          reduce.getBody().push_back(rb);
          Value av = rb->addArgument(elemTy, loc);
          Value am = rb->addArgument(boolTy, loc);
          Value bv = rb->addArgument(elemTy, loc);
          Value bm = rb->addArgument(boolTy, loc);
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToStart(rb);
          Value v = stablehlo::SelectOp::create(builder, loc, am, av, bv);
          Value m = stablehlo::OrOp::create(builder, loc, am, bm);
          stablehlo::ReturnOp::create(builder, loc, ValueRange{v, m});
        }
        update = stablehlo::ReshapeOpCreate(builder, loc, reduce.getResult(0),
                                            keptShape);
        updateValueMap = affine::AffineValueMap(
            AffineMap::get(unionMap.getAffineMap().getNumDims(),
                           unionMap.getAffineMap().getNumSymbols(), keptExprs,
                           loc.getContext()),
            unionMap.getOperands());
        updateValueMap.composeSimplifyAndCanonicalize();
        broadcastDims.assign(keptBroadcastDims.begin(),
                             keptBroadcastDims.end());
      }
      maps[update] = updateValueMap;
      UTy = cast<RankedTensorType>(update.getType());
    }
  }
  if (llvm::any_of(broadcastDims, [](int64_t dim) { return dim == -1; })) {
    return nullptr;
  }

  // Align update to the store indices grid; the grid axes act as implicit
  // batch dimensions of the scatter.
  update = stablehlo::BroadcastInDimOpCreate(builder, loc, update, gridShape,
                                             broadcastDims);

  if (pc.mask) {
    // Broadcast the mask from its IV-space to the update's grid shape. A
    // mask axis over an IV the store does not index or-reduces away first:
    // the update is already known invariant along it (a variant update
    // bailed above), so the store happens when any lane's mask is set.
    Value mask = pc.mask;
    affine::AffineValueMap maskMap = maps.lookup(mask);
    SmallVector<int64_t> maskBroadcastDims;
    SmallVector<int64_t> maskReduceDims;
    for (auto [mi, E] : llvm::enumerate(maskMap.getAffineMap().getResults())) {
      Value maskIV = getIVForExpr(maskMap, E);
      bool onGrid = false;
      for (auto [k, iv] : llvm::enumerate(ivs)) {
        if (iv == maskIV) {
          maskBroadcastDims.push_back((int64_t)k);
          onGrid = true;
          break;
        }
      }
      if (!onGrid)
        maskReduceDims.push_back((int64_t)mi);
    }
    if (!maskReduceDims.empty()) {
      auto boolTy = RankedTensorType::get({}, builder.getI1Type());
      Value initFalse = stablehlo::ConstantOp::create(
          builder, loc, boolTy,
          SplatElementsAttr::get(boolTy, builder.getBoolAttr(false)));
      auto reduce = stablehlo::ReduceOp::create(
          builder, loc, ValueRange{mask}, ValueRange{initFalse},
          builder.getDenseI64ArrayAttr(maskReduceDims));
      Block *body = new Block();
      reduce.getBody().push_back(body);
      body->addArgument(boolTy, loc);
      body->addArgument(boolTy, loc);
      {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(body);
        Value ored = stablehlo::OrOp::create(builder, loc, body->getArgument(0),
                                             body->getArgument(1));
        stablehlo::ReturnOp::create(builder, loc, ored);
      }
      mask = reduce.getResult(0);
    }
    auto gridTy = cast<RankedTensorType>(update.getType());
    auto maskGridTy =
        RankedTensorType::get(gridTy.getShape(), builder.getI1Type());
    Value broadcastedMask = stablehlo::BroadcastInDimOpCreate(
        builder, loc, mask, maskGridTy.getShape(), maskBroadcastDims);

    // A masked-out lane must not write at all: its index expression is
    // unconstrained and can collide with a live lane's slot, and scatter
    // applies duplicate indices in unspecified order. Send dead lanes out
    // of bounds — the scatter drops those updates.
    auto idxTy = cast<RankedTensorType>(indices.getType());
    Value minusOne = stablehlo::ConstantOp::create(
        builder, loc, idxTy,
        SplatElementsAttr::get(
            idxTy, builder.getIntegerAttr(idxTy.getElementType(), -1)));
    auto idxMaskTy =
        RankedTensorType::get(idxTy.getShape(), builder.getI1Type());
    SmallVector<int64_t> idxMaskDims;
    for (int64_t k = 0, e = (int64_t)gridShape.size(); k < e; ++k)
      idxMaskDims.push_back(k);
    Value idxMask = stablehlo::BroadcastInDimOp::create(
        builder, loc, idxMaskTy, broadcastedMask, idxMaskDims);
    indices =
        stablehlo::SelectOp::create(builder, loc, idxMask, indices, minusOne);
  }

  auto Ty = cast<RankedTensorType>(input.getType());
  stablehlo::ScatterOp scatter = stablehlo::ScatterOp::create(
      builder, loc, llvm::ArrayRef<Type>{Ty}, ValueRange{input}, indices,
      ValueRange{update},
      stablehlo::ScatterDimensionNumbersAttr::get(
          loc.getContext(),
          /*updateWindowDims*/ {},
          /*insertedWindowDims*/ scatterDimsToOperandDims,
          /*inputBatchingDims*/ {},
          /*scatterIndicesBatchingDims*/ {},
          /*scatterDimsToOperandDims*/ scatterDimsToOperandDims,
          /*indexVectorDim*/ (int64_t)gridShape.size()),
      /*indicesAreSorted*/ false,
      // With a mask, masked-out positions scatter orig back at potentially
      // repeated indices — uniqueness can only be claimed without a mask; an
      // accumulating scatter's colliding indices are the whole point.
      /*uniqueIndices*/ !pc.mask && !accumulate);
  Value res = scatter.getResult(0);

  Block *updateBody = new Block();
  scatter.getUpdateComputation().push_back(updateBody);

  auto unrankedTy = RankedTensorType::get(
      {}, cast<RankedTensorType>(update.getType()).getElementType());
  Value currentInBody = updateBody->addArgument(unrankedTy, loc);
  Value updateInBody = updateBody->addArgument(unrankedTy, loc);

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(updateBody);
    Value out = updateInBody;
    if (accumulate) {
      // An atomic add raises as a combining scatter: adds commute (up to
      // rounding, exactly like the atomic), so application order is
      // irrelevant.
      out = stablehlo::AddOp::create(builder, loc, currentInBody, updateInBody);
    }
    stablehlo::ReturnOp::create(builder, loc, out);
  }

  return res;
}

static LogicalResult tryRaisingForOpToStableHLOUnroll(
    affine::AffineForOp forOp, IRMapping &mapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {

  stablehlo::WhileOp whileOp;
  SmallVector<Value> carriedBuffers;
  if (tryRaisingForOpToStableHLOWhile(forOp, mapping, builder, maps, pc,
                                      &whileOp, &carriedBuffers)
          .failed()) {
    return failure();
  }

  unsigned numIterArgs = forOp.getNumRegionIterArgs();
  SmallVector<affine::AffineValueMap> resMaps;
  resMaps.reserve(forOp.getNumResults());
  for (unsigned i = 0, e = forOp.getNumResults(); i < e; ++i)
    resMaps.push_back(maps.lookup(whileOp.getResult(1 + i)));

  SmallVector<Value> erasedValues;
  whileOp->walk([&](Operation *op) {
    llvm::append_range(erasedValues, op->getResults());
    for (Region &region : op->getRegions())
      for (Block &block : region)
        llvm::append_range(erasedValues, block.getArguments());
  });

  IRRewriter rewriter(builder);
  rewriter.setInsertionPoint(whileOp);
  SmallVector<Value> results;
  if (failed(unrollWhileOp(whileOp, rewriter, /*maxNumIterations=*/-1,
                           /*maxOperationThreshold=*/-1, &results))) {
    return failure();
  }

  for (Value value : erasedValues)
    maps.erase(value);

  for (auto [i, forRes] : llvm::enumerate(forOp.getResults())) {
    mapping.map(forRes, results[1 + i]);
    maps[results[1 + i]] = resMaps[i];
  }

  for (auto [i, memref] : llvm::enumerate(carriedBuffers))
    mapping.map(memref, results[1 + numIterArgs + i]);
  return success();
}

// compares the two AffineValueMap and return whether they are aligned
// under their respective dynamic dimensions. that is:
//
//  - they depend on the same induction variables
//  - they have the same number of results
//  - each result depending on the same induction variable as the corresponding
//    result in the other map (up to a constant offset).
//  - up to a permutation can be applied.
//
//  it returns the permutation to apply to a in order to align to b.
//
static std::optional<SmallVector<int64_t>>
memoryEquivalentPermutation(const affine::AffineValueMap &aIn,
                            const affine::AffineValueMap &bIn) {
  // Dims that appear in no result do not affect the laid-out memory (an
  // eliminated unit axis leaves its dim behind); canonicalize them away so
  // equivalent maps compare equal.
  auto canonicalize = [](const affine::AffineValueMap &m) {
    AffineMap map = m.getAffineMap();
    SmallVector<Value> ops(m.getOperands().begin(), m.getOperands().end());
    affine::canonicalizeMapAndOperands(&map, &ops);
    return affine::AffineValueMap(map, ops);
  };
  affine::AffineValueMap a = canonicalize(aIn), b = canonicalize(bIn);
  SmallVector<int64_t> perm(a.getNumResults(), -1);

  auto amap = a.getAffineMap(), bmap = b.getAffineMap();

  if (amap.getNumDims() != bmap.getNumDims() ||
      amap.getNumSymbols() != bmap.getNumSymbols() ||
      amap.getNumResults() != bmap.getNumResults())
    return std::nullopt;

  for (auto EA : amap.getResults()) {
    if (EA.isSymbolicOrConstant())
      return std::nullopt;

    auto apos = getIVPos(a, EA);
    auto aiv = a.getOperand(apos);

    AffineExpr EB = nullptr;
    unsigned bpos;
    for (auto EBB : bmap.getResults()) {
      bpos = getIVPos(b, EBB);

      if (b.getOperand(bpos) == aiv) {
        EB = EBB;
        break;
      }
    }

    if (!EB)
      return std::nullopt;

    perm[bpos] = apos;
    EB = EB.replace(mlir::getAffineDimExpr(bpos, aiv.getContext()),
                    mlir::getAffineDimExpr(apos, aiv.getContext()));
    AffineExpr E = EA - EB;
    if (!E.isSymbolicOrConstant())
      return std::nullopt;
  }

  if (!perm.empty() && llvm::any_of(perm, [](int64_t d) { return d == -1; }))
    return std::nullopt;

  return {perm};
}

static LogicalResult tryRaisingForOpToStableHLOWhile(
    affine::AffineForOp forOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc,
    stablehlo::WhileOp *createdWhileOp,
    SmallVectorImpl<Value> *carriedBuffers) {
  IRMapping mapping = parentMapping;

  Value iv = forOp.getInductionVar();

  auto ET = builder.getI64Type();
  auto TT = RankedTensorType::get({}, ET);
  auto wloc = rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo);

  auto makeConst = [&](int64_t v) -> Value {
    return stablehlo::ConstantOp::create(
        builder, wloc, TT,
        SplatElementsAttr::get(TT,
                               ArrayRef<Attribute>(IntegerAttr::get(ET, v))));
  };

  Value lb, ub;
  if (forOp.hasConstantBounds()) {
    lb = makeConst(forOp.getConstantLowerBound());
    ub = makeConst(forOp.getConstantUpperBound());
  } else {
    // A while iterates however many times the bounds say at runtime, so the
    // bounds only need to be evaluated as scalars: a lower bound is the max
    // of its results, an upper bound the min.
    auto evalBound = [&](AffineMap map, ValueRange operands,
                         bool isUpper) -> Value {
      Value acc;
      for (AffineExpr expr : map.getResults()) {
        auto expanded = expandAffineExpr(builder, wloc, expr, operands, mapping,
                                         maps, map.getNumDims(), pc);
        if (failed(expanded))
          return nullptr;
        auto [val, avm] = *expanded;
        auto vt = dyn_cast<RankedTensorType>(val.getType());
        if (!vt || vt.getRank() != 0)
          return nullptr;
        if (vt.getElementType() != ET)
          val = stablehlo::ConvertOp::create(builder, wloc, TT, val);
        acc = !acc ? val
                   : (isUpper ? (Value)stablehlo::MinOp::create(builder, wloc,
                                                                acc, val)
                              : (Value)stablehlo::MaxOp::create(builder, wloc,
                                                                acc, val));
      }
      return acc;
    };
    lb = evalBound(forOp.getLowerBoundMap(), forOp.getLowerBoundOperands(),
                   /*isUpper=*/false);
    ub = evalBound(forOp.getUpperBoundMap(), forOp.getUpperBoundOperands(),
                   /*isUpper=*/true);
    if (!lb || !ub)
      return failure();
  }
  Value step = makeConst(forOp.getStepAsInt());

  Block *entryBlock = getRaisedEntryBlock(forOp);

  Block *cond = new Block(), *body = new Block();
  Value ivInCond = cond->addArgument(
      TT, rewriteLocation(iv.getLoc(), pc.options.strip_llvm_debuginfo));
  Value ivInBody = body->addArgument(
      TT, rewriteLocation(iv.getLoc(), pc.options.strip_llvm_debuginfo));

  SmallVector<Value> inits;
  inits.push_back(lb);

  for (auto [init, iterArg] :
       llvm::zip(forOp.getInits(), forOp.getRegionIterArgs())) {
    auto TT = pc.getTensorType(init.getType());
    cond->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    Value iterArgInBody = body->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    auto tensorInit = mapping.lookupOrNull(init);
    if (!tensorInit || !maps.count(tensorInit))
      return failure();
    auto broadcastInit =
        expandAndBroadcast(builder, tensorInit, maps.lookup(tensorInit), pc);
    if (!broadcastInit)
      return failure();
    inits.push_back(broadcastInit->v);
    mapping.map(iterArg, iterArgInBody);
    maps[iterArgInBody] = broadcastInit->avm;
  }

  // Every buffer written in the body must be loop-carried, or its mapping
  // after the loop would point into the body. That is the entry block's
  // arguments plus any other outside-defined buffer the body touches
  // (e.g. a raised memref.alloca).
  SmallVector<Value> buffers(entryBlock->getArguments().begin(),
                             entryBlock->getArguments().end());
  {
    llvm::SmallPtrSet<Value, 8> seen(buffers.begin(), buffers.end());
    forOp.getBody()->walk([&](Operation *innerOp) {
      for (Value v : innerOp->getOperands())
        if (isa<MemRefType>(v.getType()) && mapping.contains(v) &&
            !forOp->isAncestor(v.getParentRegion()->getParentOp()) &&
            seen.insert(v).second)
          buffers.push_back(v);
    });
  }

  if (carriedBuffers)
    carriedBuffers->assign(buffers.begin(), buffers.end());

  for (auto memref : buffers) {
    Value mappedMemref = mapping.lookup(memref);
    inits.push_back(mappedMemref);

    cond->addArgument(mappedMemref.getType(),
                      rewriteLocation(mappedMemref.getLoc(),
                                      pc.options.strip_llvm_debuginfo));
    Value memrefInBody =
        body->addArgument(mappedMemref.getType(),
                          rewriteLocation(mappedMemref.getLoc(),
                                          pc.options.strip_llvm_debuginfo));
    mapping.map(memref, memrefInBody);
  }

  auto whileOp = stablehlo::WhileOp::create(
      builder, rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo),
      inits);

  whileOp->getRegion(0).push_back(cond);
  whileOp->getRegion(1).push_back(body);

  // A loop peeled off a parallel axis stays a parallel axis: iterations are
  // independent, which downstream passes may use without reanalyzing.
  if (forOp->hasAttr("enzymexla.parallel"))
    whileOp->setAttr("enzymexla.parallel", builder.getUnitAttr());

  if (createdWhileOp)
    *createdWhileOp = whileOp;

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    Value cond = stablehlo::CompareOp::create(
        builder,
        rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo),
        ivInCond, ub, stablehlo::ComparisonDirection::LT);
    stablehlo::ReturnOp::create(
        builder,
        rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo), cond);
  }
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);

    mapping.map(iv, ivInBody);
    maps[ivInBody] =
        affine::AffineValueMap(AffineMap::get(forOp->getContext()), {});

    for (auto &innerOp : forOp.getBody()->without_terminator()) {
      if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, pc)
              .failed())
        return failure();
    }

    Value newIvInBody = stablehlo::AddOp::create(
        builder,
        rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo),
        ivInBody, step);

    SmallVector<Value> loopCarried = {newIvInBody};
    for (auto [iterArg, yieldedIterArgs] :
         llvm::zip(forOp.getRegionIterArgs(),
                   forOp.getBody()->getTerminator()->getOperands())) {

      Value raisedYieldedIterArg = mapping.lookupOrNull(yieldedIterArgs);
      Value raisedIterArg = mapping.lookupOrNull(iterArg);
      if (!raisedYieldedIterArg || !raisedIterArg)
        return failure();

      if (!maps.count(raisedYieldedIterArg) || !maps.count(raisedIterArg))
        return failure();
      if (!broadcastYieldToCarried(raisedYieldedIterArg, raisedIterArg, builder,
                                   maps, pc))
        return failure();
      auto perm = memoryEquivalentPermutation(maps.lookup(raisedYieldedIterArg),
                                              maps.lookup(raisedIterArg));

      if (!perm.has_value()) {
        // Leave the abandoned while in place: raised values in `maps` may
        // reference its body, and the failed function is discarded whole.
        return failure();
      }

      if (!std::is_sorted(perm->begin(), perm->end()))
        raisedYieldedIterArg =
            stablehlo::TransposeOpCreate(builder, raisedYieldedIterArg.getLoc(),
                                         raisedYieldedIterArg, *perm);

      loopCarried.push_back(raisedYieldedIterArg);
    }

    for (auto memref : buffers)
      loopCarried.push_back(mapping.lookup(memref));
    stablehlo::ReturnOp::create(
        builder,
        rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo),
        loopCarried);
  }

  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref,
                whileOp.getResult(i + 1 + forOp.getNumRegionIterArgs()));
  for (auto [forRes, forIterArg, whileRes] :
       llvm::zip(forOp.getResults(), forOp.getRegionIterArgs(),
                 llvm::drop_begin(whileOp.getResults()))) {
    mapping.map(forRes, whileRes);
    maps[whileRes] = maps.lookup(mapping.lookup(forIterArg));
  }

  parentMapping = mapping;
  return success();
}

// A while whose body fails to raise stays in place, since raised values in
// `maps` may reference its body. Another raising strategy may still succeed
// and keep the function, so terminate the body to keep the abandoned while
// verifiable; it is dead and gets cleaned up.
static LogicalResult abandonWhileBody(Block *body, OpBuilder &builder,
                                      Location loc) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(body);
  stablehlo::ReturnOp::create(builder, loc, body->getArguments());
  return failure();
}

// The buffers an scf.while threads through its stablehlo.while: those of the
// raised entry block, then any other raised memref from outside the loop
// that its regions use.
static SmallVector<Value> getSCFWhileCarriedBuffers(scf::WhileOp whileOp,
                                                    IRMapping &mapping) {
  Block *entryBlock = getRaisedEntryBlock(whileOp);
  SetVector<Value> buffers(entryBlock->args_begin(), entryBlock->args_end());
  SetVector<Value> used;
  getUsedValuesDefinedAbove(whileOp->getRegions(), used);
  for (Value v : used)
    if (isa<MemRefType>(v.getType()) && mapping.contains(v))
      buffers.insert(v);
  return buffers.takeVector();
}

// One iteration of a rotated scf.while: the do region, whose yields become
// the before-region arguments, then the before region, which computes the
// next condition and condition arguments.
static LogicalResult raiseRotatedSCFWhileIteration(
    scf::WhileOp whileOp, IRMapping &mapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext &pc) {
  Block *before = whileOp.getBeforeBody();
  Block *after = whileOp.getAfterBody();
  for (auto &op : after->without_terminator())
    if (tryRaisingOpToStableHLO(&op, mapping, builder, maps, pc).failed())
      return failure();
  for (auto [arg, y] : llvm::zip(before->getArguments(),
                                 after->getTerminator()->getOperands())) {
    Value m = mapping.lookupOrNull(y);
    if (!m)
      return failure();
    mapping.map(arg, m);
  }
  for (auto &op : before->without_terminator())
    if (tryRaisingOpToStableHLO(&op, mapping, builder, maps, pc).failed())
      return failure();
  return success();
}

// A general scf.while raises by rotation: its before region runs once
// (peeled), producing the loop condition and carried values; the
// stablehlo.while then carries (cond, args, buffers) and its body runs the
// do region followed by the before region again. Only a uniform (rank-0)
// condition is supported.
static LogicalResult tryRaisingSCFWhileOpToStableHLO(
    scf::WhileOp whileOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  IRMapping mapping = parentMapping;
  auto wloc =
      rewriteLocation(whileOp.getLoc(), pc.options.strip_llvm_debuginfo);
  Block *before = whileOp.getBeforeBody();
  Block *after = whileOp.getAfterBody();
  auto condOp = cast<scf::ConditionOp>(before->getTerminator());

  for (auto [arg, init] :
       llvm::zip(before->getArguments(), whileOp.getInits())) {
    Value m = mapping.lookupOrNull(init);
    if (!m || !maps.count(m))
      return failure();
    mapping.map(arg, m);
    maps[m] = maps.lookup(m);
  }
  for (auto &op : before->without_terminator())
    if (tryRaisingOpToStableHLO(&op, mapping, builder, maps, pc).failed())
      return failure();
  Value cond0 = mapping.lookupOrNull(condOp.getCondition());
  if (!cond0)
    return failure();
  auto condTy = dyn_cast<RankedTensorType>(cond0.getType());
  if (!condTy || condTy.getRank() != 0)
    return failure();

  SmallVector<Value> carriedInit{cond0};
  SmallVector<affine::AffineValueMap> argMaps;
  for (Value a : condOp.getArgs()) {
    Value m = mapping.lookupOrNull(a);
    if (!m || !maps.count(m))
      return failure();
    carriedInit.push_back(m);
    argMaps.push_back(maps.lookup(m));
  }

  SmallVector<Value> buffers = getSCFWhileCarriedBuffers(whileOp, mapping);
  for (auto memref : buffers)
    carriedInit.push_back(mapping.lookup(memref));

  auto newWhile = stablehlo::WhileOp::create(builder, wloc, carriedInit);
  SmallVector<Type> carriedTys(ValueRange(carriedInit).getTypes());
  SmallVector<Location> carriedLocs(carriedInit.size(), wloc);
  Block *cond, *body;
  {
    OpBuilder::InsertionGuard guard(builder);
    cond =
        builder.createBlock(&newWhile.getCond(), {}, carriedTys, carriedLocs);
    body =
        builder.createBlock(&newWhile.getBody(), {}, carriedTys, carriedLocs);
  }

  unsigned nargs = condOp.getArgs().size();
  for (auto [i, arg] : llvm::enumerate(after->getArguments())) {
    Value bodyArg = body->getArgument(1 + i);
    mapping.map(arg, bodyArg);
    maps[bodyArg] = argMaps[i];
  }
  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref, body->getArgument(1 + nargs + i));

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    stablehlo::ReturnOp::create(builder, wloc, cond->getArgument(0));
  }
  auto raiseBody = [&]() -> LogicalResult {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);
    if (failed(
            raiseRotatedSCFWhileIteration(whileOp, mapping, builder, maps, pc)))
      return failure();
    Value nextCond = mapping.lookupOrNull(condOp.getCondition());
    if (!nextCond || nextCond.getType() != cond0.getType())
      return failure();
    SmallVector<Value> carried{nextCond};
    for (auto [i, a] : llvm::enumerate(condOp.getArgs())) {
      Value m = mapping.lookupOrNull(a);
      if (!m || m.getType() != carriedInit[1 + i].getType())
        return failure();
      carried.push_back(m);
    }
    for (auto memref : buffers)
      carried.push_back(mapping.lookup(memref));
    stablehlo::ReturnOp::create(builder, wloc, carried);
    return success();
  };
  if (failed(raiseBody()))
    return abandonWhileBody(body, builder, wloc);

  for (auto [i, res] : llvm::enumerate(whileOp.getResults())) {
    Value whileRes = newWhile.getResult(1 + i);
    mapping.map(res, whileRes);
    maps[whileRes] = argMaps[i];
  }
  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref, newWhile.getResult(1 + nargs + i));

  parentMapping = mapping;
  return success();
}

// An scf.while whose condition varies per lane raises like the uniform
// rotation, but carries a per-lane active mask in place of the condition:
// the stablehlo.while continues while any lane is active, the body runs
// masked (stores skip finished lanes), and a lane's carried values freeze at
// the condition arguments of its last before-region execution, which are the
// scf.while results for that lane.
static LogicalResult tryRaisingSCFWhileOpToMaskedWhile(
    scf::WhileOp whileOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  if (pc.ivs.empty())
    return failure();
  IRMapping mapping = parentMapping;
  auto wloc =
      rewriteLocation(whileOp.getLoc(), pc.options.strip_llvm_debuginfo);
  Block *before = whileOp.getBeforeBody();
  Block *after = whileOp.getAfterBody();
  auto condOp = cast<scf::ConditionOp>(before->getTerminator());

  // Every carried value lives in the full lane space, so that selecting
  // between the new and the frozen value is a plain elementwise select.
  auto toLaneSpace = [&](Value v) -> std::optional<ParallelContext::Broadcast> {
    if (!v || !maps.count(v))
      return std::nullopt;
    return expandAndBroadcast(builder, v, maps.lookup(v), pc);
  };

  for (auto [arg, init] :
       llvm::zip(before->getArguments(), whileOp.getInits())) {
    Value m = mapping.lookupOrNull(init);
    if (!m || !maps.count(m))
      return failure();
    mapping.map(arg, m);
  }
  for (auto &op : before->without_terminator())
    if (tryRaisingOpToStableHLO(&op, mapping, builder, maps, pc).failed())
      return failure();

  auto cond0 = toLaneSpace(mapping.lookupOrNull(condOp.getCondition()));
  if (!cond0)
    return failure();
  Value mask0 = cond0->v;
  affine::AffineValueMap laneMap = cond0->avm;
  auto maskTy = cast<RankedTensorType>(mask0.getType());
  // Lanes the enclosing context masks off never enter the loop.
  if (pc.mask) {
    auto outer = toLaneSpace(pc.mask);
    if (!outer)
      return failure();
    mask0 = stablehlo::AndOp::create(builder, wloc, outer->v, mask0);
  }

  SmallVector<Value> carriedInit{mask0};
  for (Value a : condOp.getArgs()) {
    auto b = toLaneSpace(mapping.lookupOrNull(a));
    if (!b)
      return failure();
    carriedInit.push_back(b->v);
  }

  SmallVector<Value> buffers = getSCFWhileCarriedBuffers(whileOp, mapping);
  for (auto memref : buffers)
    carriedInit.push_back(mapping.lookup(memref));

  auto newWhile = stablehlo::WhileOp::create(builder, wloc, carriedInit);
  SmallVector<Type> carriedTys(ValueRange(carriedInit).getTypes());
  SmallVector<Location> carriedLocs(carriedInit.size(), wloc);
  Block *cond, *body;
  {
    OpBuilder::InsertionGuard guard(builder);
    cond =
        builder.createBlock(&newWhile.getCond(), {}, carriedTys, carriedLocs);
    body =
        builder.createBlock(&newWhile.getBody(), {}, carriedTys, carriedLocs);
  }

  unsigned nargs = condOp.getArgs().size();
  Value maskInBody = body->getArgument(0);
  maps[maskInBody] = laneMap;
  for (auto [i, arg] : llvm::enumerate(after->getArguments())) {
    Value bodyArg = body->getArgument(1 + i);
    mapping.map(arg, bodyArg);
    maps[bodyArg] = laneMap;
  }
  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref, body->getArgument(1 + nargs + i));

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    auto scalarTy = RankedTensorType::get({}, builder.getI1Type());
    Value none = stablehlo::ConstantOp::create(
        builder, wloc, scalarTy,
        SplatElementsAttr::get(scalarTy, builder.getBoolAttr(false)));
    SmallVector<int64_t> allDims(maskTy.getRank());
    std::iota(allDims.begin(), allDims.end(), 0);
    auto anyReduce = stablehlo::ReduceOp::create(
        builder, wloc, ValueRange{cond->getArgument(0)}, ValueRange{none},
        builder.getDenseI64ArrayAttr(allDims));
    {
      OpBuilder::InsertionGuard rguard(builder);
      Block *rbody = builder.createBlock(&anyReduce.getBody(), {},
                                         {scalarTy, scalarTy}, {wloc, wloc});
      Value r = stablehlo::OrOp::create(builder, wloc, rbody->getArgument(0),
                                        rbody->getArgument(1));
      stablehlo::ReturnOp::create(builder, wloc, r);
    }
    stablehlo::ReturnOp::create(builder, wloc, anyReduce.getResult(0));
  }
  auto raiseBody = [&]() -> LogicalResult {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);

    ParallelContext bodyPc = pc;
    bodyPc.mask = maskInBody;

    if (failed(raiseRotatedSCFWhileIteration(whileOp, mapping, builder, maps,
                                             bodyPc)))
      return failure();
    auto nextCond = toLaneSpace(mapping.lookupOrNull(condOp.getCondition()));
    if (!nextCond || nextCond->v.getType() != maskTy)
      return failure();
    Value nextMask =
        stablehlo::AndOp::create(builder, wloc, maskInBody, nextCond->v);
    SmallVector<Value> carried{nextMask};
    for (auto [i, a] : llvm::enumerate(condOp.getArgs())) {
      auto b = toLaneSpace(mapping.lookupOrNull(a));
      Value old = body->getArgument(1 + i);
      if (!b || b->v.getType() != old.getType())
        return failure();
      // Lanes that were already finished keep their result.
      carried.push_back(
          stablehlo::SelectOp::create(builder, wloc, maskInBody, b->v, old));
    }
    for (auto memref : buffers)
      carried.push_back(mapping.lookup(memref));
    stablehlo::ReturnOp::create(builder, wloc, carried);
    return success();
  };
  if (failed(raiseBody()))
    return abandonWhileBody(body, builder, wloc);

  for (auto [i, res] : llvm::enumerate(whileOp.getResults())) {
    Value whileRes = newWhile.getResult(1 + i);
    mapping.map(res, whileRes);
    maps[whileRes] = laneMap;
  }
  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref, newWhile.getResult(1 + nargs + i));

  parentMapping = mapping;
  return success();
}

// An scf.for whose bounds and step raise as uniform scalars iterates as a
// stablehlo.while, exactly like a runtime-extent affine loop: the induction
// variable is a rank-0 tensor of the loop's integer type, iter args are
// loop-carried (broadcast like the affine path), and every buffer the body
// writes is threaded through the loop.
static LogicalResult tryRaisingSCFForOpToStableHLOWhile(
    scf::ForOp forOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  IRMapping mapping = parentMapping;

  Value iv = forOp.getInductionVar();
  auto wloc = rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo);

  Value lb = mapping.lookupOrNull(forOp.getLowerBound());
  Value ub = mapping.lookupOrNull(forOp.getUpperBound());
  Value step = mapping.lookupOrNull(forOp.getStep());
  if (!lb || !ub || !step)
    return failure();
  auto scalarTy = dyn_cast<RankedTensorType>(lb.getType());
  if (!scalarTy || scalarTy.getRank() != 0)
    return failure();
  auto toCounterType = [&](Value v) -> Value {
    auto vt = dyn_cast<RankedTensorType>(v.getType());
    if (!vt || vt.getRank() != 0)
      return nullptr;
    if (vt != scalarTy)
      v = stablehlo::ConvertOp::create(builder, wloc, scalarTy, v);
    return v;
  };
  ub = toCounterType(ub);
  step = toCounterType(step);
  if (!ub || !step)
    return failure();

  Block *entryBlock = getRaisedEntryBlock(forOp);

  Block *cond = new Block(), *body = new Block();
  Value ivInCond = cond->addArgument(
      scalarTy, rewriteLocation(iv.getLoc(), pc.options.strip_llvm_debuginfo));
  Value ivInBody = body->addArgument(
      scalarTy, rewriteLocation(iv.getLoc(), pc.options.strip_llvm_debuginfo));

  SmallVector<Value> inits;
  inits.push_back(lb);

  for (auto [init, iterArg] :
       llvm::zip(forOp.getInits(), forOp.getRegionIterArgs())) {
    auto TT = pc.getTensorType(init.getType());
    cond->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    Value iterArgInBody = body->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    auto tensorInit = mapping.lookupOrNull(init);
    if (!tensorInit || !maps.count(tensorInit))
      return failure();
    auto broadcastInit =
        expandAndBroadcast(builder, tensorInit, maps.lookup(tensorInit), pc);
    if (!broadcastInit)
      return failure();
    inits.push_back(broadcastInit->v);
    mapping.map(iterArg, iterArgInBody);
    maps[iterArgInBody] = broadcastInit->avm;
  }

  SmallVector<Value> buffers(entryBlock->getArguments().begin(),
                             entryBlock->getArguments().end());
  {
    llvm::SmallPtrSet<Value, 8> seen(buffers.begin(), buffers.end());
    forOp.getBody()->walk([&](Operation *innerOp) {
      for (Value v : innerOp->getOperands())
        if (isa<MemRefType>(v.getType()) && mapping.contains(v) &&
            !forOp->isAncestor(v.getParentRegion()->getParentOp()) &&
            seen.insert(v).second)
          buffers.push_back(v);
    });
  }

  for (auto memref : buffers) {
    Value mappedMemref = mapping.lookup(memref);
    inits.push_back(mappedMemref);
    cond->addArgument(mappedMemref.getType(),
                      rewriteLocation(mappedMemref.getLoc(),
                                      pc.options.strip_llvm_debuginfo));
    Value memrefInBody =
        body->addArgument(mappedMemref.getType(),
                          rewriteLocation(mappedMemref.getLoc(),
                                          pc.options.strip_llvm_debuginfo));
    mapping.map(memref, memrefInBody);
  }

  auto whileOp = stablehlo::WhileOp::create(builder, wloc, inits);
  whileOp->getRegion(0).push_back(cond);
  whileOp->getRegion(1).push_back(body);

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    Value condVal = stablehlo::CompareOp::create(
        builder, wloc, ivInCond, ub, stablehlo::ComparisonDirection::LT);
    stablehlo::ReturnOp::create(builder, wloc, condVal);
  }
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);

    mapping.map(iv, ivInBody);
    maps[ivInBody] =
        affine::AffineValueMap(AffineMap::get(forOp->getContext()), {});

    for (auto &innerOp : forOp.getBody()->without_terminator()) {
      if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, pc)
              .failed())
        return failure();
    }

    Value newIvInBody = stablehlo::AddOp::create(builder, wloc, ivInBody, step);

    SmallVector<Value> loopCarried = {newIvInBody};
    for (auto [iterArg, yielded] :
         llvm::zip(forOp.getRegionIterArgs(),
                   forOp.getBody()->getTerminator()->getOperands())) {
      Value raisedYielded = mapping.lookupOrNull(yielded);
      Value raisedIterArg = mapping.lookup(iterArg);
      if (!raisedYielded)
        return failure();
      if (!maps.count(raisedYielded) || !maps.count(raisedIterArg))
        return failure();
      if (!broadcastYieldToCarried(raisedYielded, raisedIterArg, builder, maps,
                                   pc))
        return failure();
      auto perm = memoryEquivalentPermutation(maps.lookup(raisedYielded),
                                              maps.lookup(raisedIterArg));
      if (!perm.has_value()) {
        // Leave the abandoned while in place: raised values in `maps` may
        // reference its body, and the failed function is discarded whole.
        return failure();
      }
      if (!std::is_sorted(perm->begin(), perm->end()))
        raisedYielded = stablehlo::TransposeOpCreate(
            builder, raisedYielded.getLoc(), raisedYielded, *perm);
      loopCarried.push_back(raisedYielded);
    }

    for (auto memref : buffers)
      loopCarried.push_back(mapping.lookup(memref));
    stablehlo::ReturnOp::create(builder, wloc, loopCarried);
  }

  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref,
                whileOp.getResult(i + 1 + forOp.getNumRegionIterArgs()));
  for (auto [forRes, forIterArg, whileRes] :
       llvm::zip(forOp.getResults(), forOp.getRegionIterArgs(),
                 llvm::drop_begin(whileOp.getResults()))) {
    mapping.map(forRes, whileRes);
    maps[whileRes] = maps.lookup(mapping.lookup(forIterArg));
  }

  parentMapping = mapping;
  return success();
}

// An scf.for whose bounds vary per lane (a thread-stride remainder loop with
// tid-dependent extent) iterates a scalar trip counter to the maximum lane
// trip count, with a per-lane active mask lb + k*step < ub applied to the
// body: masked stores skip finished lanes and iter args keep their value.
static LogicalResult raiseLoopToMaskedWhile(
    Operation *loopOp, Value iv, Block *loopBody, ValueRange loopInits,
    ValueRange regionIterArgs, Value lb, Value ub, Value step,
    IRMapping &parentMapping, IRMapping &mapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc);

static LogicalResult tryRaisingSCFForOpToMaskedWhile(
    scf::ForOp forOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  IRMapping mapping = parentMapping;

  // scf.for requires a positive step, so the trip-count math below is sound
  // for dynamic steps too (a thread-stride loop steps by the block size).

  Value lb = mapping.lookupOrNull(forOp.getLowerBound());
  Value ub = mapping.lookupOrNull(forOp.getUpperBound());
  Value step = mapping.lookupOrNull(forOp.getStep());
  if (!lb || !ub || !step)
    return failure();
  for (Value v : {lb, ub, step})
    if (!isa<RankedTensorType>(v.getType()) ||
        !cast<RankedTensorType>(v.getType()).getElementType().isInteger())
      return failure();
  return raiseLoopToMaskedWhile(forOp, forOp.getInductionVar(), forOp.getBody(),
                                forOp.getInits(), forOp.getRegionIterArgs(), lb,
                                ub, step, parentMapping, mapping, builder, maps,
                                pc);
}

static LogicalResult raiseLoopToMaskedWhile(
    Operation *loopOp, Value iv, Block *loopBody, ValueRange loopInits,
    ValueRange regionIterArgs, Value lb, Value ub, Value step,
    IRMapping &parentMapping, IRMapping &mapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  auto wloc =
      rewriteLocation(loopOp->getLoc(), pc.options.strip_llvm_debuginfo);

  // One common lane space for the bounds, referenced from whichever bound
  // already carries the richest lane shape (lb may be uniform while ub is
  // per-lane).
  if (!maps.count(lb) || !maps.count(ub) || !maps.count(step))
    return failure();
  Value bnds[3] = {lb, ub, step};
  unsigned refIdx = 0;
  int64_t bestRank = -1;
  for (unsigned i = 0; i < 3; ++i) {
    int64_t r = cast<RankedTensorType>(bnds[i].getType()).getRank();
    if (r > bestRank) {
      bestRank = r;
      refIdx = i;
    }
  }
  Value vals[] = {bnds[(refIdx + 1) % 3], bnds[(refIdx + 2) % 3]};
  affine::AffineValueMap dsts[] = {maps.lookup(vals[0]), maps.lookup(vals[1])};
  auto aligned = alignMemoryAccess(bnds[refIdx], maps.lookup(bnds[refIdx]),
                                   vals, dsts, builder, pc);
  if (failed(aligned))
    return failure();
  affine::AffineValueMap laneMap = *aligned;
  bnds[(refIdx + 1) % 3] = vals[0];
  bnds[(refIdx + 2) % 3] = vals[1];
  lb = bnds[0];
  ub = bnds[1];
  step = bnds[2];
  auto laneTy = cast<RankedTensorType>(bnds[refIdx].getType());
  if (laneTy.getRank() == 0)
    return failure(); // the uniform path handles this
  auto ET = laneTy.getElementType();

  auto splat = [&](int64_t v) -> Value {
    return stablehlo::ConstantOp::create(
        builder, wloc, laneTy,
        SplatElementsAttr::get(laneTy, IntegerAttr::get(ET, v)));
  };

  // Per-lane trip count cdiv(max(ub - lb, 0), step), then its maximum.
  Value diff = stablehlo::SubtractOp::create(builder, wloc, ub, lb);
  diff = stablehlo::MaxOp::create(builder, wloc, diff, splat(0));
  Value stepM1 = stablehlo::SubtractOp::create(builder, wloc, step, splat(1));
  Value iters = stablehlo::DivOp::create(
      builder, wloc, stablehlo::AddOp::create(builder, wloc, diff, stepM1),
      step);
  auto scalarTy = RankedTensorType::get({}, ET);
  Value initMin = stablehlo::ConstantOp::create(
      builder, wloc, scalarTy,
      SplatElementsAttr::get(scalarTy, IntegerAttr::get(ET, 0)));
  SmallVector<int64_t> allDims(laneTy.getRank());
  std::iota(allDims.begin(), allDims.end(), 0);
  auto maxReduce = stablehlo::ReduceOp::create(
      builder, wloc, ValueRange{iters}, ValueRange{initMin},
      builder.getDenseI64ArrayAttr(allDims));
  {
    Block *rbody = new Block();
    maxReduce.getBody().push_back(rbody);
    rbody->addArgument(scalarTy, wloc);
    rbody->addArgument(scalarTy, wloc);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(rbody);
    Value m = stablehlo::MaxOp::create(builder, wloc, rbody->getArgument(0),
                                       rbody->getArgument(1));
    stablehlo::ReturnOp::create(builder, wloc, m);
  }
  Value kMax = maxReduce.getResult(0);

  Block *entryBlock = getRaisedEntryBlock(loopOp);

  Block *cond = new Block(), *body = new Block();
  Value kInCond = cond->addArgument(scalarTy, wloc);
  Value kInBody = body->addArgument(scalarTy, wloc);

  SmallVector<Value> inits;
  Value kZero = stablehlo::ConstantOp::create(
      builder, wloc, scalarTy,
      SplatElementsAttr::get(scalarTy, IntegerAttr::get(ET, 0)));
  inits.push_back(kZero);

  SmallVector<affine::AffineValueMap> iterArgMaps;
  for (auto [init, iterArg] : llvm::zip(loopInits, regionIterArgs)) {
    auto TT = pc.getTensorType(init.getType());
    cond->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    Value iterArgInBody = body->addArgument(
        TT, rewriteLocation(iterArg.getLoc(), pc.options.strip_llvm_debuginfo));
    auto tensorInit = mapping.lookupOrNull(init);
    if (!tensorInit || !maps.count(tensorInit))
      return failure();
    auto broadcastInit =
        expandAndBroadcast(builder, tensorInit, maps.lookup(tensorInit), pc);
    if (!broadcastInit)
      return failure();
    inits.push_back(broadcastInit->v);
    mapping.map(iterArg, iterArgInBody);
    maps[iterArgInBody] = broadcastInit->avm;
    iterArgMaps.push_back(broadcastInit->avm);
  }

  SmallVector<Value> buffers(entryBlock->getArguments().begin(),
                             entryBlock->getArguments().end());
  {
    llvm::SmallPtrSet<Value, 8> seen(buffers.begin(), buffers.end());
    loopBody->walk([&](Operation *innerOp) {
      for (Value v : innerOp->getOperands())
        if (isa<MemRefType>(v.getType()) && mapping.contains(v) &&
            !loopOp->isAncestor(v.getParentRegion()->getParentOp()) &&
            seen.insert(v).second)
          buffers.push_back(v);
    });
  }
  for (auto memref : buffers) {
    Value mappedMemref = mapping.lookup(memref);
    inits.push_back(mappedMemref);
    cond->addArgument(mappedMemref.getType(),
                      rewriteLocation(mappedMemref.getLoc(),
                                      pc.options.strip_llvm_debuginfo));
    Value memrefInBody =
        body->addArgument(mappedMemref.getType(),
                          rewriteLocation(mappedMemref.getLoc(),
                                          pc.options.strip_llvm_debuginfo));
    mapping.map(memref, memrefInBody);
  }

  auto whileOp = stablehlo::WhileOp::create(builder, wloc, inits);
  // Lanes that run out of iterations are masked off, so the iterations of
  // each lane are those of the loop: still independent when it is tagged.
  if (loopOp->hasAttr("enzymexla.parallel"))
    whileOp->setAttr("enzymexla.parallel", builder.getUnitAttr());
  whileOp->getRegion(0).push_back(cond);
  whileOp->getRegion(1).push_back(body);

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    Value c = stablehlo::CompareOp::create(builder, wloc, kInCond, kMax,
                                           stablehlo::ComparisonDirection::LT);
    stablehlo::ReturnOp::create(builder, wloc, c);
  }
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);

    Value kLane = stablehlo::BroadcastInDimOpCreate(
        builder, wloc, kInBody, laneTy.getShape(), ArrayRef<int64_t>{});
    Value ivT = stablehlo::AddOp::create(
        builder, wloc, lb,
        stablehlo::MulOp::create(builder, wloc, kLane, step));
    mapping.map(iv, ivT);
    maps[ivT] = laneMap;

    Value active = stablehlo::CompareOp::create(
        builder, wloc, ivT, ub, stablehlo::ComparisonDirection::LT);
    maps[active] = laneMap;

    ParallelContext bodyPc(pc.options);
    bodyPc.ranges = pc.ranges;
    bodyPc.ivs = pc.ivs;
    Value mask = active;
    if (pc.mask) {
      Value pm = pc.mask;
      affine::AffineValueMap pmMap = maps.lookup(pm);
      auto merged = alignMemoryAccess(pm, pmMap, mask, laneMap, builder, pc);
      if (failed(merged))
        return failure();
      mask = stablehlo::AndOp::create(builder, wloc, pm, mask);
      maps[mask] = *merged;
    }
    bodyPc.mask = mask;

    for (auto &innerOp : loopBody->without_terminator()) {
      if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, bodyPc)
              .failed())
        return failure();
    }

    Value kNext = stablehlo::AddOp::create(
        builder, wloc, kInBody,
        stablehlo::ConstantOp::create(
            builder, wloc, scalarTy,
            SplatElementsAttr::get(scalarTy, IntegerAttr::get(ET, 1))));

    SmallVector<Value> loopCarried = {kNext};
    for (auto [i, pair] : llvm::enumerate(llvm::zip(
             regionIterArgs, loopBody->getTerminator()->getOperands()))) {
      auto [iterArg, yielded] = pair;
      Value raisedYielded = mapping.lookupOrNull(yielded);
      Value raisedIterArg = mapping.lookup(iterArg);
      if (!raisedYielded)
        return failure();
      // Finished lanes keep their value.
      Value m = mask;
      if (!maps.count(raisedYielded) || !maps.count(raisedIterArg))
        return failure();
      affine::AffineValueMap mMap = maps.lookup(m);
      Value selVals[] = {raisedYielded, raisedIterArg};
      affine::AffineValueMap selMaps[] = {maps.lookup(raisedYielded),
                                          maps.lookup(raisedIterArg)};
      auto outMap = alignMemoryAccess(m, mMap, selVals, selMaps, builder, pc);
      if (failed(outMap))
        return failure();
      Value sel =
          stablehlo::SelectOp::create(builder, wloc, m, selVals[0], selVals[1]);
      // The aligned select may order the axes differently than the carried
      // value; permute it back into the iter arg's layout.
      auto perm =
          memoryEquivalentPermutation(*outMap, maps.lookup(raisedIterArg));
      if (perm.has_value() && !std::is_sorted(perm->begin(), perm->end()))
        sel = stablehlo::TransposeOpCreate(builder, wloc, sel, *perm);
      if (sel.getType() != raisedIterArg.getType())
        return failure();
      loopCarried.push_back(sel);
    }

    for (auto memref : buffers)
      loopCarried.push_back(mapping.lookup(memref));
    stablehlo::ReturnOp::create(builder, wloc, loopCarried);
  }

  for (auto [i, memref] : llvm::enumerate(buffers))
    mapping.map(memref, whileOp.getResult(i + 1 + regionIterArgs.size()));
  for (auto [i, loopRes] : llvm::enumerate(loopOp->getResults())) {
    Value whileRes = whileOp.getResult(1 + i);
    mapping.map(loopRes, whileRes);
    maps[whileRes] = iterArgMaps[i];
  }

  parentMapping = mapping;
  return success();
}

// An affine.for whose bounds only evaluate per lane takes the same masked
// path: bounds expand elementwise (max over lower results, min over upper),
// and the loop iterates to the maximum lane trip count.
static LogicalResult tryRaisingAffineForOpToMaskedWhile(
    affine::AffineForOp forOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  if (forOp.getStepAsInt() <= 0)
    return failure();
  IRMapping mapping = parentMapping;
  auto wloc = rewriteLocation(forOp.getLoc(), pc.options.strip_llvm_debuginfo);

  auto evalBound = [&](AffineMap map, ValueRange operands,
                       bool isUpper) -> Value {
    Value acc;
    affine::AffineValueMap accMap;
    for (AffineExpr expr : map.getResults()) {
      auto expanded = expandAffineExpr(builder, wloc, expr, operands, mapping,
                                       maps, map.getNumDims(), pc);
      if (failed(expanded))
        return nullptr;
      auto [val, avm] = *expanded;
      if (!maps.count(val))
        maps[val] = avm;
      else
        avm = maps.lookup(val);
      if (!acc) {
        acc = val;
        accMap = avm;
        continue;
      }
      auto merged = alignMemoryAccess(acc, accMap, val, avm, builder, pc);
      if (failed(merged))
        return nullptr;
      acc = isUpper ? (Value)stablehlo::MinOp::create(builder, wloc, acc, val)
                    : (Value)stablehlo::MaxOp::create(builder, wloc, acc, val);
      accMap = *merged;
    }
    if (acc)
      maps[acc] = accMap;
    return acc;
  };
  Value lb = evalBound(forOp.getLowerBoundMap(), forOp.getLowerBoundOperands(),
                       /*isUpper=*/false);
  Value ub = evalBound(forOp.getUpperBoundMap(), forOp.getUpperBoundOperands(),
                       /*isUpper=*/true);
  if (!lb || !ub)
    return failure();
  auto ET = builder.getI64Type();
  auto TT = RankedTensorType::get({}, ET);
  Value step = stablehlo::ConstantOp::create(
      builder, wloc, TT,
      SplatElementsAttr::get(TT, IntegerAttr::get(ET, forOp.getStepAsInt())));
  maps[step] = affine::AffineValueMap(AffineMap::get(forOp->getContext()), {});
  return raiseLoopToMaskedWhile(forOp, forOp.getInductionVar(), forOp.getBody(),
                                forOp.getInits(), forOp.getRegionIterArgs(), lb,
                                ub, step, parentMapping, mapping, builder, maps,
                                pc);
}

template <class T> static SmallVector<BlockArgument, 6> getIVs(T op);
template <> SmallVector<BlockArgument, 6> getIVs(affine::AffineParallelOp op) {
  return {op.getIVs().begin(), op.getIVs().end()};
}
template <> SmallVector<BlockArgument, 6> getIVs(affine::AffineForOp op) {
  return {op.getInductionVar()};
}

template <class T>
static LogicalResult tryRaisingParallelOpToStableHLO(
    T parallelOp, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  IRMapping mapping = parentMapping;

  for (auto iv : getIVs(parallelOp)) {
    auto range = getIVRange(iv);
    if (!range.has_value()) {
      return parallelOp.getOperation()->emitError(
          "parallel loop has non-constant bounds, which is not currently "
          "supported");
    }
    emitIVToStableHLO(builder, iv, *range, mapping, maps,
                      pc.options.strip_llvm_debuginfo);
  }

  auto newPc = pc.add(parallelOp);
  if (!newPc)
    return failure();

  SmallVector<Value> iter_inputs;
  SmallVector<BlockArgument> iters;
  if (auto forOp = dyn_cast<affine::AffineForOp>(parallelOp.getOperation())) {
    for (auto &&[inp, arg] :
         llvm::zip_equal(forOp.getInits(), forOp.getRegionIterArgs())) {
      iters.push_back(arg);
      iter_inputs.push_back(inp);
    }
  }

  for (auto &innerOp : parallelOp.getBody()->without_terminator()) {
    ssize_t reduced_idx = -1;
    ssize_t op_idx = -1;
    for (auto &&[j, operand] : llvm::enumerate(innerOp.getOperands())) {
      for (auto &&[i, iter] : llvm::enumerate(iters)) {
        if (iter == operand) {
          reduced_idx = i;
          op_idx = j;
          break;
        }
      }
    }

    if (reduced_idx != -1) {
      Value reduced_val = innerOp.getOperand(1 - op_idx);
      Value init_val = iter_inputs[reduced_idx];

      Value reduce_broadcasted = mapping.lookup(reduced_val);
      if (!maps.count(reduce_broadcasted))
        return failure();
      auto reduce_map = maps.lookup(reduce_broadcasted);

      auto forOp = cast<affine::AffineForOp>(
          iters[reduced_idx].getOwner()->getParentOp());

      Value idx_broadcasted = mapping.lookup(forOp.getInductionVar());
      if (!maps.count(idx_broadcasted))
        return failure();
      auto idx_map = maps.lookup(idx_broadcasted);

      Value dsts[] = {idx_broadcasted, mapping.lookup(init_val)};
      affine::AffineValueMap submaps[] = {idx_map, maps.lookup(dsts[1])};

      auto aligned = alignMemoryAccess(reduce_broadcasted, reduce_map, dsts,
                                       submaps, builder, *newPc);
      if (failed(aligned))
        return failure();
      affine::AffineValueMap outputMap = *aligned;

      ssize_t idx_to_reduce = -1;
      for (auto &&[i, expr] :
           llvm::enumerate(outputMap.getAffineMap().getResults())) {
        auto dim = cast<AffineDimExpr>(expr);
        if (outputMap.getOperands()[dim.getPosition()] ==
            forOp.getInductionVar()) {
          assert(idx_to_reduce == -1);
          idx_to_reduce = i;
        }
      }
      assert(idx_to_reduce != -1);

      auto unrankedTensorType = RankedTensorType::get(
          {}, cast<RankedTensorType>(reduce_broadcasted.getType())
                  .getElementType());
      Value init_values[1] = {stablehlo::ConstantOp::create(
          builder,
          rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
          cast<ElementsAttr>(makeAttr(unrankedTensorType, 0)))};

      auto shape =
          cast<RankedTensorType>(reduce_broadcasted.getType()).getShape();
      SmallVector<int64_t> win_dim(shape.size(), 1);
      win_dim[idx_to_reduce] = shape[idx_to_reduce];

      SmallVector<int64_t> win_strides(shape.size(), 1);
      SmallVector<int64_t> win_dialations(shape.size(), 1);
      SmallVector<int64_t> base_dialations(shape.size(), 1);
      SmallVector<int64_t> padding_dialations(2 * shape.size(), 0);
      padding_dialations[2 * idx_to_reduce] = shape[idx_to_reduce] - 1;

      int64_t padding_shape[2] = {(int64_t)shape.size(), 2};

      Value operands[1] = {reduce_broadcasted};
      Type restys[1] = {reduce_broadcasted.getType()};
      auto redwin = stablehlo::ReduceWindowOp::create(
          builder,
          rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
          restys, operands, init_values, builder.getDenseI64ArrayAttr(win_dim),
          builder.getDenseI64ArrayAttr(win_strides),
          builder.getDenseI64ArrayAttr(base_dialations),
          builder.getDenseI64ArrayAttr(win_dialations),
          DenseIntElementsAttr::get(
              RankedTensorType::get(padding_shape, builder.getIntegerType(64)),
              padding_dialations));

      auto block = new Block();
      redwin.getBody().push_back(block);

      auto a = block->addArgument(
          unrankedTensorType,
          rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo));
      auto b = block->addArgument(
          unrankedTensorType,
          rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo));

      {
        OpBuilder builder(block, block->end());
        auto addOp = stablehlo::AddOp::create(
            builder,
            rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
            a, b);
        stablehlo::ReturnOp::create(
            builder,
            rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
            addOp.getResult());
      }

      Value result = redwin->getResult(0);
      if (isa<arith::AddIOp, arith::AddFOp>(&innerOp)) {
        result = stablehlo::AddOp::create(
            builder,
            rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
            result, dsts[1]);
      } else if (isa<arith::SubIOp, arith::SubFOp>(&innerOp)) {
        result = stablehlo::SubtractOp::create(
            builder,
            rewriteLocation(innerOp.getLoc(), pc.options.strip_llvm_debuginfo),
            dsts[1], result);
      } else {
        llvm_unreachable("unhandled reduction");
      }

      mapping.map(innerOp.getResult(0), result);
      maps[result] = outputMap;

      continue;
    }

    if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, *newPc)
            .failed())
      return failure();
  }

  auto yld = parallelOp.getBody()->getTerminator();
  for (auto &&[res, yval] :
       llvm::zip_equal(parallelOp.getResults(), yld->getOperands())) {
    auto val = mapping.lookupOrNull(yval);
    if (!val)
      return failure();
    auto outputMap = maps[val];

    if (auto forOp = dyn_cast<affine::AffineForOp>(parallelOp.getOperation())) {

      ssize_t idx_to_reduce = -1;
      for (auto &&[i, expr] :
           llvm::enumerate(outputMap.getAffineMap().getResults())) {
        auto dim = cast<AffineDimExpr>(expr);
        if (outputMap.getOperands()[dim.getPosition()] ==
            forOp.getInductionVar()) {
          assert(idx_to_reduce == -1);
          idx_to_reduce = i;
        }
      }

      if (idx_to_reduce == -1) {
        mapping.map(res, val);
      } else {

        SmallVector<int64_t> startIndices;
        SmallVector<int64_t> limitIndices;
        SmallVector<int64_t> strides;

        // The carried value after the last iteration: a lane axis holds one
        // entry per iteration, position p for the p-th (iv = lb + p * step),
        // so the last iteration sits at the end of the axis, wherever the
        // bounds start; the other axes are kept whole.
        auto valShape = cast<RankedTensorType>(val.getType()).getShape();
        SmallVector<AffineExpr> exprs;
        for (auto &&[i, expr] :
             llvm::enumerate(outputMap.getAffineMap().getResults())) {
          if (i != idx_to_reduce)
            exprs.push_back(expr);
          strides.push_back(1);
          startIndices.push_back(i == idx_to_reduce ? valShape[i] - 1 : 0);
          limitIndices.push_back(valShape[i]);
        }
        SmallVector<Value> vals;
        for (auto v : outputMap.getOperands()) {
          if (v == forOp.getInductionVar()) {
            v = arith::ConstantIndexOp::create(
                builder,
                rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
                0);
          }
          vals.push_back(v);
        }

        auto newVal = stablehlo::SliceOpCreate(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo), val,
            startIndices, limitIndices, strides);

        SmallVector<int64_t> newShape;
        for (auto &&[i, sz] : llvm::enumerate(
                 cast<RankedTensorType>(newVal.getType()).getShape())) {
          if (i != idx_to_reduce) {
            newShape.push_back(sz);
          }
        }
        auto newVal2 = stablehlo::ReshapeOpCreate(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            newVal, newShape);
        mapping.map(res, newVal2);
        maps[newVal2] = affine::AffineValueMap(
            AffineMap::get(outputMap.getAffineMap().getNumDims(),
                           outputMap.getAffineMap().getNumSymbols(), exprs,
                           res.getContext()),
            vals);
      }
    } else if (auto pforOp = dyn_cast<affine::AffineParallelOp>(
                   parallelOp.getOperation())) {

      // The reduction folds the yielded value over every iteration of the
      // parallel loop, so the value must carry one lane per IV of the loop
      // before it is reduced. A yield that is invariant along some IV (e.g.
      // `s += 1` summed N times, whose lane tensor has no axis for the IV)
      // is broadcast along it first; reducing only the axes the value
      // already had would count that iteration space once instead of N
      // times.
      SmallVector<Value> dsts;
      SmallVector<affine::AffineValueMap> submaps;
      for (auto iv : pforOp.getIVs()) {
        auto dst = mapping.lookupOrNull(iv);
        if (!dst || !maps.count(dst))
          return failure();
        dsts.push_back(dst);
        submaps.push_back(maps.lookup(dst));
      }
      auto aligned = alignMemoryAccess(val, outputMap, dsts.data(), submaps,
                                       builder, *newPc);
      if (failed(aligned))
        return failure();
      affine::AffineValueMap outputMap2 = *aligned;

      // `val` was broadcast in place by alignMemoryAccess; its axes are now
      // described by outputMap2, so the reduction axes (those indexed by an
      // IV of this loop) and the kept axes are read from that map.
      auto valShape = cast<RankedTensorType>(val.getType()).getShape();
      SmallVector<int64_t> idxs_to_reduce;
      SmallVector<int64_t> redshape;
      SmallVector<AffineExpr> newExprs;
      for (auto &&[i, expr] :
           llvm::enumerate(outputMap2.getAffineMap().getResults())) {
        Value iv = expr.isSymbolicOrConstant() ? Value()
                                               : getIVForExpr(outputMap2, expr);
        auto operand = dyn_cast_or_null<BlockArgument>(iv);
        if (operand && operand.getOwner()->getParentOp() == pforOp) {
          idxs_to_reduce.push_back(i);
        } else {
          redshape.push_back(valShape[i]);
          newExprs.push_back(expr);
        }
      }

      ArrayRef<Attribute> reductions = pforOp.getReductions().getValue();
      auto intAttr =
          llvm::dyn_cast<IntegerAttr>(reductions[res.getResultNumber()]);
      if (!intAttr || !arith::symbolizeAtomicRMWKind(intAttr.getInt()))
        return failure();
      auto kind = arith::symbolizeAtomicRMWKind(intAttr.getInt()).value();

      Value inits[1] = {nullptr};
      Value inputs[] = {val};
      Type types[] = {RankedTensorType::get(redshape, res.getType())};

      mlir::Type ET = cast<RankedTensorType>(val.getType()).getElementType();
      auto unrankedTensorType = RankedTensorType::get({}, ET);

      std::string innerRedName;

      switch (kind) {
      case arith::AtomicRMWKind::addf:
      case arith::AtomicRMWKind::addi:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            cast<ElementsAttr>(makeAttr(unrankedTensorType, 0)));
        innerRedName = "stablehlo.add";
        break;
      case arith::AtomicRMWKind::mulf:
      case arith::AtomicRMWKind::muli:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            cast<ElementsAttr>(makeAttr(unrankedTensorType, 1)));
        innerRedName = "stablehlo.multiply";
        break;
      case arith::AtomicRMWKind::maxs:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(unrankedTensorType,
                                   ArrayRef<Attribute>(IntegerAttr::get(
                                       ET, APInt::getSignedMinValue(
                                               ET.getIntOrFloatBitWidth())))));
        innerRedName = "stablehlo.maximum";
        break;
      case arith::AtomicRMWKind::mins:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(unrankedTensorType,
                                   ArrayRef<Attribute>(IntegerAttr::get(
                                       ET, APInt::getSignedMaxValue(
                                               ET.getIntOrFloatBitWidth())))));
        innerRedName = "stablehlo.minimum";
        break;
      case arith::AtomicRMWKind::maxu:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            builder.getZeroAttr(unrankedTensorType));
        innerRedName = "arith.maxui";
        break;
      case arith::AtomicRMWKind::minu:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(IntegerAttr::get(
                    ET, APInt::getAllOnes(ET.getIntOrFloatBitWidth())))));
        innerRedName = "arith.minui";
        break;
      case arith::AtomicRMWKind::ori:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            builder.getZeroAttr(unrankedTensorType));
        innerRedName = "stablehlo.or";
        break;
      case arith::AtomicRMWKind::xori:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            builder.getZeroAttr(unrankedTensorType));
        innerRedName = "stablehlo.xor";
        break;
      case arith::AtomicRMWKind::andi:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(IntegerAttr::get(
                    ET, APInt::getAllOnes(ET.getIntOrFloatBitWidth())))));
        innerRedName = "stablehlo.and";
        break;
      case arith::AtomicRMWKind::maximumf:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(FloatAttr::get(
                    ET, -std::numeric_limits<double>::infinity()))));
        innerRedName = "stablehlo.maximum";
        break;
      case arith::AtomicRMWKind::maxnumf:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(FloatAttr::get(
                    ET, -std::numeric_limits<double>::infinity()))));
        innerRedName = "arith.maxnumf";
        break;
      case arith::AtomicRMWKind::minimumf:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(FloatAttr::get(
                    ET, std::numeric_limits<double>::infinity()))));
        innerRedName = "stablehlo.minimum";
        break;
      case arith::AtomicRMWKind::minnumf:
        inits[0] = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(FloatAttr::get(
                    ET, std::numeric_limits<double>::infinity()))));
        innerRedName = "arith.minnumf";
        break;
      default:
        parallelOp->emitError()
            << "unsupported parallel reduction kind \"" << kind << "\"";
        return failure();
      }

      auto red = stablehlo::ReduceOp::create(
          builder,
          rewriteLocation(val.getLoc(), pc.options.strip_llvm_debuginfo), types,
          inputs, inits, builder.getDenseI64ArrayAttr(idxs_to_reduce));

      auto block = new Block();
      red.getBody().push_back(block);

      auto a = block->addArgument(
          unrankedTensorType,
          rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo));
      auto b = block->addArgument(
          unrankedTensorType,
          rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo));

      {
        OpBuilder builder(block, block->end());
        auto innerRedOp = builder.create(
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            StringAttr::get(res.getContext(), innerRedName), ValueRange{a, b},
            TypeRange{unrankedTensorType});
        stablehlo::ReturnOp::create(
            builder,
            rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
            innerRedOp->getResult(0));
      }

      SmallVector<Value> vals;
      for (auto v : outputMap2.getOperands()) {
        auto operand = dyn_cast<BlockArgument>(v);
        if (operand && operand.getOwner()->getParentOp() == pforOp) {
          v = arith::ConstantIndexOp::create(
              builder,
              rewriteLocation(res.getLoc(), pc.options.strip_llvm_debuginfo),
              0);
        }
        vals.push_back(v);
      }
      affine::AffineValueMap avm(
          AffineMap::get(outputMap2.getAffineMap().getNumDims(),
                         outputMap2.getAffineMap().getNumSymbols(), newExprs,
                         res.getContext()),
          vals);

      avm.composeSimplifyAndCanonicalize();
      mapping.map(res, red->getResult(0));
      maps[red->getResult(0)] = avm;

    } else {
      llvm_unreachable("unknown input operand");
    }
  }

  parentMapping = mapping;
  return success();
}

bool isLoopLockStepExecutable(
    affine::AffineForOp forOp,
    SmallVectorImpl<affine::LoopReduction> *parallelReductions);
static bool isLockStepExecutable(affine::AffineForOp forOp,
                                 ParallelContext &pc) {
  SmallVector<mlir::affine::LoopReduction> red;
  if (isLoopLockStepExecutable(forOp, &red)) {

    llvm::SmallSet<Operation *, 1> reductions;
    for (auto &&[i, arg] : llvm::enumerate(forOp.getRegionIterArgs())) {
      if (!arg.hasOneUse()) {
        if (pc.options.dump_failed_lockstep)
          llvm::errs() << "multiple use iter arg: " << arg << "\n";
        return false;
      }
      Operation *user = nullptr;
      for (auto user2 : arg.getUsers()) {
        user = user2;
        break;
      }
      assert(user);
      if (user->getParentOp() != forOp) {
        if (pc.options.dump_failed_lockstep)
          llvm::errs() << "user not directly in for: " << *user << "\n";
        return false;
      }
      if (isa<arith::AddIOp, arith::AddFOp>(user)) {
      } else if (auto sub = dyn_cast<arith::SubIOp>(user)) {
        if (sub.getRhs() == arg) {
          if (pc.options.dump_failed_lockstep)
            llvm::errs() << "wrong side sub: " << *user << "\n";
          return false;
        }
      } else if (auto sub = dyn_cast<arith::SubFOp>(user)) {
        if (sub.getRhs() == arg) {
          if (pc.options.dump_failed_lockstep)
            llvm::errs() << "wrong side sub: " << *user << "\n";
          return false;
        }
      } else {
        if (pc.options.dump_failed_lockstep)
          llvm::errs() << "unknown reduction user: " << *user << "\n";
        return false;
      }
      if (reductions.contains(user)) {
        if (pc.options.dump_failed_lockstep)
          llvm::errs() << "multi reduction user: " << *user << "\n";
        return false;
      }
      reductions.insert(user);

      bool hadYield = false;
      for (auto &user2 : user->getResult(0).getUses()) {
        if (auto yld = dyn_cast<affine::AffineYieldOp>(user2.getOwner())) {
          if (user2.getOperandNumber() != i) {
            if (pc.options.dump_failed_lockstep)
              llvm::errs() << "non linked yield: " << *yld << "\n";
            return false;
          }
          hadYield = true;
          continue;
        }
      }
      if (!hadYield) {
        if (pc.options.dump_failed_lockstep)
          llvm::errs() << "no yield user: " << *user << "\n";
        return false;
      }
    }

    return true;
  } else {
    if (pc.options.dump_failed_lockstep) {
      llvm::errs() << "inner failed lockstep executable\n";
    }
    return false;
  }
}

static LogicalResult tryRaisingLockStepForOpToStableHLO(
    affine::AffineForOp forOp, IRMapping &mapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  LLVM_DEBUG(llvm::dbgs() << "Trying to lock step execute for " << *forOp
                          << "\n");
  if (isLockStepExecutable(forOp, pc)) {
    LLVM_DEBUG(llvm::dbgs() << "Legal\n");
    return tryRaisingParallelOpToStableHLO(forOp, mapping, builder, maps, pc);
  }
  LLVM_DEBUG(llvm::dbgs() << "Illegal\n");
  if (pc.options.dump_failed_lockstep) {
    llvm::errs() << " failed lockstep of for raise: " << *forOp << "\n";
  }
  return failure();
}

// The op count of `op` once every constant-bound affine.for inside it (and
// `op` itself, if it is one) is unrolled, saturating at 2^40.
static int64_t unrollCost(Operation *op) {
  int64_t body = 1;
  for (Region &r : op->getRegions())
    for (Block &b : r)
      for (Operation &inner : b)
        body = std::min(body + unrollCost(&inner), (int64_t)1 << 40);
  auto forOp = dyn_cast<affine::AffineForOp>(op);
  if (!forOp || !forOp.hasConstantBounds())
    return body;
  int64_t step = forOp.getStepAsInt();
  int64_t trip = (forOp.getConstantUpperBound() -
                  forOp.getConstantLowerBound() + step - 1) /
                 step;
  return std::min(std::max(trip, (int64_t)1) * body, (int64_t)1 << 40);
}

// A batched tridiagonal solve written as a Thomas sweep: per column, a
// forward loop eliminating the lower diagonal and carrying the pivot and the
// solution, then a back substitution loop. Both loops count from 0; with L
// their trip count, the system has L + 1 levels:
//
//   before the loops: pivot = firstDiagonal; x[0] = firstRhs / pivot
//   forward n:        ratio[n + 1] = upper / pivot       (stored)
//                     pivot = diagonal - lower * ratio[n + 1]
//                     x[n + 1] = (rhs - lower * x[n]) / pivot  (stored)
//   backward m:       k = L - 1 - m; x[k] -= ratio[k + 1] * x[k + 1]
//
// The elimination may keep the right-hand side where the new pivot is nearly
// zero, and the products may be masked to zero where the off-diagonal is
// zero (Julia's `x * y * (x != 0)`). The tridiagonal solve does neither.
struct ThomasSweep {
  affine::AffineForOp forward, backward;
  int64_t numIterations;
  unsigned pivotPosition, solutionPosition;
  Value firstDiagonal, firstRhs, lower, diagonal, upper, rhs;
  Value ratio, nextPivot, nextSolution, solution;
  affine::AffineStoreOp ratioStore, eliminatedStore, solutionStore;
  // The forward body's ops that depend on a carried value, stores included,
  // and, in order, those that depend on the pivot only.
  llvm::SmallPtrSet<Operation *, 16> recurrenceOps;
  SmallVector<Operation *> pivotOps;
  // Whether every product is masked on its off-diagonal factor (the lower
  // coefficient forward, the ratio backward), which confines a non-finite
  // value to a row whose off-diagonals are zero, such as an inactive cell.
  bool masked = false;
};

static bool isZeroFloat(Value v) { return matchPattern(v, m_AnyZeroFloat()); }

// The factors of `v` if it is `x * y`, possibly masked as Julia lowers
// `x * y * (x != 0)`: `select(x != 0, x * y, copysign(0, x * y))` or
// `x * y * uitofp(x != 0)`. Sets `maskedFactor` to x if it is masked, to null
// otherwise.
static std::optional<std::pair<Value, Value>>
matchProduct(Value v, Value &maskedFactor) {
  maskedFactor = nullptr;
  // The factor x if `cond` is `x != 0` (or, `negated`, `x == 0`).
  auto testedFactor = [](Value cond, arith::MulFOp product,
                         bool negated) -> Value {
    auto cmp = cond.getDefiningOp<arith::CmpFOp>();
    if (!cmp || !isZeroFloat(cmp.getRhs()) ||
        (cmp.getLhs() != product.getLhs() && cmp.getLhs() != product.getRhs()))
      return nullptr;
    auto pred = cmp.getPredicate();
    bool tests = negated ? pred == arith::CmpFPredicate::OEQ ||
                               pred == arith::CmpFPredicate::UEQ
                         : pred == arith::CmpFPredicate::ONE ||
                               pred == arith::CmpFPredicate::UNE;
    return tests ? cmp.getLhs() : nullptr;
  };
  if (auto mul = v.getDefiningOp<arith::MulFOp>()) {
    for (auto [product, mask] : {std::pair(mul.getLhs(), mul.getRhs()),
                                 std::pair(mul.getRhs(), mul.getLhs())}) {
      auto inner = product.getDefiningOp<arith::MulFOp>();
      auto toFloat = mask.getDefiningOp<arith::UIToFPOp>();
      if (!inner || !toFloat)
        continue;
      maskedFactor = testedFactor(toFloat.getIn(), inner, false);
      if (maskedFactor)
        return std::pair(inner.getLhs(), inner.getRhs());
    }
    return std::pair(mul.getLhs(), mul.getRhs());
  }
  auto select = v.getDefiningOp<arith::SelectOp>();
  if (!select)
    return std::nullopt;
  for (bool kept : {true, false}) {
    Value product = kept ? select.getTrueValue() : select.getFalseValue();
    Value zeroed = kept ? select.getFalseValue() : select.getTrueValue();
    auto inner = product.getDefiningOp<arith::MulFOp>();
    auto copysign = zeroed.getDefiningOp<math::CopySignOp>();
    bool isZeroed =
        isZeroFloat(zeroed) || (copysign && isZeroFloat(copysign.getLhs()) &&
                                copysign.getRhs() == product);
    if (!inner || !isZeroed)
      continue;
    maskedFactor = testedFactor(select.getCondition(), inner, !kept);
    if (maskedFactor)
      return std::pair(inner.getLhs(), inner.getRhs());
  }
  return std::nullopt;
}

// Whether `op`, or an op nested in it, may write `memref` (any memref if
// null).
static bool mayWriteMemRef(Operation *op, Value memref) {
  bool writes = false;
  op->walk([&](Operation *inner) {
    auto iface = dyn_cast<MemoryEffectOpInterface>(inner);
    if (!iface) {
      writes |= !inner->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
      return;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    iface.getEffects(effects);
    for (auto &effect : effects)
      writes |= isa<MemoryEffects::Write>(effect.getEffect()) &&
                (!memref || !effect.getValue() || effect.getValue() == memref);
  });
  return writes;
}

static bool mayWriteMemRefBetween(Operation *from, Operation *to,
                                  Value memref) {
  for (Operation *op = from->getNextNode(); op != to; op = op->getNextNode())
    if (mayWriteMemRef(op, memref))
      return true;
  return false;
}

// The constant offsets from the element `b` accesses to the element `a`
// accesses with its induction variable `ivA` (if any) replaced by
// `offset + sign * ivB` (by `offset` if `ivB` is null).
static std::optional<SmallVector<int64_t>>
accessOffsets(Operation *a, Value ivA, Operation *b, Value ivB, int64_t offset,
              int64_t sign) {
  affine::MemRefAccess accessA(a), accessB(b);
  if (accessA.memref != accessB.memref)
    return std::nullopt;
  MLIRContext *ctx = a->getContext();
  SmallVector<Value> operands;
  auto dim = [&](Value v) {
    auto it = llvm::find(operands, v);
    if (it == operands.end())
      it = operands.insert(operands.end(), v);
    return getAffineDimExpr(it - operands.begin(), ctx);
  };
  // Rewrites every operand as a dimension shared by both accesses.
  auto rewrite = [&](affine::MemRefAccess &access, Value iv) {
    affine::AffineValueMap valueMap;
    access.getAccessMap(&valueMap);
    AffineMap map = valueMap.getAffineMap();
    SmallVector<AffineExpr> dims, syms;
    for (unsigned i = 0, e = map.getNumInputs(); i < e; ++i) {
      Value operand = valueMap.getOperand(i);
      AffineExpr expr = dim(operand);
      if (iv && operand == iv)
        expr =
            ivB ? offset + sign * dim(ivB) : getAffineConstantExpr(offset, ctx);
      (i < map.getNumDims() ? dims : syms).push_back(expr);
    }
    return llvm::map_to_vector(map.getResults(), [&](AffineExpr e) {
      return e.replaceDimsAndSymbols(dims, syms);
    });
  };
  auto exprsA = rewrite(accessA, ivA);
  auto exprsB = rewrite(accessB, Value());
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

static bool sameElement(Operation *a, Value ivA, Operation *b, Value ivB,
                        int64_t offset, int64_t sign) {
  auto offsets = accessOffsets(a, ivA, b, ivB, offset, sign);
  return offsets && llvm::all_equal(*offsets) &&
         (offsets->empty() || offsets->front() == 0);
}

// Whether successive iterations of the loop of `iv` access different
// elements through `op`.
static bool distinctPerIteration(Operation *op, Value iv) {
  auto offsets = accessOffsets(op, iv, op, iv, 1, 1);
  return offsets && llvm::any_of(*offsets, [](int64_t o) { return o != 0; });
}

// Whether `a` and `b` are one value, or loads of one element in one block
// with no write to it between them.
static bool sameValue(Value a, Value b, Value iv) {
  if (a == b)
    return true;
  auto loadA = a.getDefiningOp<affine::AffineLoadOp>();
  auto loadB = b.getDefiningOp<affine::AffineLoadOp>();
  if (!loadA || !loadB || loadA->getBlock() != loadB->getBlock() ||
      !sameElement(loadA, iv, loadB, iv, 0, 1))
    return false;
  if (loadB->isBeforeInBlock(loadA))
    std::swap(loadA, loadB);
  return !mayWriteMemRefBetween(loadA, loadB, loadA.getMemref());
}

// The forward body, with the pivot carried at `pivotPosition`.
static bool matchThomasForward(ThomasSweep &sweep, unsigned pivotPosition) {
  affine::AffineForOp forward = sweep.forward;
  Block *body = forward.getBody();
  Value iv = forward.getInductionVar();
  auto yield = cast<affine::AffineYieldOp>(body->getTerminator());
  unsigned solutionPosition = 1 - pivotPosition;
  BlockArgument pivot = forward.getRegionIterArgs()[pivotPosition];
  BlockArgument solution = forward.getRegionIterArgs()[solutionPosition];
  Value nextPivot = yield.getOperand(pivotPosition);
  Value nextSolution = yield.getOperand(solutionPosition);

  // nextPivot = diagonal - lower * (upper / pivot)
  auto pivotUpdate = nextPivot.getDefiningOp<arith::SubFOp>();
  Value pivotMask, solutionMask;
  auto pivotProduct = pivotUpdate
                          ? matchProduct(pivotUpdate.getRhs(), pivotMask)
                          : std::nullopt;
  if (!pivotProduct)
    return false;
  Value ratio, lower, upper;
  for (auto [r, l] :
       {*pivotProduct, std::pair(pivotProduct->second, pivotProduct->first)})
    if (auto division = r.getDefiningOp<arith::DivFOp>();
        division && division.getRhs() == pivot) {
      ratio = r;
      lower = l;
      upper = division.getLhs();
    }
  if (!ratio)
    return false;

  // nextSolution = (rhs - lower * solution) / nextPivot, possibly as
  // select(|nextPivot| > eps, that, rhs).
  Value eliminated = nextSolution, guardRhs;
  if (auto select = nextSolution.getDefiningOp<arith::SelectOp>()) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
    auto abs = cmp ? cmp.getLhs().getDefiningOp<math::AbsFOp>() : nullptr;
    if (!abs || abs.getOperand() != nextPivot ||
        !matchPattern(cmp.getRhs(), m_Constant()))
      return false;
    using P = arith::CmpFPredicate;
    P pred = cmp.getPredicate();
    bool keepsAbove =
        llvm::is_contained({P::OGT, P::UGT, P::OGE, P::UGE}, pred);
    if (!keepsAbove &&
        !llvm::is_contained({P::OLT, P::ULT, P::OLE, P::ULE}, pred))
      return false;
    eliminated = keepsAbove ? select.getTrueValue() : select.getFalseValue();
    guardRhs = keepsAbove ? select.getFalseValue() : select.getTrueValue();
  }
  auto division = eliminated.getDefiningOp<arith::DivFOp>();
  auto numerator = division && division.getRhs() == nextPivot
                       ? division.getLhs().getDefiningOp<arith::SubFOp>()
                       : nullptr;
  auto product =
      numerator ? matchProduct(numerator.getRhs(), solutionMask) : std::nullopt;
  if (!product || (product->first != solution && product->second != solution))
    return false;
  Value rhs = numerator.getLhs();
  Value solutionLower =
      product->first == solution ? product->second : product->first;
  if (!sameValue(solutionLower, lower, iv) ||
      (guardRhs && !sameValue(guardRhs, rhs, iv)))
    return false;

  // The ops depending on a carried value, and among them those depending on
  // the carried solution.
  llvm::DenseSet<Value> recurrent = {pivot, solution};
  llvm::DenseSet<Value> solutionDependent = {solution};
  auto uses = [](Operation *op, const llvm::DenseSet<Value> &values) {
    return op
        ->walk([&](Operation *inner) {
          return llvm::any_of(inner->getOperands(),
                              [&](Value v) { return values.contains(v); })
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        })
        .wasInterrupted();
  };
  for (Operation &op : body->without_terminator()) {
    if (!uses(&op, recurrent))
      continue;
    sweep.recurrenceOps.insert(&op);
    recurrent.insert(op.result_begin(), op.result_end());
    if (uses(&op, solutionDependent))
      solutionDependent.insert(op.result_begin(), op.result_end());
    else if (!isa<affine::AffineStoreOp>(op))
      sweep.pivotOps.push_back(&op);
  }
  if (llvm::any_of(SmallVector<Value>{lower, upper, rhs, pivotUpdate.getLhs()},
                   [&](Value v) { return recurrent.contains(v); }) ||
      solutionDependent.contains(nextPivot))
    return false;

  // The body writes only the ratio and the solution, stores whose element
  // changes every iteration; the rest of the recurrence is pure.
  for (Operation &op : body->without_terminator()) {
    auto store = dyn_cast<affine::AffineStoreOp>(op);
    if (store && store.getValue() == ratio && !sweep.ratioStore)
      sweep.ratioStore = store;
    else if (store && store.getValue() == nextSolution &&
             !sweep.eliminatedStore)
      sweep.eliminatedStore = store;
    else if (mayWriteMemRef(&op, Value()) ||
             (sweep.recurrenceOps.contains(&op) &&
              (!isMemoryEffectFree(&op) || op.getNumRegions())))
      return false;
  }
  auto ratioStore = sweep.ratioStore, eliminatedStore = sweep.eliminatedStore;
  if (!ratioStore || !eliminatedStore ||
      ratioStore.getMemref() == eliminatedStore.getMemref() ||
      !distinctPerIteration(ratioStore, iv) ||
      !distinctPerIteration(eliminatedStore, iv))
    return false;

  // Nothing reads what the loop writes, but for the right-hand side of the
  // level about to be stored.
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
  sweep.masked = pivotMask && pivotMask == lower && solutionMask &&
                 solutionMask == solutionLower;
  return true;
}

// Level 0, before the forward loop: x[0] = firstRhs / pivot, stored where
// the forward loop's iteration -1 would store it.
static bool matchThomasFirstLevel(ThomasSweep &sweep) {
  affine::AffineForOp forward = sweep.forward;
  Value memref = sweep.eliminatedStore.getMemref();
  Value firstPivot = forward.getInits()[sweep.pivotPosition];
  Value firstSolution = forward.getInits()[sweep.solutionPosition];

  affine::AffineStoreOp store;
  for (Operation *op = forward->getPrevNode(); op && !store;
       op = op->getPrevNode())
    if (auto s = dyn_cast<affine::AffineStoreOp>(op);
        s && s.getMemref() == memref)
      store = s;
  if (!store || mayWriteMemRefBetween(store, forward, memref) ||
      !sameElement(sweep.eliminatedStore, forward.getInductionVar(), store,
                   Value(), -1, 0))
    return false;
  auto division = store.getValue().getDefiningOp<arith::DivFOp>();
  if (!division || division.getRhs() != firstPivot)
    return false;

  // The carried solution starts as the stored value, or as a reload of it.
  if (firstSolution != store.getValue()) {
    auto reload = firstSolution.getDefiningOp<affine::AffineLoadOp>();
    if (!reload || reload->getBlock() != forward->getBlock() ||
        !store->isBeforeInBlock(reload) ||
        !sameElement(reload, Value(), store, Value(), 0, 0))
      return false;
  }
  sweep.firstDiagonal = firstPivot;
  sweep.firstRhs = division.getLhs();
  return true;
}

// The back substitution, the next op after the forward loop that has memory
// effects. It carries the solution of the level above, or reloads it.
static bool matchThomasBackward(ThomasSweep &sweep) {
  affine::AffineForOp forward = sweep.forward;
  Operation *next = forward->getNextNode();
  while (next && isMemoryEffectFree(next))
    next = next->getNextNode();
  auto backward = dyn_cast_or_null<affine::AffineForOp>(next);
  int64_t numIterations = sweep.numIterations;
  if (!backward || !backward.hasConstantBounds() ||
      backward.getConstantLowerBound() != 0 ||
      backward.getConstantUpperBound() != numIterations ||
      backward.getStepAsInt() != 1 || backward.getNumRegionIterArgs() > 1)
    return false;
  Value carried;
  if (backward.getNumRegionIterArgs() == 1) {
    if (backward.getInits()[0] != forward.getResult(sweep.solutionPosition))
      return false;
    carried = backward.getRegionIterArgs()[0];
  }

  Block *body = backward.getBody();
  Value m = backward.getInductionVar(), n = forward.getInductionVar();
  Value memref = sweep.eliminatedStore.getMemref();
  affine::AffineStoreOp store;
  for (Operation &op : body->without_terminator()) {
    auto s = dyn_cast<affine::AffineStoreOp>(op);
    if (s && !store)
      store = s;
    else if (mayWriteMemRef(&op, Value()))
      return false;
  }
  // Iteration m stores level L - 1 - m, eliminated by forward iteration
  // L - 2 - m, as x[k] - ratio[k + 1] * x[k + 1].
  if (!store || store.getMemref() != memref ||
      !sameElement(sweep.eliminatedStore, n, store, m, numIterations - 2, -1))
    return false;
  Value solution = store.getValue();
  if (carried &&
      cast<affine::AffineYieldOp>(body->getTerminator()).getOperand(0) !=
          solution)
    return false;
  auto update = solution.getDefiningOp<arith::SubFOp>();
  auto current =
      update ? update.getLhs().getDefiningOp<affine::AffineLoadOp>() : nullptr;
  Value mask;
  auto product = update ? matchProduct(update.getRhs(), mask) : std::nullopt;
  if (!current || !product || current->getBlock() != body ||
      !current->isBeforeInBlock(store) ||
      !sameElement(current, m, store, m, 0, 1))
    return false;
  // ratio[k + 1] and x[k + 1], stored by forward iteration L - 1 - m.
  auto storedAbove = [&](Value v, affine::AffineStoreOp forwardStore) {
    auto load = v.getDefiningOp<affine::AffineLoadOp>();
    return load && sameElement(forwardStore, n, load, m, numIterations - 1, -1);
  };
  auto isRatio = [&](Value v) { return storedAbove(v, sweep.ratioStore); };
  auto isAbove = [&](Value v) {
    return carried ? v == carried : storedAbove(v, sweep.eliminatedStore);
  };
  if (!(isRatio(product->first) && isAbove(product->second)) &&
      !(isRatio(product->second) && isAbove(product->first)))
    return false;
  bool otherReads = false;
  body->walk([&](affine::AffineLoadOp load) {
    Value v = load.getResult();
    otherReads |= (load.getMemref() == memref ||
                   load.getMemref() == sweep.ratioStore.getMemref()) &&
                  load != current && !isRatio(v) && (carried || !isAbove(v));
  });
  if (otherReads)
    return false;

  sweep.backward = backward;
  sweep.solution = solution;
  sweep.masked &= mask && isRatio(mask);
  sweep.solutionStore = store;
  return true;
}

static std::optional<ThomasSweep>
matchThomasSweep(affine::AffineForOp forward) {
  if (!forward.hasConstantBounds() || forward.getConstantLowerBound() != 0 ||
      forward.getConstantUpperBound() < 1 || forward.getStepAsInt() != 1 ||
      forward.getNumRegionIterArgs() != 2)
    return std::nullopt;
  Type type = forward.getRegionIterArgs()[0].getType();
  if (!isa<Float32Type, Float64Type>(type) ||
      forward.getRegionIterArgs()[1].getType() != type)
    return std::nullopt;
  for (unsigned pivotPosition : {0u, 1u}) {
    ThomasSweep sweep;
    sweep.forward = forward;
    sweep.numIterations = forward.getConstantUpperBound();
    if (matchThomasForward(sweep, pivotPosition) &&
        matchThomasFirstLevel(sweep) && matchThomasBackward(sweep))
      return sweep;
  }
  return std::nullopt;
}

// Raises a Thomas sweep (see ThomasSweep) to one tridiagonal solve of every
// column. The coefficients are raised in lockstep across the levels and
// solved together; a loop over the pivots alone recomputes the ratios the
// sweep stores; the sweep's stores then write the ratios and the solution.
//
// Raising the forward loop also raises the back substitution after it, which
// it marks raised by mapping the back substitution op.
static LogicalResult tryRaisingThomasSweepToStableHLO(
    ThomasSweep &sweep, IRMapping &parentMapping, OpBuilder &builder,
    llvm::DenseMap<Value, affine::AffineValueMap> &maps, ParallelContext pc) {
  IRMapping mapping = parentMapping;
  affine::AffineForOp forward = sweep.forward;
  affine::AffineForOp backward = sweep.backward;
  bool strip = pc.options.strip_llvm_debuginfo;
  Location loc = rewriteLocation(forward.getLoc(), strip);
  MLIRContext *ctx = forward.getContext();
  int64_t numIterations = sweep.numIterations;
  int64_t numLevels = numIterations + 1;
  Type elemTy = forward.getRegionIterArgs()[0].getType();

  Value forwardIV = forward.getInductionVar();
  auto forwardRange = getIVRange(forwardIV);
  auto forwardPc = pc.add(forward);
  if (!forwardRange || !forwardPc)
    return failure();
  Value backwardIV = backward.getInductionVar();
  auto backwardRange = getIVRange(backwardIV);
  auto backwardPc = pc.add(backward);
  if (!backwardRange || !backwardPc)
    return failure();

  // A raised value as a tensor over every lane of `lanePc`, in its IV order.
  auto lanes = [&](IRMapping &m, Value v, ParallelContext &lanePc) -> Value {
    Value raised = m.lookupOrNull(v);
    if (!raised || !maps.count(raised))
      return nullptr;
    auto broadcast =
        expandAndBroadcast(builder, raised, maps.lookup(raised), lanePc);
    return broadcast ? broadcast->v : nullptr;
  };
  auto identityMap = [&](ParallelContext &lanePc) {
    return affine::AffineValueMap(
        AffineMap::getMultiDimIdentityMap(lanePc.ivs.size(), ctx), lanePc.ivs);
  };

  // The coefficients of every level, in lockstep across the forward loop.
  emitIVToStableHLO(builder, forwardIV, *forwardRange, mapping, maps, strip);
  for (Operation &op : forward.getBody()->without_terminator()) {
    if (sweep.recurrenceOps.contains(&op))
      continue;
    if (tryRaisingOpToStableHLO(&op, mapping, builder, maps, *forwardPc)
            .failed())
      return failure();
  }
  Value lower = lanes(mapping, sweep.lower, *forwardPc);
  Value diagonal = lanes(mapping, sweep.diagonal, *forwardPc);
  Value upper = lanes(mapping, sweep.upper, *forwardPc);
  Value rhs = lanes(mapping, sweep.rhs, *forwardPc);
  Value firstDiagonal = lanes(mapping, sweep.firstDiagonal, pc);
  Value firstRhs = lanes(mapping, sweep.firstRhs, pc);
  if (!lower || !diagonal || !upper || !rhs || !firstDiagonal || !firstRhs)
    return failure();
  Value firstPivot = firstDiagonal;

  // The diagonals and right-hand side of every column, [lanes..., level],
  // and their solution.
  auto batchShape = pc.getTensorType(elemTy).getShape();
  int64_t levelAxis = batchShape.size();
  auto withTrailing = [&](ArrayRef<int64_t> trailing) {
    SmallVector<int64_t> shape(batchShape);
    shape.append(trailing.begin(), trailing.end());
    return shape;
  };
  auto levelTy = RankedTensorType::get(withTrailing({1}), elemTy);
  Value zeroLevel = stablehlo::ConstantOp::create(
      builder, loc, levelTy, cast<ElementsAttr>(makeAttr(levelTy, 0)));
  firstDiagonal = stablehlo::ReshapeOpCreate(builder, loc, firstDiagonal,
                                             levelTy.getShape());
  firstRhs =
      stablehlo::ReshapeOpCreate(builder, loc, firstRhs, levelTy.getShape());
  Value dl = stablehlo::ConcatenateOp::create(
      builder, loc, ValueRange{zeroLevel, lower}, levelAxis);
  Value d = stablehlo::ConcatenateOp::create(
      builder, loc, ValueRange{firstDiagonal, diagonal}, levelAxis);
  Value du = stablehlo::ConcatenateOp::create(
      builder, loc, ValueRange{upper, zeroLevel}, levelAxis);
  Value b = stablehlo::ConcatenateOp::create(
      builder, loc, ValueRange{firstRhs, rhs}, levelAxis);
  auto slice = [&](Value v, int64_t start, int64_t limit) -> Value {
    SmallVector<int64_t> starts(levelAxis + 1, 0),
        limits(withTrailing({limit})), strides(levelAxis + 1, 1);
    starts[levelAxis] = start;
    return stablehlo::SliceOpCreate(builder, loc, v, starts, limits, strides);
  };
  if (sweep.masked) {
    // The masked sweep keeps a non-finite diagonal or right-hand side in a
    // row that no off-diagonal couples to its neighbours, such as an inactive
    // cell, while the solve would spread it. Such rows are solved as
    // 1 * x = 0 instead.
    auto levelsTy = cast<RankedTensorType>(d.getType());
    auto boolTy = levelsTy.clone(builder.getI1Type());
    Value zeros = stablehlo::ConstantOp::create(
        builder, loc, levelsTy, cast<ElementsAttr>(makeAttr(levelsTy, 0)));
    Value ones = stablehlo::ConstantOp::create(
        builder, loc, levelsTy, cast<ElementsAttr>(makeAttr(levelsTy, 1)));
    // dl[k + 1] couples row k + 1 to row k, du[k - 1] row k - 1 to row k.
    Value dlBelow = stablehlo::ConcatenateOp::create(
        builder, loc, ValueRange{slice(dl, 1, numLevels), zeroLevel},
        levelAxis);
    Value duAbove = stablehlo::ConcatenateOp::create(
        builder, loc, ValueRange{zeroLevel, slice(du, 0, numIterations)},
        levelAxis);
    Value finiteDiagonal =
        stablehlo::IsFiniteOp::create(builder, loc, boolTy, d);
    Value finiteRhs = stablehlo::IsFiniteOp::create(builder, loc, boolTy, b);
    Value inactive = stablehlo::NotOp::create(
        builder, loc,
        stablehlo::AndOp::create(builder, loc, finiteDiagonal, finiteRhs));
    for (Value coupling : {dl, du, dlBelow, duAbove})
      inactive = stablehlo::AndOp::create(
          builder, loc, inactive,
          stablehlo::CompareOp::create(builder, loc, coupling, zeros,
                                       stablehlo::ComparisonDirection::EQ));
    d = stablehlo::SelectOp::create(builder, loc, inactive, ones, d);
    b = stablehlo::SelectOp::create(builder, loc, inactive, zeros, b);
  }
  b = stablehlo::ReshapeOpCreate(builder, loc, b, withTrailing({numLevels, 1}));
  auto infoTy = RankedTensorType::get(batchShape, builder.getI32Type());
  auto solve = enzymexla::TridiagonalSolveOp::create(builder, loc, b.getType(),
                                                     infoTy, dl, d, du, b);
  Value solution = stablehlo::ReshapeOpCreate(builder, loc, solve.getX(),
                                              withTrailing({numLevels}));
  auto levels = [&](int64_t start, int64_t limit) {
    return slice(solution, start, limit);
  };

  // The ratios, from a loop over the pivots: the pivot ops of the forward
  // body, raised again with each level's coefficients.
  auto indexTy = RankedTensorType::get({}, builder.getI64Type());
  auto indexConst = [&](int64_t v) -> Value {
    return stablehlo::ConstantOp::create(
        builder, loc, indexTy, cast<ElementsAttr>(makeAttr(indexTy, v)));
  };
  auto ratiosTy = forwardPc->getTensorType(elemTy);
  Value inits[] = {
      indexConst(0), firstPivot,
      stablehlo::ConstantOp::create(builder, loc, ratiosTy,
                                    cast<ElementsAttr>(makeAttr(ratiosTy, 0)))};
  auto pivotLoop = stablehlo::WhileOp::create(builder, loc, inits);
  Block *cond = new Block(), *body = new Block();
  pivotLoop->getRegion(0).push_back(cond);
  pivotLoop->getRegion(1).push_back(body);
  for (Block *block : {cond, body})
    for (Value init : inits)
      block->addArgument(init.getType(), loc);
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(cond);
    Value inBounds = stablehlo::CompareOp::create(
        builder, loc, cond->getArgument(0), indexConst(numIterations),
        stablehlo::ComparisonDirection::LT);
    stablehlo::ReturnOp::create(builder, loc, inBounds);
  }
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body);
    Value level = body->getArgument(0);
    Value pivot = body->getArgument(1);
    Value ratios = body->getArgument(2);
    IRMapping levelMapping = mapping;
    levelMapping.map(sweep.forward.getRegionIterArgs()[sweep.pivotPosition],
                     pivot);
    maps[pivot] = identityMap(pc);

    // Each value of the forward body the pivot ops read, at this level.
    SmallVector<Value> levelStarts(levelAxis, indexConst(0));
    levelStarts.push_back(level);
    // The induction variable is the level itself; values defined outside
    // the forward body keep their raised value.
    levelMapping.map(forwardIV, level);
    maps[level] = affine::AffineValueMap(AffineMap::get(ctx), {});
    Block *forwardBody = forward.getBody();
    llvm::SmallPtrSet<Value, 8> atLevels;
    for (Operation *op : sweep.pivotOps) {
      for (Value operand : op->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || def->getBlock() != forwardBody ||
            sweep.recurrenceOps.contains(def) ||
            !atLevels.insert(operand).second)
          continue;
        Value all = lanes(mapping, operand, *forwardPc);
        if (!all)
          return abandonWhileBody(body, builder, loc);
        Value atLevel = stablehlo::DynamicSliceOp::create(
            builder, loc, all, levelStarts, levelTy.getShape());
        atLevel = stablehlo::ReshapeOpCreate(builder, loc, atLevel, batchShape);
        levelMapping.map(operand, atLevel);
        maps[atLevel] = identityMap(pc);
      }
      if (tryRaisingOpToStableHLO(op, levelMapping, builder, maps, pc).failed())
        return abandonWhileBody(body, builder, loc);
    }
    Value ratio = lanes(levelMapping, sweep.ratio, pc);
    Value nextPivot = lanes(levelMapping, sweep.nextPivot, pc);
    if (!ratio || !nextPivot)
      return abandonWhileBody(body, builder, loc);
    ratio = stablehlo::ReshapeOpCreate(builder, loc, ratio, levelTy.getShape());
    ratios = stablehlo::DynamicUpdateSliceOp::create(builder, loc, ratios,
                                                     ratio, levelStarts);
    Value nextLevel =
        stablehlo::AddOp::create(builder, loc, level, indexConst(1));
    stablehlo::ReturnOp::create(builder, loc,
                                ValueRange{nextLevel, nextPivot, ratios});
  }
  Value lastPivot = pivotLoop.getResult(1);
  Value ratios = pivotLoop.getResult(2);
  assert(lastPivot.getType() == pc.getTensorType(elemTy));
  maps[lastPivot] = identityMap(pc);
  maps[ratios] = identityMap(*forwardPc);

  // The forward loop stores the ratios, and for the solution of levels 1 to
  // L what the back substitution leaves there.
  Value solvedLevels = levels(1, numLevels);
  maps[solvedLevels] = identityMap(*forwardPc);
  mapping.map(sweep.ratio, ratios);
  mapping.map(sweep.nextSolution, solvedLevels);
  for (Operation *store :
       {sweep.ratioStore.getOperation(), sweep.eliminatedStore.getOperation()})
    if (tryRaisingOpToStableHLO(store, mapping, builder, maps, *forwardPc)
            .failed())
      return failure();

  // Iteration m of the back substitution solves level L - 1 - m.
  emitIVToStableHLO(builder, backwardIV, *backwardRange, mapping, maps, strip);
  Value backwardLevels = stablehlo::ReverseOp::create(
      builder, loc, levels(0, numIterations), SmallVector<int64_t>{levelAxis});
  maps[backwardLevels] = identityMap(*backwardPc);
  mapping.map(sweep.solution, backwardLevels);
  if (tryRaisingOpToStableHLO(sweep.solutionStore, mapping, builder, maps,
                              *backwardPc)
          .failed())
    return failure();

  auto level = [&](int64_t k) -> Value {
    Value v =
        stablehlo::ReshapeOpCreate(builder, loc, levels(k, k + 1), batchShape);
    maps[v] = identityMap(pc);
    return v;
  };
  mapping.map(forward.getResult(sweep.pivotPosition), lastPivot);
  mapping.map(forward.getResult(sweep.solutionPosition), level(numIterations));
  if (backward.getNumResults())
    mapping.map(backward.getResult(0), level(0));
  mapping.map(backward.getOperation(), backward.getOperation());

  parentMapping = mapping;
  return success();
}

// A constant global with a dense initializer (a kernel-local lookup table
// the optimizer promoted to rodata) is a tensor the module already holds.
static DenseElementsAttr constantGlobalInitializer(LLVM::AddressOfOp addr) {
  auto g = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
      addr, addr.getGlobalNameAttr());
  if (!g || !g.getConstant())
    return nullptr;
  auto dense = dyn_cast_or_null<DenseElementsAttr>(g.getValueOrNull());
  if (!dense || !isXLACompatiblePrimitive(dense.getElementType()))
    return nullptr;
  return dense;
}

static LogicalResult
tryRaisingOpToStableHLO(Operation *op, IRMapping &mapping, OpBuilder &builder,
                        llvm::DenseMap<Value, affine::AffineValueMap> &maps,
                        ParallelContext pc) {

  // Affine load inside a loop becomes a slice
  if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
    // A pointer read inside the kernel is no value a tensor holds.
    if (isa<LLVM::LLVMPointerType>(loadOp.getType()))
      return failure();
    affine::MemRefAccess access(loadOp);

    affine::AffineValueMap accessValueMap;
    access.getAccessMap(&accessValueMap);
    prependLaneDims(access.memref, accessValueMap, maps);
    // See tryRaisingForOpToStableHLOUnroll
    accessValueMap.composeSimplifyAndCanonicalize();

    auto inputTen = mapping.lookupOrNull(access.memref);
    if (!inputTen)
      return failure();

    auto outputShapeOr = affineMapShape(accessValueMap, pc);
    if (failed(outputShapeOr))
      return failure();
    SmallVector<int64_t> outputShape = *outputShapeOr;

    SmallVector<int64_t> strides;
    SmallVector<int64_t> reverseDims;

    bool dynIndices = llvm::any_of(accessValueMap.getOperands(), [](Value iv) {
      return affine::isAffineForInductionVar(iv);
    });

    bool emitAsGather =
        affineMapToSlice(accessValueMap, strides, reverseDims, pc).failed() ||
        (dynIndices &&
         llvm::any_of(strides, [](int64_t stride) { return stride != 1; })) ||
        needsGeneralScatterGather(accessValueMap, pc) ||
        usesLaneTensorIV(accessValueMap, mapping, pc);

    if (emitAsGather) {
      SmallVector<Value> lIndices;
      for (auto E : accessValueMap.getAffineMap().getResults()) {
        auto expanded = expandAffineExpr(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo), E,
            accessValueMap.getOperands(), mapping, maps,
            accessValueMap.getAffineMap().getNumDims(), pc);
        if (failed(expanded))
          return failure();
        auto [idx, idxMap] = *expanded;
        maps[idx] = idxMap;
        lIndices.push_back(idx);
      }

      Value res = emitLoadAsGather(
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          inputTen, lIndices, builder, maps, pc);
      if (!res) {
        return op->emitError("failed to raise load (indices of rank > 1)")
               << *op;
      }
      mapping.map(loadOp.getResult(), res);
      return success();
    }

    auto T = RankedTensorType::get(
        outputShape,
        cast<RankedTensorType>(inputTen.getType()).getElementType());

    Value newVal;

    if (dynIndices) {
      SmallVector<Value> startIndices;

      for (auto E : accessValueMap.getAffineMap().getResults()) {
        AffineExpr exprToEmit = E;
        if (!E.isSymbolicOrConstant()) {
          auto iv = getIVForExpr(accessValueMap, E);
          if (pc.isParallelIV(iv)) {
            auto r = computeExprRange(accessValueMap, E);
            auto lb = r->step < 0 ? r->ub - r->step : r->lb;
            exprToEmit = mlir::getAffineConstantExpr(lb, iv.getContext());
          }
        }

        auto expanded = expandAffineExpr(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            exprToEmit, accessValueMap.getOperands(), mapping, maps,
            accessValueMap.getAffineMap().getNumDims(), pc);
        if (failed(expanded))
          return failure();
        Value startIndex = std::get<0>(*expanded);

        startIndices.push_back(startIndex);
      }

      // A lane range wider than the buffer (a guarded read `if (q < 2)
      // Bo[q][d]` over three lanes of a 2-row scratch) would slice past
      // the buffer, an op no verifier accepts. Pad the buffer out to the
      // range; the guard's select discards the padded lanes.
      auto inTy = cast<RankedTensorType>(inputTen.getType());
      SmallVector<int64_t> padHigh(outputShape.size(), 0);
      bool pad = false;
      for (auto [d, sz] : llvm::enumerate(outputShape))
        if (d < (size_t)inTy.getRank() && !inTy.isDynamicDim(d) &&
            inTy.getDimSize(d) < sz) {
          padHigh[d] = sz - inTy.getDimSize(d);
          pad = true;
        }
      if (pad) {
        SmallVector<int64_t> zeros(outputShape.size(), 0);
        auto zeroTy = RankedTensorType::get({}, inTy.getElementType());
        Value zero = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            zeroTy, cast<ElementsAttr>(makeAttr(zeroTy, 0)));
        inputTen = stablehlo::PadOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            inputTen, zero, zeros, padHigh, zeros);
      }
      // A rank-0 buffer has nothing to slice (and a rank-0 dynamic_slice
      // prints in a form no parser reads back); the tensor is the value.
      if (startIndices.empty())
        newVal = inputTen.getType() == T
                     ? inputTen
                     : stablehlo::ReshapeOpCreate(
                           builder,
                           rewriteLocation(op->getLoc(),
                                           pc.options.strip_llvm_debuginfo),
                           inputTen, T.getShape());
      else
        newVal = stablehlo::DynamicSliceOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            inputTen, startIndices, outputShape);
    } else {
      bool needSlice = false;
      bool needPad = false;

      SmallVector<int64_t> startIndices;
      SmallVector<int64_t> limitIndices;

      SmallVector<int64_t> padLow;
      SmallVector<int64_t> padHigh;

      bool hasDynamicEdgePadding = llvm::any_of(
          cast<RankedTensorType>(inputTen.getType()).getShape(),
          [](int64_t s) { return s == mlir::ShapedType::kDynamic; });
      SmallVector<Value> dynPadLow;
      SmallVector<Value> dynPadHigh;
      SmallVector<Value> dynPaddingInterior;
      auto i64Ty = builder.getI64Type();
      auto ti64Ty = RankedTensorType::get({1}, i64Ty);

      for (auto [i, T] : llvm::enumerate(llvm::zip_equal(
               accessValueMap.getAffineMap().getResults(), strides,
               cast<RankedTensorType>(inputTen.getType()).getShape()))) {
        auto E = std::get<0>(T);
        auto stride = std::get<1>(T);
        auto sz = std::get<2>(T);

        int64_t start, limit;
        if (auto constOp = dyn_cast<AffineConstantExpr>(E)) {
          start = constOp.getValue();
          limit = constOp.getValue() + 1;
          stride = 1;
        } else {
          auto range = computeExprRange(accessValueMap, E);
          if (!range.has_value())
            return failure();
          start = range->step < 0 ? range->ub - range->step : range->lb;
          limit = range->step < 0 ? range->lb - range->step : range->ub;
        }

        needSlice |= sz != (limit - start) / stride;

        int64_t pLow = 0;
        int64_t pHigh = 0;

        if (start < 0) {
          pLow = -start;
          start = 0;
          limit += pLow;
        }

        if (hasDynamicEdgePadding) {
          needPad = true;
          needSlice = true;

          auto pLowVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({pLow})));
          dynPadLow.push_back(pLowVal);

          auto szVal = stablehlo::GetDimensionSizeOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              inputTen, i);

          auto szVal64 = stablehlo::ConvertOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              RankedTensorType::get({}, builder.getI64Type()), szVal);

          auto szVal1D_Cast = stablehlo::ReshapeOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              szVal64, ti64Ty.getShape());

          auto limitVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({limit})));

          auto sumVal = stablehlo::AddOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              szVal1D_Cast, pLowVal);
          auto diffVal = stablehlo::SubtractOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              limitVal, sumVal);

          auto zeroVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));
          auto pHighVal = stablehlo::MaxOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              diffVal, zeroVal);

          dynPadHigh.push_back(pHighVal);
        } else {
          if (limit > sz + pLow) {
            pHigh = limit - (sz + pLow);
          }

          if (pLow != 0 || pHigh != 0) {
            needPad = true;
            needSlice = true;
          }
        }

        padLow.push_back(pLow);
        padHigh.push_back(pHigh);

        startIndices.push_back(start);
        limitIndices.push_back(limit);
      }

      if (needPad) {
        auto elemType =
            cast<RankedTensorType>(inputTen.getType()).getElementType();
        auto tensorType = RankedTensorType::get({}, elemType);
        auto padVal = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            tensorType, cast<ElementsAttr>(makeAttr(tensorType, 0)));

        if (hasDynamicEdgePadding) {
          auto edgePaddingLow = stablehlo::ConcatenateOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              dynPadLow, 0);
          auto edgePaddingHigh = stablehlo::ConcatenateOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              dynPadHigh, 0);

          auto interiorPadding0 = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));

          auto interiorPadding = stablehlo::ConcatenateOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              SmallVector<Value>(dynPadLow.size(), interiorPadding0), 0);

          SmallVector<int64_t> paddedShape(
              cast<RankedTensorType>(inputTen.getType()).getShape().size(),
              ShapedType::kDynamic);

          inputTen = stablehlo::DynamicPadOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              cast<RankedTensorType>(inputTen.getType()).clone(paddedShape),
              inputTen, padVal, edgePaddingLow, edgePaddingHigh,
              interiorPadding);
        } else {
          SmallVector<int64_t> paddedShape;
          SmallVector<int64_t> interior(
              cast<RankedTensorType>(inputTen.getType()).getShape().size(), 0);
          for (auto [sz, low, high] :
               llvm::zip(cast<RankedTensorType>(inputTen.getType()).getShape(),
                         padLow, padHigh)) {
            paddedShape.push_back(sz + low + high);
          }

          inputTen = stablehlo::PadOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              cast<RankedTensorType>(inputTen.getType()).clone(paddedShape),
              inputTen, padVal, padLow, padHigh, interior);
        }
      }

      if (needSlice) {
        newVal = stablehlo::SliceOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            inputTen, startIndices, limitIndices, strides);
      } else {
        newVal = inputTen;
      }
    }

    if (reverseDims.size())
      newVal = stablehlo::ReverseOp::create(
          builder,
          rewriteLocation(inputTen.getLoc(), pc.options.strip_llvm_debuginfo),
          newVal, reverseDims);

    SmallVector<AffineExpr> dynExprs;
    SmallVector<int64_t> dynShape;

    AffineMap affineMap = accessValueMap.getAffineMap();
    for (auto [S, E] : llvm::zip_equal(outputShape, affineMap.getResults())) {
      if (!E.isSymbolicOrConstant() &&
          pc.isParallelIV(getIVForExpr(accessValueMap, E))) {
        dynExprs.push_back(E);
        dynShape.push_back(S);
      }
    }

    auto val = loadOp.getResult();

    newVal = stablehlo::ReshapeOpCreate(
        builder,
        rewriteLocation(newVal.getLoc(), pc.options.strip_llvm_debuginfo),
        newVal, dynShape);
    affine::AffineValueMap dynAffineValueMap(
        AffineMap::get(affineMap.getNumDims(), affineMap.getNumSymbols(),
                       dynExprs, newVal.getContext()),
        accessValueMap.getOperands());
    // A load of the whole buffer is the buffer's tensor itself, and its
    // map is recorded on that value: a second such load, over other
    // variables, would overwrite it, and the two would read as one. The
    // second load gets a value of its own: an identity reshape, created
    // directly, as ReshapeOpCreate folds one away and would hand back the
    // buffer's tensor.
    auto recorded = maps.find(newVal);
    if (recorded != maps.end() &&
        (recorded->second.getAffineMap() != dynAffineValueMap.getAffineMap() ||
         recorded->second.getOperands() != dynAffineValueMap.getOperands()))
      newVal = stablehlo::ReshapeOp::create(
          builder,
          rewriteLocation(newVal.getLoc(), pc.options.strip_llvm_debuginfo),
          newVal.getType(), newVal);
    mapping.map(val, newVal);
    maps[newVal] = dynAffineValueMap;

    return success();
  }

  // Affine store inside a loop becomes a dynamic_update_slice
  if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
    auto operand = mapping.lookupOrNull(storeOp.getMemref());
    auto update = mapping.lookupOrNull(storeOp.getValue());
    if (!operand || !update)
      return failure();

    affine::MemRefAccess access(storeOp);

    affine::AffineValueMap accessValueMap;
    access.getAccessMap(&accessValueMap);
    prependLaneDims(access.memref, accessValueMap, maps);
    // See tryRaisingForOpToStableHLOUnroll
    accessValueMap.composeSimplifyAndCanonicalize();

    SmallVector<int64_t> strides;
    SmallVector<int64_t> reverseDims;

    bool emitAsScatter =
        affineMapToSlice(accessValueMap, strides, reverseDims, pc).failed() ||
        llvm::any_of(strides, [](int64_t stride) { return stride != 1; }) ||
        needsGeneralScatterGather(accessValueMap, pc) ||
        usesLaneTensorIV(accessValueMap, mapping, pc);

    if (emitAsScatter) {
      SmallVector<Value> sIndices;
      for (auto E : accessValueMap.getAffineMap().getResults()) {
        auto expanded = expandAffineExpr(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo), E,
            accessValueMap.getOperands(), mapping, maps,
            accessValueMap.getAffineMap().getNumDims(), pc);
        if (failed(expanded))
          return failure();
        auto [expandedIndex, indexMap] = *expanded;
        maps[expandedIndex] = indexMap;
        sIndices.push_back(expandedIndex);
      }

      Value res = emitStoreAsScatter(
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          update, operand, sIndices, builder, maps, pc);
      if (!res) {
        auto err = op->emitError("affine.store (scatter) is dependent on "
                                 "less dims than stored value: ")
                   << *op;
        for (auto iv : accessValueMap.getOperands()) {
          printAsOperand(err, iv, OpPrintingFlags());
          err << ", ";
        }
        err << "\n";
        err << accessValueMap.getAffineMap();

        return err;
      }
      mapping.map(storeOp.getMemref(), res);
      return success();
    }

    auto rank = access.getRank();
    SmallVector<Value> startIndicesValues;
    startIndicesValues.reserve(rank);

    auto Ty = builder.getI64Type();
    auto unrankedTensorType = RankedTensorType::get({}, Ty);

    if (!maps.contains(update))
      return failure();
    affine::AffineValueMap updateValueMap = maps.lookup(update);

    // Values loaded through a contiguous multi-IV expression carry a single
    // flattened tensor dimension. Recover the IV dimensions while deciding
    // how the value aligns with the store, then collapse them to the memory
    // dimension immediately before the DUS.
    auto expandedUpdateMap =
        expandAffineValueMap(update, updateValueMap, builder, pc);
    if (failed(expandedUpdateMap))
      return failure();
    updateValueMap = *expandedUpdateMap;
    maps[update] = updateValueMap;

    // for each dim in update, where it will
    // be located in broadcastedupdate
    SmallVector<int64_t> broadcastDims(
        cast<RankedTensorType>(update.getType()).getShape().size(), -1);
    SmallVector<int64_t> updateShape;
    SmallVector<int64_t> expandedUpdateShape;
    SmallVector<Value> expandedUpdateIVs;

    bool needPad = false;
    SmallVector<int64_t> padLow;
    SmallVector<int64_t> padHigh;

    bool hasDynamicEdgePadding =
        llvm::any_of(cast<RankedTensorType>(operand.getType()).getShape(),
                     [](int64_t s) { return s == mlir::ShapedType::kDynamic; });
    SmallVector<Value> dynPadLow;
    SmallVector<Value> dynPadHigh;
    SmallVector<Value> dynNegPadLow;
    SmallVector<Value> dynNegPadHigh;
    SmallVector<Value> dynPaddingInterior;
    auto i64Ty = builder.getI64Type();
    auto ti64Ty = RankedTensorType::get({1}, i64Ty);

    for (auto [i, T] : llvm::enumerate(llvm::zip_equal(
             accessValueMap.getAffineMap().getResults(), strides,
             cast<RankedTensorType>(operand.getType()).getShape()))) {
      auto E = std::get<0>(T);
      [[maybe_unused]] auto stride = std::get<1>(T);
      auto sz = std::get<2>(T);

      int64_t start = 0, limit = 0;
      bool hasRange = true;
      if (auto constOp = dyn_cast<AffineConstantExpr>(E)) {
        start = constOp.getValue();
        limit = constOp.getValue() + 1;
      } else if (!E.isSymbolicOrConstant()) {
        auto range = computeExprRange(accessValueMap, E);
        if (range.has_value()) {
          start = range->step < 0 ? range->ub - range->step : range->lb;
          limit = range->step < 0 ? range->lb - range->step : range->ub;
        } else {
          // A while-raised loop's IV has no static range, but its store is a
          // single dynamically-indexed element along this dim: no padding
          // analysis needed. Only a batched (parallel-IV) dim needs the range.
          Value iv = getIVForExpr(accessValueMap, E);
          if (!iv || pc.isParallelIV(iv))
            return failure();
          hasRange = false;
        }
      } else {
        hasRange = false;
      }

      int64_t pLow = 0;
      int64_t pHigh = 0;

      if (hasRange) {
        if (start < 0) {
          pLow = -start;
          start = 0;
          limit += pLow;
        }
        if (sz == ShapedType::kDynamic) {
          needPad = true;

          auto pLowVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({pLow})));
          dynPadLow.push_back(pLowVal);

          auto szVal = stablehlo::GetDimensionSizeOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              operand, i);

          auto szVal64 = stablehlo::ConvertOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              RankedTensorType::get({}, builder.getI64Type()), szVal);

          auto szVal1D_Cast = stablehlo::ReshapeOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              szVal64, ti64Ty.getShape());

          auto limitVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({limit})));

          // pHigh = max(0, limit - (sz + pLow))
          auto sumVal = stablehlo::AddOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              szVal1D_Cast, pLowVal);
          auto diffVal = stablehlo::SubtractOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              limitVal, sumVal);

          auto zeroVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));
          auto pHighVal = stablehlo::MaxOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              diffVal, zeroVal);

          dynPadHigh.push_back(pHighVal);

          auto negOneVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({-1})));
          auto negPLowVal = stablehlo::MulOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              pLowVal, negOneVal);
          dynNegPadLow.push_back(negPLowVal);

          auto negPHighVal = stablehlo::MulOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              pHighVal, negOneVal);
          dynNegPadHigh.push_back(negPHighVal);
        } else {
          if (limit > sz + pLow) {
            pHigh = limit - (sz + pLow);
          }

          if (pLow != 0 || pHigh != 0) {
            needPad = true;
          }

          auto pLowVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({pLow})));
          dynPadLow.push_back(pLowVal);

          auto pHighVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({pHigh})));
          dynPadHigh.push_back(pHighVal);

          auto negPLowVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({-pLow})));
          dynNegPadLow.push_back(negPLowVal);

          auto negPHighVal = stablehlo::ConstantOp::create(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({-pHigh})));
          dynNegPadHigh.push_back(negPHighVal);
        }
      } else {
        auto pLowVal = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));
        dynPadLow.push_back(pLowVal);

        auto pHighVal = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));
        dynPadHigh.push_back(pHighVal);

        dynNegPadLow.push_back(pLowVal);
        dynNegPadHigh.push_back(pHighVal);
      }

      padLow.push_back(pLow);
      padHigh.push_back(pHigh);

      auto zeroVal = stablehlo::ConstantOp::create(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          ti64Ty, cast<ElementsAttr>(builder.getI64TensorAttr({0})));
      dynPaddingInterior.push_back(zeroVal);

      Value startIndex;
      if (E.isSymbolicOrConstant()) {
        startIndex =
            stablehlo::ConstantOp::create(
                builder,
                rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
                unrankedTensorType,
                SplatElementsAttr::get(
                    unrankedTensorType,
                    ArrayRef<Attribute>(IntegerAttr::get(
                        Ty, cast<AffineConstantExpr>(E).getValue()))))
                .getResult();
        updateShape.push_back(1);
        expandedUpdateShape.push_back(1);
        expandedUpdateIVs.push_back(nullptr);
      } else {

        unsigned dim = 0;
        for (unsigned e = accessValueMap.getAffineMap().getNumDims(); dim < e;
             ++dim) {
          if (E.isFunctionOfDim(dim))
            break;
        }

        auto iv = accessValueMap.getOperands()[dim];

        AffineExpr exprToEmit = E;
        if (pc.isParallelIV(iv)) {
          auto r = computeExprRange(accessValueMap, E);
          auto lb = r->step < 0 ? r->ub - r->step : r->lb;
          exprToEmit = mlir::getAffineConstantExpr(lb, iv.getContext());
          updateShape.push_back(r->getNumIters());

          auto expandedDims = getExpandedAffineDims(accessValueMap, E, pc);
          if (succeeded(expandedDims) && expandedDims->size() > 1) {
            for (auto dim : *expandedDims) {
              expandedUpdateShape.push_back(dim.size);
              expandedUpdateIVs.push_back(
                  accessValueMap.getOperand(dim.operandPosition));
            }
          } else {
            expandedUpdateShape.push_back(r->getNumIters());
            expandedUpdateIVs.push_back(iv);
          }
        } else {
          updateShape.push_back(1);
          expandedUpdateShape.push_back(1);
          // A while-raised affine.for is scalar in this iteration (extent
          // one), but masked alignment still uses its IV to identify this
          // target dimension.
          expandedUpdateIVs.push_back(iv);
        }

        auto expanded = expandAffineExpr(
            builder,
            rewriteLocation(iv.getLoc(), pc.options.strip_llvm_debuginfo),
            exprToEmit, accessValueMap.getOperands(), mapping, maps,
            accessValueMap.getAffineMap().getNumDims(), pc);
        if (failed(expanded))
          return failure();
        startIndex = std::get<0>(*expanded);
      }

      if (pLow != 0) {
        auto pLowVal = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            unrankedTensorType,
            SplatElementsAttr::get(
                unrankedTensorType,
                ArrayRef<Attribute>(IntegerAttr::get(Ty, pLow))));
        startIndex =
            stablehlo::AddOp::create(
                builder,
                rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
                startIndex, pLowVal.getResult())
                .getResult();
      }

      startIndicesValues.push_back(startIndex);
    }

    // Match the expanded update axes to the expanded view of each store
    // dimension. Multiple update IVs may consequently map to dimensions that
    // will be collapsed into one memory axis below.
    for (auto [updateIdx, E] :
         llvm::enumerate(updateValueMap.getAffineMap().getResults())) {
      if (E.isSymbolicOrConstant())
        continue;
      Value updateIV = getIVForExpr(updateValueMap, E);
      for (auto [targetIdx, targetIV] : llvm::enumerate(expandedUpdateIVs)) {
        if (targetIV == updateIV) {
          broadcastDims[updateIdx] = targetIdx;
          break;
        }
      }
    }

    // OR-reduces any mask axis that neither the destination address nor the
    // stored value depends on (e.g., a single-lane guard like tid == 0).
    auto reduceInvariantMaskAxes = [&](Value &mask,
                                       affine::AffineValueMap &maskMap) {
      SmallVector<int64_t> reduceDims;
      for (auto [i, expr] :
           llvm::enumerate(maskMap.getAffineMap().getResults())) {
        Value iv = getIVForExpr(maskMap, expr);
        if (!iv || llvm::is_contained(accessValueMap.getOperands(), iv))
          continue;
        bool usedByUpdate =
            llvm::any_of(updateValueMap.getAffineMap().getResults(),
                         [&](AffineExpr updExpr) {
                           return getIVForExpr(updateValueMap, updExpr) == iv;
                         });
        if (!usedByUpdate)
          reduceDims.push_back(static_cast<int64_t>(i));
      }
      if (reduceDims.empty())
        return;

      Location loc =
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo);
      auto maskTy = cast<RankedTensorType>(mask.getType());
      auto boolTy = RankedTensorType::get({}, maskTy.getElementType());
      Value initFalse = stablehlo::ConstantOp::create(
          builder, loc, boolTy,
          SplatElementsAttr::get(boolTy, builder.getBoolAttr(false)));
      auto reduce = stablehlo::ReduceOp::create(
          builder, loc, ValueRange{mask}, ValueRange{initFalse},
          builder.getDenseI64ArrayAttr(reduceDims));
      {
        Block *body = new Block();
        reduce.getBody().push_back(body);
        body->addArgument(boolTy, loc);
        body->addArgument(boolTy, loc);
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(body);
        Value ored = stablehlo::OrOp::create(builder, loc, body->getArgument(0),
                                             body->getArgument(1));
        stablehlo::ReturnOp::create(builder, loc, ored);
      }
      mask = reduce.getResult(0);
      SmallVector<AffineExpr> keptExprs;
      for (auto [i, expr] :
           llvm::enumerate(maskMap.getAffineMap().getResults()))
        if (!llvm::is_contained(reduceDims, static_cast<int64_t>(i)))
          keptExprs.push_back(expr);
      maskMap = affine::AffineValueMap(
          AffineMap::get(maskMap.getAffineMap().getNumDims(),
                         maskMap.getAffineMap().getNumSymbols(), keptExprs,
                         op->getContext()),
          maskMap.getOperands());
      maskMap.composeSimplifyAndCanonicalize();
      maps[mask] = maskMap;
    };

    Value storeMask = pc.mask;
    if (storeMask) {
      affine::AffineValueMap storeMaskMap = maps.lookup(storeMask);
      // Expand flattened multi-axis guard masks before inspecting per-dimension
      // IVs, matching the update-value expansion above.
      auto expandedMaskMap =
          expandAffineValueMap(storeMask, storeMaskMap, builder, pc);
      if (failed(expandedMaskMap))
        return failure();
      storeMaskMap = *expandedMaskMap;
      maps[storeMask] = storeMaskMap;
      reduceInvariantMaskAxes(storeMask, storeMaskMap);
    }

    // A value varying along an axis the destination does not index is a racy
    // write: every lane along that axis stores to the same location, and the
    // original program does not define which lane wins. Refining to lane 0
    // is sound — unless a mask varies along the axis, since then which lanes
    // write at all is data-dependent.
    {
      SmallVector<int64_t> raceDims;
      for (auto [updateIdx, dim] : llvm::enumerate(broadcastDims))
        if (dim == -1)
          raceDims.push_back((int64_t)updateIdx);
      bool refine = !raceDims.empty();
      if (refine && storeMask) {
        affine::AffineValueMap mm = maps.lookup(storeMask);
        for (int64_t ri : raceDims) {
          Value riv = getIVForExpr(updateValueMap,
                                   updateValueMap.getAffineMap().getResult(ri));
          for (auto E : mm.getAffineMap().getResults())
            if (getIVForExpr(mm, E) == riv)
              refine = false;
        }
      }
      // A guard varying along the race axis admits some subset of lanes:
      // extract any admitted lane's value with a masked-pick reduction (for
      // a one-hot guard that is the writing lane; equal racing values give
      // the same answer; a genuine race permits any).
      bool maskedPick = false;
      if (!refine && !raceDims.empty() && storeMask) {
        Value mAligned = storeMask;
        Value updAligned = update;
        affine::AffineValueMap mm = maps.lookup(storeMask);
        auto aligned = alignMemoryAccess(mAligned, mm, updAligned,
                                         updateValueMap, builder, pc);
        bool alignOk = succeeded(aligned);
        affine::AffineValueMap unionMap =
            alignOk ? *aligned : affine::AffineValueMap();
        if (alignOk && updAligned != update &&
            mAligned.getType() ==
                RankedTensorType::get(
                    cast<RankedTensorType>(updAligned.getType()).getShape(),
                    builder.getI1Type())) {
          // The mask spans axes the update lacks, or orders them
          // differently: pick in the union space, keeping the axes the
          // store indexes. Those are the expanded grid axes, as for the
          // broadcast dims above: a flat index like `qx + dy * 4` is one
          // store dimension over two of them.
          auto loc =
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo);
          auto AT = cast<RankedTensorType>(updAligned.getType());
          SmallVector<int64_t> unionRace;
          SmallVector<int64_t> keptShape;
          SmallVector<AffineExpr> keptExprs;
          SmallVector<int64_t> keptBroadcastDims;
          bool ok = true;
          for (auto [i, E] :
               llvm::enumerate(unionMap.getAffineMap().getResults())) {
            Value uiv = getIVForExpr(unionMap, E);
            int64_t storeDim = -1;
            if (uiv)
              for (auto [k, targetIV] : llvm::enumerate(expandedUpdateIVs))
                if (targetIV == uiv)
                  storeDim = (int64_t)k;
            if (uiv && storeDim != -1) {
              keptShape.push_back(AT.getShape()[i]);
              keptExprs.push_back(E);
              keptBroadcastDims.push_back(storeDim);
            } else {
              unionRace.push_back((int64_t)i);
            }
          }
          if (ok && !unionRace.empty()) {
            auto elemTy = RankedTensorType::get({}, AT.getElementType());
            auto boolTy = RankedTensorType::get({}, builder.getI1Type());
            Value zeroInit = stablehlo::ConstantOp::create(
                builder, loc, elemTy, cast<ElementsAttr>(makeAttr(elemTy, 0)));
            Value falseInit = stablehlo::ConstantOp::create(
                builder, loc, boolTy,
                SplatElementsAttr::get(boolTy, builder.getBoolAttr(false)));
            auto reduce = stablehlo::ReduceOp::create(
                builder, loc, ValueRange{updAligned, mAligned},
                ValueRange{zeroInit, falseInit},
                builder.getDenseI64ArrayAttr(unionRace));
            {
              Block *rb = new Block();
              reduce.getBody().push_back(rb);
              Value av = rb->addArgument(elemTy, loc);
              Value am = rb->addArgument(boolTy, loc);
              Value bv = rb->addArgument(elemTy, loc);
              Value bm = rb->addArgument(boolTy, loc);
              OpBuilder::InsertionGuard guard(builder);
              builder.setInsertionPointToStart(rb);
              Value v = stablehlo::SelectOp::create(builder, loc, am, av, bv);
              Value m = stablehlo::OrOp::create(builder, loc, am, bm);
              stablehlo::ReturnOp::create(builder, loc, ValueRange{v, m});
            }
            update = stablehlo::ReshapeOpCreate(builder, loc,
                                                reduce.getResult(0), keptShape);
            updateValueMap = affine::AffineValueMap(
                AffineMap::get(unionMap.getAffineMap().getNumDims(),
                               unionMap.getAffineMap().getNumSymbols(),
                               keptExprs, op->getContext()),
                unionMap.getOperands());
            updateValueMap.composeSimplifyAndCanonicalize();
            maps[update] = updateValueMap;
            broadcastDims.assign(keptBroadcastDims.begin(),
                                 keptBroadcastDims.end());
            raceDims.clear();
          }
        } else if (alignOk && updAligned == update &&
                   mAligned.getType() ==
                       RankedTensorType::get(
                           cast<RankedTensorType>(update.getType()).getShape(),
                           builder.getI1Type())) {
          auto loc =
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo);
          auto UT = cast<RankedTensorType>(update.getType());
          auto elemTy = RankedTensorType::get({}, UT.getElementType());
          auto boolTy = RankedTensorType::get({}, builder.getI1Type());
          Value zeroInit = stablehlo::ConstantOp::create(
              builder, loc, elemTy, cast<ElementsAttr>(makeAttr(elemTy, 0)));
          Value falseInit = stablehlo::ConstantOp::create(
              builder, loc, boolTy,
              SplatElementsAttr::get(boolTy, builder.getBoolAttr(false)));
          auto reduce = stablehlo::ReduceOp::create(
              builder, loc, ValueRange{update, mAligned},
              ValueRange{zeroInit, falseInit},
              builder.getDenseI64ArrayAttr(raceDims));
          {
            Block *rb = new Block();
            reduce.getBody().push_back(rb);
            Value av = rb->addArgument(elemTy, loc);
            Value am = rb->addArgument(boolTy, loc);
            Value bv = rb->addArgument(elemTy, loc);
            Value bm = rb->addArgument(boolTy, loc);
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(rb);
            Value v = stablehlo::SelectOp::create(builder, loc, am, av, bv);
            Value m = stablehlo::OrOp::create(builder, loc, am, bm);
            stablehlo::ReturnOp::create(builder, loc, ValueRange{v, m});
          }
          // Reinstall the race axes as unit dims so the shared kept-axis
          // rebuild below slices them away.
          SmallVector<int64_t> unitShape(UT.getShape().begin(),
                                         UT.getShape().end());
          for (int64_t ri : raceDims)
            unitShape[ri] = 1;
          update = stablehlo::ReshapeOpCreate(builder, loc, reduce.getResult(0),
                                              unitShape);
          maskedPick = true;
          refine = true;
        }
      }
      if (refine) {
        op->emitWarning() << "racy store: the stored value varies along a "
                             "parallel axis the destination does not index; "
                             "raising "
                          << (maskedPick ? "an admitted" : "lane 0's")
                          << " write";
        auto UT = cast<RankedTensorType>(update.getType());
        if (!maskedPick) {
          SmallVector<int64_t> starts(UT.getRank(), 0);
          SmallVector<int64_t> limits(UT.getShape().begin(),
                                      UT.getShape().end());
          SmallVector<int64_t> ones(UT.getRank(), 1);
          for (int64_t ri : raceDims)
            limits[ri] = 1;
          update = stablehlo::SliceOpCreate(
              builder,
              rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
              update, starts, limits, ones);
        }
        SmallVector<int64_t> keptShape;
        SmallVector<AffineExpr> keptExprs;
        SmallVector<int64_t> keptBroadcastDims;
        for (auto [updateIdx, dim] : llvm::enumerate(broadcastDims)) {
          if (llvm::is_contained(raceDims, (int64_t)updateIdx))
            continue;
          keptShape.push_back(UT.getShape()[updateIdx]);
          keptExprs.push_back(
              updateValueMap.getAffineMap().getResult(updateIdx));
          keptBroadcastDims.push_back(dim);
        }
        update = stablehlo::ReshapeOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            update, keptShape);
        updateValueMap = affine::AffineValueMap(
            AffineMap::get(updateValueMap.getAffineMap().getNumDims(),
                           updateValueMap.getAffineMap().getNumSymbols(),
                           keptExprs, op->getContext()),
            updateValueMap.getOperands());
        updateValueMap.composeSimplifyAndCanonicalize();
        maps[update] = updateValueMap;
        broadcastDims.assign(keptBroadcastDims.begin(),
                             keptBroadcastDims.end());
      }
    }

    // Store has less ivs than load which can signify a reduction that is not
    // handled.
    if (llvm::any_of(broadcastDims, [](int64_t dim) { return dim == -1; })) {
      auto err =
          op->emitError(
              "affine.store is dependent on less dims than stored value:\n")
          << *op;
      for (auto iv : accessValueMap.getOperands()) {
        printAsOperand(err, iv, OpPrintingFlags());
        err << ", ";
      }
      err << "\n";
      err << accessValueMap.getAffineMap();
      for (auto iv : updateValueMap.getOperands()) {
        printAsOperand(err, iv, OpPrintingFlags());
        err << ", ";
      }
      err << "\n";
      err << updateValueMap.getAffineMap();
      return err;
    }

    update = stablehlo::BroadcastInDimOpCreate(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        update, expandedUpdateShape, broadcastDims);

    if (expandedUpdateShape != updateShape)
      update = stablehlo::ReshapeOpCreate(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          update, updateShape);

    if (!update)
      return failure();

    if (reverseDims.size())
      update = stablehlo::ReverseOp::create(
          builder,
          rewriteLocation(storeOp.getLoc(), pc.options.strip_llvm_debuginfo),
          update, reverseDims);

    // Pad before the masked path reads the previous value: a store whose
    // lane range runs past the buffer (a guarded write of a scratch narrower
    // than the lane count) slices that value with the range's extent, which
    // only the padded buffer has.
    // The buffer as raised (lane dimensions included), to slice the padding
    // away again after the update.
    SmallVector<int64_t> unpaddedShape(
        cast<RankedTensorType>(operand.getType()).getShape());
    if (needPad) {
      auto elemType =
          cast<RankedTensorType>(operand.getType()).getElementType();
      auto tensorType = RankedTensorType::get({}, elemType);
      auto padVal = stablehlo::ConstantOp::create(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          tensorType, cast<ElementsAttr>(makeAttr(tensorType, 0)));

      if (hasDynamicEdgePadding) {
        auto edgePaddingLow = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynPadLow, 0);
        auto edgePaddingHigh = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynPadHigh, 0);
        auto interiorPadding = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynPaddingInterior, 0);

        SmallVector<int64_t> paddedShape(
            cast<RankedTensorType>(operand.getType()).getShape().size(),
            ShapedType::kDynamic);

        operand = stablehlo::DynamicPadOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            cast<RankedTensorType>(operand.getType()).clone(paddedShape),
            operand, padVal, edgePaddingLow, edgePaddingHigh, interiorPadding);
      } else {
        SmallVector<int64_t> paddedShape;
        SmallVector<int64_t> interior(
            cast<RankedTensorType>(operand.getType()).getShape().size(), 0);
        for (auto [sz, low, high] :
             llvm::zip(cast<RankedTensorType>(operand.getType()).getShape(),
                       padLow, padHigh)) {
          paddedShape.push_back(sz + low + high);
        }

        operand = stablehlo::PadOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            cast<RankedTensorType>(operand.getType()).clone(paddedShape),
            operand, padVal, padLow, padHigh, interior);
      }
    }

    if (storeMask) {
      Value mask = storeMask;
      affine::AffineValueMap maskMap = maps.lookup(mask);

      // Racy-write refinement above may have dropped axes from updateValueMap,
      // making additional mask axes invariant.
      reduceInvariantMaskAxes(mask, maskMap);

      // here this is a bit annoying but alignMemoryAccess expects non constant
      // dims in its value maps. as such, we remove constant dims from the
      // update and subsequent previous value as to use the storeValueMap.
      // we will put these constant dims (size = 1) to the masked update
      // afterwards.
      SmallVector<unsigned> nonConstantDims;

      ShapedType updateType = cast<ShapedType>(update.getType());
      SmallVector<int64_t> updateShapeWithoutConstantDims;

      for (auto [i, E] :
           llvm::enumerate(accessValueMap.getAffineMap().getResults())) {
        if (!E.isSymbolicOrConstant()) {
          nonConstantDims.push_back(i);
          updateShapeWithoutConstantDims.push_back(updateType.getShape()[i]);
        }
      }

      affine::AffineValueMap storeValueMap(
          accessValueMap.getAffineMap().getSubMap(nonConstantDims),
          accessValueMap.getOperands());

      SmallVector<int64_t> updateShape(updateType.getShape().begin(),
                                       updateType.getShape().end());
      // The previous value of a rank-0 buffer is the buffer itself: a
      // rank-0 dynamic_slice prints in a form no parser reads back.
      Value prev = updateShape.empty()
                       ? operand
                       : stablehlo::DynamicSliceOpCreate(
                             builder,
                             rewriteLocation(op->getLoc(),
                                             pc.options.strip_llvm_debuginfo),
                             operand, startIndicesValues, updateShape);

      Value updateWithoutConstantDims = stablehlo::ReshapeOpCreate(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          update, updateShapeWithoutConstantDims);
      Value prevWithoutConstantDims = stablehlo::ReshapeOpCreate(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo), prev,
          updateShapeWithoutConstantDims);

      Value vals[] = {updateWithoutConstantDims, prevWithoutConstantDims};
      affine::AffineValueMap dsts[] = {storeValueMap, storeValueMap};

      // update what if cond has more ivs dependence than the update?
      // or different?
      auto aligned = alignMemoryAccess(mask, maskMap, vals, dsts, builder, pc);
      if (failed(aligned))
        return op->emitError("cannot align masked store");
      storeValueMap = *aligned;

      for (auto dim : storeValueMap.getOperands()) {
        // This dim is present in the masked update and not in the stored
        // dimensions.
        if (!llvm::is_contained(accessValueMap.getOperands(), dim)) {
          auto err = op->emitError(
                         "masked affine.store is dependent on less dimensions "
                         "than masked stored value:\n")
                     << *op << "\n";
          for (auto iv : accessValueMap.getOperands()) {
            printAsOperand(err, iv, OpPrintingFlags());
            err << ", ";
          }
          err << ": ";
          err << accessValueMap.getAffineMap() << "\n";
          for (auto iv : storeValueMap.getOperands()) {
            printAsOperand(err, iv, OpPrintingFlags());
            err << ", ";
          }
          err << ": ";
          err << storeValueMap.getAffineMap();
          return err;
        }
      }

      Value maskedUpdate = stablehlo::SelectOp::create(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo), mask,
          vals[0], vals[1]);

      SmallVector<int64_t> maskedUpdateBroadcastDims(
          storeValueMap.getNumResults(), -1);

      for (auto [i, E] :
           llvm::enumerate(storeValueMap.getAffineMap().getResults())) {
        assert(!E.isSymbolicOrConstant()); // constant dims have been removed
        auto iv = getIVForExpr(storeValueMap, E);

        for (auto [j, storeIV] : llvm::enumerate(expandedUpdateIVs)) {
          if (iv == storeIV) {
            maskedUpdateBroadcastDims[i] = j;
            break;
          }
        }
      }

      if (llvm::any_of(maskedUpdateBroadcastDims,
                       [](int64_t dim) { return dim == -1; })) {
        return op->emitError(
            "could not align masked update to the store location");
      }

      update = stablehlo::BroadcastInDimOpCreate(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
          maskedUpdate, expandedUpdateShape, maskedUpdateBroadcastDims);
      if (expandedUpdateShape != updateType.getShape())
        update = stablehlo::ReshapeOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            update, updateType.getShape());
    }

    auto newOperand = stablehlo::DynamicUpdateSliceOp::create(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        operand, update, startIndicesValues);

    Value finalResult = newOperand.getResult();

    if (needPad) {
      if (hasDynamicEdgePadding) {
        auto elemType =
            cast<RankedTensorType>(finalResult.getType()).getElementType();
        auto tensorType = RankedTensorType::get({}, elemType);
        auto padVal = stablehlo::ConstantOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            tensorType, cast<ElementsAttr>(makeAttr(tensorType, 0)));

        auto edgePaddingLow = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynNegPadLow, 0);
        auto edgePaddingHigh = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynNegPadHigh, 0);
        auto interiorPadding = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            dynPaddingInterior, 0);

        finalResult = stablehlo::DynamicPadOp::create(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            cast<RankedTensorType>(finalResult.getType()).clone(unpaddedShape),
            finalResult, padVal, edgePaddingLow, edgePaddingHigh,
            interiorPadding);
      } else {
        SmallVector<int64_t> startSlice;
        SmallVector<int64_t> limitSlice;
        SmallVector<int64_t> stridesSlice;
        for (auto [sz, low, high] :
             llvm::zip_equal(unpaddedShape, padLow, padHigh)) {
          startSlice.push_back(low);
          limitSlice.push_back(low + sz);
          stridesSlice.push_back(1);
        }
        finalResult = stablehlo::SliceOpCreate(
            builder,
            rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
            finalResult, startSlice, limitSlice, stridesSlice);
      }
    }

    mapping.map(storeOp.getMemref(), finalResult);
    return success();
  }

  if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
    auto memref = loadOp.getMemref();
    if (!mapping.lookupOrNull(memref))
      return failure();

    Location loc =
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo);
    if (Value res = tryEmitClampedAffineLoad(loc, mapping.lookup(memref),
                                             loadOp, builder, maps, pc)) {
      mapping.map(loadOp.getResult(), res);
      return success();
    }

    auto lIndicesOr = laneIndices(memref, mapping, maps);
    if (!lIndicesOr)
      return failure();
    SmallVector<Value> lIndices = std::move(*lIndicesOr);
    for (auto idx : loadOp.getIndices()) {
      Value mapped = mapping.lookupOrNull(idx);
      if (!mapped || !maps.count(mapped))
        return failure();
      lIndices.push_back(mapped);
    }

    Value res = emitLoadAsGather(loc, mapping.lookup(memref), lIndices, builder,
                                 maps, pc);
    if (!res) {
      return failure();
    }
    mapping.map(loadOp.getResult(), res);

    return success();
  }

  if (auto rmw = dyn_cast<memref::AtomicRMWOp>(op)) {
    // Only accumulation raises (as a combining scatter), and only when the
    // old value is unobserved.
    if ((rmw.getKind() != arith::AtomicRMWKind::addf &&
         rmw.getKind() != arith::AtomicRMWKind::addi) ||
        !rmw.getResult().use_empty())
      return failure();
    Value value = rmw.getValue();
    Value memref = rmw.getMemref();
    auto sIndicesOr = laneIndices(memref, mapping, maps);
    if (!sIndicesOr)
      return failure();
    SmallVector<Value> sIndices = std::move(*sIndicesOr);
    for (auto idx : rmw.getIndices()) {
      Value mapped = mapping.lookupOrNull(idx);
      if (!mapped || !maps.count(mapped))
        return failure();
      sIndices.push_back(mapped);
    }
    if (!mapping.lookupOrNull(value) || !mapping.lookupOrNull(memref))
      return failure();
    Value res = emitStoreAsScatter(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        mapping.lookup(value), mapping.lookup(memref), sIndices, builder, maps,
        pc, /*accumulate=*/true);
    if (!res)
      return op->emitError(
                 "atomic add is dependent on less dims than stored value: ")
             << *op;
    mapping.map(memref, res);
    return success();
  }

  if (auto rmw = dyn_cast<enzyme::AtomicRMWOp>(op)) {
    // As for the memref one: only accumulation raises, as a combining
    // scatter, and only when the old value is unobserved. The ordering the op
    // carries says nothing once the accumulation is a scatter over the whole
    // iteration space.
    if ((rmw.getKind() != arith::AtomicRMWKind::addf &&
         rmw.getKind() != arith::AtomicRMWKind::addi) ||
        !rmw.getResult().use_empty())
      return failure();
    Value value = rmw.getValue();
    Value memref = rmw.getMemref();
    auto sIndicesOr = laneIndices(memref, mapping, maps);
    if (!sIndicesOr)
      return failure();
    SmallVector<Value> sIndices = std::move(*sIndicesOr);
    for (auto idx : rmw.getIndices()) {
      Value mapped = mapping.lookupOrNull(idx);
      if (!mapped || !maps.count(mapped))
        return failure();
      sIndices.push_back(mapped);
    }
    if (!mapping.lookupOrNull(value) || !mapping.lookupOrNull(memref))
      return failure();
    Value res = emitStoreAsScatter(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        mapping.lookup(value), mapping.lookup(memref), sIndices, builder, maps,
        pc, /*accumulate=*/true);
    if (!res)
      return op->emitError(
                 "atomic add is dependent on less dims than stored value: ")
             << *op;
    mapping.map(memref, res);
    return success();
  }

  if (auto rmw = dyn_cast<enzyme::AffineAtomicRMWOp>(op)) {
    // The affine form of the same accumulation, with the same two
    // conditions -- it accumulates, and its old value is unobserved. Its
    // address is a map over the operands rather than plain indices.
    if ((rmw.getKind() != arith::AtomicRMWKind::addf &&
         rmw.getKind() != arith::AtomicRMWKind::addi) ||
        !rmw.getResult().use_empty())
      return failure();
    Value value = rmw.getValue();
    Value memref = rmw.getMemref();
    if (!mapping.lookupOrNull(value) || !mapping.lookupOrNull(memref))
      return failure();

    affine::AffineValueMap accessValueMap(rmw.getMap(), rmw.getIndices());
    accessValueMap.composeSimplifyAndCanonicalize();

    // A result that names one operand is that operand, taken with the map it
    // was raised under, exactly as the memref form takes its indices.
    // Anything else is expanded the way an affine.store's scatter indices are.
    AffineMap map = accessValueMap.getAffineMap();
    SmallVector<Value> sIndices;
    for (auto E : map.getResults()) {
      unsigned pos = 0;
      bool namesOperand = true;
      if (auto dim = dyn_cast<AffineDimExpr>(E))
        pos = dim.getPosition();
      else if (auto sym = dyn_cast<AffineSymbolExpr>(E))
        pos = map.getNumDims() + sym.getPosition();
      else
        namesOperand = false;

      if (namesOperand) {
        Value mapped = mapping.lookupOrNull(accessValueMap.getOperand(pos));
        if (!mapped || !maps.count(mapped))
          return failure();
        sIndices.push_back(mapped);
        continue;
      }

      auto expanded = expandAffineExpr(
          builder,
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo), E,
          accessValueMap.getOperands(), mapping, maps, map.getNumDims(), pc);
      if (failed(expanded))
        return failure();
      auto [expandedIndex, indexMap] = *expanded;
      maps[expandedIndex] = indexMap;
      sIndices.push_back(expandedIndex);
    }

    Value res = emitStoreAsScatter(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        mapping.lookup(value), mapping.lookup(memref), sIndices, builder, maps,
        pc, /*accumulate=*/true);
    if (!res)
      return op->emitError(
                 "atomic add is dependent on less dims than stored value: ")
             << *op;
    mapping.map(memref, res);
    return success();
  }

  if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
    Value value = storeOp.getValueToStore();
    Value memref = storeOp.getMemref();

    auto sIndicesOr = laneIndices(memref, mapping, maps);
    if (!sIndicesOr)
      return failure();
    SmallVector<Value> sIndices = std::move(*sIndicesOr);
    for (auto idx : storeOp.getIndices()) {
      Value mapped = mapping.lookupOrNull(idx);
      if (!mapped || !maps.count(mapped))
        return failure();
      sIndices.push_back(mapped);
    }
    if (!mapping.lookupOrNull(value) || !mapping.lookupOrNull(memref))
      return failure();

    Value res = emitStoreAsScatter(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        mapping.lookup(value), mapping.lookup(memref), sIndices, builder, maps,
        pc);
    if (!res) {
      return op->emitError(
                 "memref.store is dependent on less dims than stored value: ")
             << *op;
    }

    mapping.map(memref, res);

    return success();
  }

  if (isa<ub::PoisonOp, LLVM::PoisonOp, LLVM::ZeroOp, LLVM::UndefOp>(op)) {
    affine::AffineValueMap accessMap(AffineMap::get(op->getContext()), {});

    Type ET = op->getResult(0).getType();
    auto unrankedTensorType = RankedTensorType::get({}, ET);

    if (!ET.isInteger() && !isa<FloatType>(ET))
      return failure();

    auto newConst = stablehlo::ConstantOp::create(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        unrankedTensorType,
        SplatElementsAttr::get(
            unrankedTensorType,
            ArrayRef<Attribute>(
                ET.isInteger()
                    ? (Attribute)IntegerAttr::get(ET, 0)
                    : (Attribute)FloatAttr::get(
                          ET, APFloat::getZero(
                                  cast<FloatType>(ET).getFloatSemantics())))));

    auto newVal = newConst.getResult();
    mapping.map(op->getResult(0), newVal);
    maps[newVal] = accessMap;

    return success();
  }

  if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
    affine::AffineValueMap accessMap(AffineMap::get(op->getContext()), {});

    auto isIndex = isa<IndexType>(constOp.getType());
    auto ET = isIndex ? builder.getI64Type() : constOp.getType();
    auto unrankedTensorType = RankedTensorType::get({}, ET);
    auto newConst = stablehlo::ConstantOp::create(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        unrankedTensorType,
        SplatElementsAttr::get(
            unrankedTensorType,
            ArrayRef<Attribute>(
                isIndex
                    ? IntegerAttr::get(
                          ET, cast<IntegerAttr>(constOp.getValue()).getValue())
                    : constOp.getValueAttr())));
    auto newVal = newConst.getResult();
    mapping.map(constOp.getResult(), newVal);
    maps[newVal] = accessMap;

    return success();
  }

  // Identity
  if (isa<enzymexla::Memref2PointerOp>(op)) {
    Value operand = op->getOperand(0), result = op->getResult(0);
    Value mappedOperand = mapping.lookupOrNull(operand);
    if (!mappedOperand)
      return failure();
    mapping.map(result, mappedOperand);
    return success();
  }

  if (isa<arith::IndexCastUIOp, arith::IndexCastOp>(op)) {
    Value operand = op->getOperand(0), result = op->getResult(0);
    Value mappedResult = mapping.lookupOrNull(operand);
    if (!mappedResult)
      return failure();

    Type targetType = makeIndexToI64(result.getType());
    auto currentType =
        cast<RankedTensorType>(mappedResult.getType()).getElementType();

    if (currentType != targetType) {
      Location loc =
          rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo);
      auto shape = cast<ShapedType>(mappedResult.getType()).getShape();
      Value newMappedResult =
          stablehlo::ConvertOp::create(builder, loc,
                                       RankedTensorType::get(shape, targetType),
                                       mappedResult)
              .getResult();
      // stablehlo.convert reads i1 as boolean (true -> 1), but the signed
      // index_cast of an i1 sign-extends: true -> -1. Negate the boolean's
      // conversion, as the arith raising does for extsi.
      if (isa<arith::IndexCastOp>(op) && currentType.isInteger(1))
        newMappedResult =
            stablehlo::NegOp::create(builder, loc, newMappedResult).getResult();
      maps[newMappedResult] = maps.lookup(mappedResult);
      mappedResult = newMappedResult;
    }

    mapping.map(result, mappedResult);
    return success();
  }

  if (auto apply = dyn_cast<affine::AffineApplyOp>(op)) {
    auto avm = apply.getAffineValueMap();
    // See tryRaisingForOpToStableHLOUnroll
    avm.composeSimplifyAndCanonicalize();
    auto res = expandAffineExpr(
        builder,
        rewriteLocation(apply.getLoc(), pc.options.strip_llvm_debuginfo),
        avm.getAffineMap().getResult(0), avm.getOperands(), mapping, maps,
        avm.getAffineMap().getNumDims(), pc);
    if (failed(res))
      return failure();
    auto [expanded, expandedMap] = *res;
    mapping.map(apply.getResult(), expanded);
    maps[expanded] = expandedMap;
    return success();
  }

  // The address of a constant global reads as the initializer, flattened:
  // the view a pointer2memref takes of it and the loads through that view
  // then raise like those of any other buffer.
  if (auto addr = dyn_cast<LLVM::AddressOfOp>(op)) {
    auto dense = constantGlobalInitializer(addr);
    if (!dense)
      return failure();
    auto ty =
        RankedTensorType::get({dense.getNumElements()}, dense.getElementType());
    Value cst = stablehlo::ConstantOp::create(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        ty, dense.reshape(ty));
    mapping.map(addr.getResult(), cst);
    return success();
  }

  if (auto p2m = dyn_cast<enzymexla::Pointer2MemrefOp>(op)) {
    Value operand = op->getOperand(0), result = op->getResult(0);
    auto input = mapping.lookupOrNull(operand);
    if (!input)
      return failure();
    auto MT = p2m.getType();
    if (!isXLACompatiblePrimitive(MT.getElementType())) {
      return op->emitError("unsupported element type for XLA: ")
             << MT.getElementType();
    }

    auto ty = RankedTensorType::get(MT.getShape(), MT.getElementType());

    auto inTy = cast<RankedTensorType>(input.getType());

    DataLayout dl = DataLayout::closest(op);

    size_t outSizeInMem = 8 * dl.getTypeABIAlignment(ty.getElementType());
    size_t inSizeInMem = 8 * dl.getTypeABIAlignment(inTy.getElementType());

    size_t outSize =
        cast<AutoDiffTypeInterface>(ty.getElementType()).getApproxSize();
    size_t inSize =
        cast<AutoDiffTypeInterface>(inTy.getElementType()).getApproxSize();

    // A view of a static tensor holds a known number of elements: size its
    // one dynamic dimension from that instead of reading it back at runtime.
    if (inTy.hasStaticShape() && !ty.hasStaticShape() &&
        llvm::count(ty.getShape(), ShapedType::kDynamic) == 1) {
      int64_t bytes = inTy.getNumElements() * (int64_t)inSizeInMem;
      int64_t known = 1;
      for (int64_t d : ty.getShape())
        if (d != ShapedType::kDynamic)
          known *= d;
      if (bytes % ((int64_t)outSizeInMem * known) == 0) {
        SmallVector<int64_t> shape(ty.getShape());
        *llvm::find(shape, ShapedType::kDynamic) =
            bytes / ((int64_t)outSizeInMem * known);
        ty = RankedTensorType::get(shape, ty.getElementType());
      }
    }

    Value res;
    if (outSizeInMem == inSizeInMem) {
      if (inSize == outSize) {
        res = stablehlo::BitcastConvertOp::create(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), ty,
            input);
      } else {
        res = stablehlo::ConvertOp::create(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
            inTy.clone(ty.getElementType()), input);
        res = stablehlo::ReshapeOp::create(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), ty,
            res);
      }
    } else if (outSize < inSize) {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(inSize / outSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= inSize / outSize;
      }
      res = stablehlo::BitcastConvertOp::create(
          builder,
          rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
          RankedTensorType::get(dims2, ty.getElementType()), input);
      bool anyDynamic = false;
      for (auto idx : dims2) {
        if (idx == ShapedType::kDynamic) {
          anyDynamic = true;
          break;
        }
      }
      if (anyDynamic) {
        SmallVector<Value> vals;
        for (size_t i = 0; i < ty.getShape().size(); i++) {
          auto val = stablehlo::GetDimensionSizeOp::create(
              builder,
              rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
              input, i);
          Value vval = val;
          if (i == ty.getShape().size() - 1) {
            auto cst = arith::ConstantOp::create(
                builder,
                rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
                val.getType(),
                cast<ElementsAttr>(makeAttr(val.getType(), inSize / outSize)));
            vval = stablehlo::MulOp::create(
                builder,
                rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
                vval, cst);
          }
          vval = stablehlo::ReshapeOpCreate(
              builder,
              rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
              vval, ArrayRef<int64_t>{1});
          vals.push_back(vval);
        }

        auto idxs = stablehlo::ConcatenateOpCreate(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo),
            vals, 0);
        res = stablehlo::DynamicReshapeOp::create(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), ty,
            res, idxs);
      } else {
        res = stablehlo::ReshapeOpCreate(
            builder,
            rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), res,
            ty.getShape());
      }
    } else {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(outSize / inSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= outSize / inSize;
      }
      res = stablehlo::ReshapeOpCreate(
          builder,
          rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), input,
          dims2);
      res = stablehlo::BitcastConvertOp::create(
          builder,
          rewriteLocation(p2m.getLoc(), pc.options.strip_llvm_debuginfo), ty,
          res);
    }
    mapping.map(result, res);
    return success();
  }

  // unary ops
  if (mlir::isPure(op) && op->hasTrait<OpTrait::Elementwise>() &&
      op->getNumOperands() == 1 && op->getNumResults() == 1) {

    auto operand = op->getOperand(0);
    auto newOperand = mapping.lookupOrNull(operand);
    if (!newOperand)
      return failure();

    auto IT = cast<RankedTensorType>(newOperand.getType());
    auto T = RankedTensorType::get(IT.getShape(),
                                   makeIndexToI64(op->getResult(0).getType()));

    auto newOp = Operation::create(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        op->getName(), {T}, {newOperand}, op->getAttrs(), mlir::PropertyRef(),
        {}, 0);
    mapping.map(op->getResult(0), newOp->getResult(0));
    maps[newOp->getResult(0)] = maps.lookup(newOperand);

    builder.insert(newOp);
    return success();
  }

  // binary ops
  if (isa<arith::MulIOp, arith::MulFOp, arith::AddIOp, arith::AddFOp,
          arith::SubIOp, arith::SubFOp, arith::DivFOp, arith::DivSIOp,
          arith::DivUIOp, arith::OrIOp, arith::AndIOp, arith::XOrIOp,
          arith::CmpIOp, arith::CmpFOp, arith::ShRUIOp, arith::ShRSIOp,
          arith::ShLIOp, arith::MinimumFOp, arith::MaximumFOp, arith::MaxNumFOp,
          arith::MinNumFOp, arith::MinUIOp, arith::MinSIOp, arith::MaxUIOp,
          arith::MaxSIOp, arith::RemSIOp, arith::RemUIOp, arith::RemFOp,
          math::CopySignOp, math::Atan2Op, math::PowFOp, enzymexla::HypotOp>(
          op)) {
    assert(op->getNumOperands() == 2 && op->getNumResults() == 1);

    Value a = mapping.lookupOrNull(op->getOperand(0)),
          b = mapping.lookupOrNull(op->getOperand(1));
    if (!a || !b)
      return failure();

    auto itA = maps.find(a), itB = maps.find(b);
    if (itA == maps.end() || itB == maps.end())
      return failure();
    auto outputMap =
        alignMemoryAccess(a, itA->second, b, itB->second, builder, pc);
    if (failed(outputMap))
      return failure();
    assert(a.getType() == b.getType());

    auto IT = cast<RankedTensorType>(a.getType());
    Type result = RankedTensorType::get(
        IT.getShape(), makeIndexToI64(op->getResult(0).getType()));

    auto newOp = Operation::create(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        op->getName(), {result}, {a, b}, op->getAttrs(), mlir::PropertyRef(),
        {}, 0);

    builder.insert(newOp);

    for (auto [oldRes, newRes] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      mapping.map(oldRes, newRes);
      maps[newRes] = *outputMap;
    }

    return success();
  }

  // ternary ops
  if (isa<arith::SelectOp, math::FmaOp, enzymexla::FMulAddOp>(op)) {
    assert(op->getNumOperands() == 3 && op->getNumResults() == 1);

    Value a = mapping.lookupOrNull(op->getOperand(0)),
          b = mapping.lookupOrNull(op->getOperand(1)),
          c = mapping.lookupOrNull(op->getOperand(2));
    if (!a || !b || !c || !maps.count(a) || !maps.count(b) || !maps.count(c))
      return failure();

    auto mapA = maps.lookup(a), mapB = maps.lookup(b), mapC = maps.lookup(c);

    Value dsts[] = {b, c};
    affine::AffineValueMap submaps[] = {mapB, mapC};
    auto outputMap = alignMemoryAccess(a, mapA, dsts, submaps, builder, pc);
    if (failed(outputMap))
      return failure();
    b = dsts[0];
    c = dsts[1];
    assert(b.getType() == c.getType());

    Type result = b.getType();

    auto newOp = Operation::create(
        rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        op->getName(), {result}, {a, b, c}, op->getAttrs(), mlir::PropertyRef(),
        {}, 0);

    builder.insert(newOp);

    for (auto [oldRes, newRes] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      mapping.map(oldRes, newRes);
      maps[newRes] = *outputMap;
    }

    return success();
  }

  // An alloca scope only delimits stack lifetime, meaningless under value
  // semantics: raise its single-block body and forward the yields.
  if (auto scope = dyn_cast<memref::AllocaScopeOp>(op)) {
    Region &r = scope.getBodyRegion();
    if (!r.hasOneBlock())
      return failure();
    Block *body = &r.front();
    for (auto &innerOp : body->without_terminator()) {
      if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, pc)
              .failed())
        return failure();
    }
    Operation *term = body->getTerminator();
    for (auto [res, yielded] :
         llvm::zip_equal(scope->getResults(), term->getOperands()))
      mapping.map(res, mapping.lookup(yielded));
    return success();
  }

  // An execute region wraps the inliner's cloned callee CFG. It raises when
  // there is a unique live path from the entry to the yield, where a block
  // is dead if every path out of it reaches llvm.unreachable (abort
  // branches); a real diamond or a revisited block fails.
  if (auto exec = dyn_cast<scf::ExecuteRegionOp>(op)) {
    Region &r = exec.getRegion();
    DenseSet<Block *> trapping = getGuaranteedUnreachable(r);
    Block *cur = &r.front();
    DenseSet<Block *> visited;
    while (true) {
      if (!visited.insert(cur).second)
        return failure();
      for (auto &innerOp : cur->without_terminator()) {
        if (tryRaisingOpToStableHLO(&innerOp, mapping, builder, maps, pc)
                .failed())
          return failure();
      }
      Operation *term = cur->getTerminator();
      if (isa<scf::YieldOp>(term)) {
        for (auto [res, yielded] :
             llvm::zip_equal(exec->getResults(), term->getOperands()))
          mapping.map(res, mapping.lookup(yielded));
        return success();
      }
      auto br = dyn_cast<BranchOpInterface>(term);
      if (!br)
        return failure();
      Block *next = nullptr;
      int64_t liveIdx = -1;
      for (auto [i, succ] : llvm::enumerate(term->getSuccessors())) {
        if (trapping.contains(succ))
          continue;
        if (next)
          return failure();
        next = succ;
        liveIdx = i;
      }
      if (!next)
        return failure();
      auto sops = br.getSuccessorOperands(liveIdx);
      for (auto [ba, v] :
           llvm::zip(next->getArguments(), sops.getForwardedOperands()))
        mapping.map(ba, mapping.lookup(v));
      cur = next;
    }
  }

  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {

    Value cond = mapping.lookupOrNull(ifOp.getCondition());
    if (!cond || !maps.count(cond))
      return failure();
    if (emitIfAsSelect(op, cond, maps.lookup(cond), builder, mapping, maps, pc)
            .failed())
      return failure();

    return success();
  }

  if (auto ifOp = dyn_cast<affine::AffineIfOp>(op)) {

    auto is = ifOp.getIntegerSet();

    Value cond = nullptr;
    affine::AffineValueMap map(AffineMap::get(ifOp.getContext()), {});

    affine::AffineValueMap constraintMap(
        AffineMap::get(is.getNumDims(), is.getNumSymbols(), is.getConstraints(),
                       is.getContext()),
        ifOp.getOperands());
    constraintMap.composeSimplifyAndCanonicalize();

    for (auto [constraint, eq] : llvm::zip_equal(
             constraintMap.getAffineMap().getResults(), is.getEqFlags())) {
      auto expanded = expandAffineExpr(
          builder,
          rewriteLocation(ifOp.getLoc(), pc.options.strip_llvm_debuginfo),
          constraint, constraintMap.getOperands(), mapping, maps,
          constraintMap.getNumDims(), pc);
      if (failed(expanded))
        return failure();
      auto [expandedExpr, outputMap] = *expanded;
      Value zero = stablehlo::ConstantOp::create(
          builder,
          rewriteLocation(ifOp.getLoc(), pc.options.strip_llvm_debuginfo),
          cast<ShapedType>(expandedExpr.getType()),
          SplatElementsAttr::get(
              cast<ShapedType>(expandedExpr.getType()),
              ArrayRef<Attribute>(IntegerAttr::get(builder.getI64Type(), 0))));
      Value newCond = stablehlo::CompareOp::create(
          builder,
          rewriteLocation(ifOp.getLoc(), pc.options.strip_llvm_debuginfo),
          expandedExpr, zero,
          eq ? stablehlo::ComparisonDirection::EQ
             : stablehlo::ComparisonDirection::GE);
      if (cond) {
        auto aligned =
            alignMemoryAccess(cond, map, newCond, outputMap, builder, pc);
        if (failed(aligned))
          return failure();
        map = *aligned;
        cond = stablehlo::AndOp::create(
            builder,
            rewriteLocation(ifOp.getLoc(), pc.options.strip_llvm_debuginfo),
            cond, newCond);
      } else {
        cond = newCond;
        map = outputMap;
      }
    }

    maps[cond] = map;

    if (emitIfAsSelect(op, cond, map, builder, mapping, maps, pc).failed())
      return failure();

    return success();
  }

  // Inner parallel for loops
  if (auto parallelOp = dyn_cast<affine::AffineParallelOp>(op)) {
    return tryRaisingParallelOpToStableHLO(parallelOp, mapping, builder, maps,
                                           pc);
  }

  // Inner for op
  if (auto forOp = dyn_cast<affine::AffineForOp>(op)) {
    if (pc.options.raiseTridiagonalSolve) {
      // A back substitution already raised with its forward loop.
      if (mapping.contains(op))
        return success();
      if (auto sweep = matchThomasSweep(forOp)) {
        // An earlier, abandoned attempt may have left the mark.
        mapping.erase(sweep->backward.getOperation());
        if (tryRaisingThomasSweepToStableHLO(*sweep, mapping, builder, maps, pc)
                .succeeded())
          return success();
      }
    }
    if (pc.options.enableLockstepFor && forOp.hasConstantBounds() &&
        tryRaisingLockStepForOpToStableHLO(forOp, mapping, builder, maps, pc)
            .succeeded()) {
      return success();
    }
    // Nested constant-bound loops unroll multiplicatively (a generic
    // max-degree kernel reaches millions of ops and gigabytes of module
    // text); past a budget, iterating as a while beats unrolling even when
    // the preference says otherwise.
    bool hugeUnroll =
        pc.options.unrollBudget >= 0 && forOp.hasConstantBounds() &&
        unrollCost(forOp.getOperation()) > pc.options.unrollBudget;
    // A loop whose trip count is only known at runtime can still iterate as
    // a while, whatever the preference says.
    if ((pc.options.preferWhileRaising || !forOp.hasConstantBounds() ||
         hugeUnroll) &&
        tryRaisingForOpToStableHLOWhile(forOp, mapping, builder, maps, pc)
            .succeeded()) {
      return success();
    }
    if (tryRaisingForOpToStableHLOUnroll(forOp, mapping, builder, maps, pc)
            .succeeded()) {
      return success();
    }
    // The preference skipped the while for constant bounds; as a last
    // resort a sequential while still raises what lockstep and unrolling
    // could not (accumulators chained through nested reductions).
    if (!pc.options.preferWhileRaising && forOp.hasConstantBounds() &&
        tryRaisingForOpToStableHLOWhile(forOp, mapping, builder, maps, pc)
            .succeeded()) {
      return success();
    }
    if (tryRaisingAffineForOpToMaskedWhile(forOp, mapping, builder, maps, pc)
            .succeeded()) {
      return success();
    }
  }

  if (auto scfFor = dyn_cast<scf::ForOp>(op)) {
    if (tryRaisingSCFForOpToStableHLOWhile(scfFor, mapping, builder, maps, pc)
            .succeeded())
      return success();
    if (tryRaisingSCFForOpToMaskedWhile(scfFor, mapping, builder, maps, pc)
            .succeeded())
      return success();
  }

  if (auto scfWhile = dyn_cast<scf::WhileOp>(op)) {
    if (tryRaisingSCFWhileOpToStableHLO(scfWhile, mapping, builder, maps, pc)
            .succeeded())
      return success();
    if (tryRaisingSCFWhileOpToMaskedWhile(scfWhile, mapping, builder, maps, pc)
            .succeeded())
      return success();
  }

  if (auto alloca = dyn_cast<memref::AllocaOp>(op)) {
    // Kernel scratch: a fresh buffer per iteration of whatever loop holds
    // it, which is exactly what materializing its initial value where the
    // alloca sits gives. Reads before any write see zeros.
    auto MT = alloca.getType();
    if (!MT.hasStaticShape() || !isXLACompatiblePrimitive(MT.getElementType()))
      return op->emitError("cannot raise dynamic or non-primitive alloca")
             << *op;
    // Under batched axes every lane owns a copy: the buffer gets one leading
    // dimension per batched axis whose loop encloses the alloca, and its map
    // records the axes so that each access indexes its lane's copy first.
    // Shared memory sits between the grid and the thread parallel, so it
    // batches over the grid alone.
    SmallVector<int64_t> shape;
    SmallVector<Value> laneIVs;
    for (auto [range, iv] : llvm::zip(pc.ranges, pc.ivs)) {
      Operation *owner = affine::getAffineParallelInductionVarOwner(iv);
      if (!owner)
        owner = affine::getForInductionVarOwner(iv);
      if (!owner || !owner->isAncestor(alloca))
        continue;
      shape.push_back(range.getNumIters());
      laneIVs.push_back(iv);
    }
    shape.append(MT.getShape().begin(), MT.getShape().end());
    auto TT = RankedTensorType::get(shape, MT.getElementType());
    Value zero = stablehlo::ConstantOp::create(
        builder, rewriteLocation(op->getLoc(), pc.options.strip_llvm_debuginfo),
        TT, cast<ElementsAttr>(makeAttr(TT, 0)));
    mapping.map(alloca.getResult(), zero);
    maps[zero] = affine::AffineValueMap(AffineMap::get(op->getContext()), {});
    if (!laneIVs.empty()) {
      SmallVector<AffineExpr> exprs;
      for (unsigned k = 0; k < laneIVs.size(); ++k)
        exprs.push_back(getAffineDimExpr(k, op->getContext()));
      maps[alloca.getResult()] = affine::AffineValueMap(
          AffineMap::get(laneIVs.size(), 0, exprs, op->getContext()), laneIVs);
    }
    return success();
  }

  if (isa<LLVM::NoAliasScopeDeclOp>(op)) {
    return success();
  }

  // Raised execution is ordered over whole tensors: a store over a batched
  // thread axis completes for the entire axis before the next op runs, which
  // is exactly what the barrier guaranteed.
  if (isa<enzymexla::BarrierOp>(op)) {
    // Raised execution is ordered over whole tensors, so a barrier over
    // batched axes is a no-op. That is only sound for the axes the barrier
    // spans when they are batched: an induction variable of a dynamically
    // sized loop raises serialized, with no whole-tensor ordering to lean
    // on, and dropping the barrier would let one lane run ahead of the
    // others' stores.
    for (Value iv : op->getOperands()) {
      auto ba = dyn_cast<BlockArgument>(iv);
      if (!ba)
        continue;
      Operation *owner = ba.getOwner()->getParentOp();
      if (auto par = dyn_cast<affine::AffineParallelOp>(owner)) {
        if (!par.getConstantRanges())
          return op->emitError(
              "barrier over a dynamically sized parallel axis");
        continue;
      }
      if (isa<affine::AffineForOp, scf::ForOp, scf::WhileOp>(owner))
        return op->emitError("barrier over a dynamically sized parallel axis");
    }
    return success();
  }

  // An optimizer hint carries no semantics a tensor program needs.
  if (isa<LLVM::AssumeOp>(op))
    return success();

  return op->emitError("cannot raise op to stablehlo") << *op;
}

static void
replaceAffineFuncWithStableHLOFunc(func::FuncOp oldFunc, func::FuncOp newFunc,
                                   llvm::ArrayRef<Operation *> users,
                                   bool strip_llvm_debuginfo) {
  for (auto op : users) {
    auto user = dyn_cast<enzymexla::JITCallOp>(op);

    OpBuilder builder(user);
    auto newCall = func::CallOp::create(
        builder, rewriteLocation(user->getLoc(), strip_llvm_debuginfo), newFunc,
        user->getOperands());

    auto operand_aliases = user.getOutputOperandAliases();
    assert(operand_aliases.size() == user.getNumResults());

    SmallVector<Value> replacements;
    for (auto alias_attr : operand_aliases) {
      auto alias = cast<mlir::stablehlo::OutputOperandAliasAttr>(alias_attr);
      auto operandIndex = alias.getOperandIndex();
      replacements.push_back(newCall.getResult(operandIndex));
    }

    for (auto [oldRes, newRes] :
         llvm::zip_equal(user->getResults(), replacements)) {
      oldRes.replaceAllUsesWith(newRes);
    }

    user->erase();
  }

  oldFunc->erase();
}

static bool tryRaisingToStableHLO(func::FuncOp func,
                                  ArrayRef<Operation *> users,
                                  ParallelContext::Options &options) {
  Block *body = &func->getRegion(0).front();
  Block *newBlock = new Block();

  IRMapping mapping;
  mapping.map(body, newBlock);

  SmallVector<Type> tensorTypes;
  for (auto arg : body->getArguments()) {
    auto MT = cast<MemRefType>(arg.getType());
    if (!isXLACompatiblePrimitive(MT.getElementType())) {
      func.emitError("unsupported element type for argument for XLA: ")
          << MT.getElementType();
      delete newBlock;
      return false;
    }
    auto TT = RankedTensorType::get(MT.getShape(), MT.getElementType());
    auto newArg = newBlock->addArgument(
        TT, rewriteLocation(arg.getLoc(), options.strip_llvm_debuginfo));
    mapping.map(arg, newArg);
    tensorTypes.push_back(TT);
  }

  auto modOp = func->getParentOfType<ModuleOp>();

  auto newFuncType =
      FunctionType::get(func->getContext(), tensorTypes, tensorTypes);

  std::string name = func.getSymName().str();
  name += "_raised";

  auto newFunc = func::FuncOp::create(
      rewriteLocation(func->getLoc(), options.strip_llvm_debuginfo), name,
      newFuncType);
  newFunc.setVisibility(mlir::SymbolTable::Visibility::Private);
  newFunc.getBody().push_back(newBlock);

  OpBuilder builder(newBlock, newBlock->end());

  bool anyFailed = false;

  llvm::DenseMap<Value, affine::AffineValueMap> maps;

  ParallelContext emptyPc = ParallelContext::getEmpty(options);
  for (auto &it : body->without_terminator()) {
    anyFailed =
        tryRaisingOpToStableHLO(&it, mapping, builder, maps, emptyPc).failed();
    if (anyFailed)
      break;
  }

  if (anyFailed) {
    newFunc->erase();
    return false;
  }

  SmallVector<Value> results;
  for (auto arg : body->getArguments()) {
    auto val = mapping.lookup(arg);
    results.push_back(val);
  }

  func::ReturnOp::create(
      builder, rewriteLocation(func->getLoc(), options.strip_llvm_debuginfo),
      results);
  modOp.getBody()->push_back(newFunc);

  replaceAffineFuncWithStableHLOFunc(func, newFunc, users,
                                     options.strip_llvm_debuginfo);

  return true;
}

namespace {

// select(!op, lhs, rhs) --> select(op, rhs, lhs)
struct PushReductionsDown : public OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddFOp op,
                                PatternRewriter &rewriter) const final {
    for (int i = 0; i < 2; i++) {
      auto lhs = op->getOperand(i).getDefiningOp<arith::AddFOp>();
      if (!lhs)
        continue;
      auto rhs = op->getOperand(1 - i);
      if (auto ba0 = dyn_cast<BlockArgument>(rhs)) {
        if (isa<affine::AffineForOp>(ba0.getOwner()->getParentOp()))
          continue;
      }
      for (int j = 0; j < 2; j++) {
        auto ba = dyn_cast<BlockArgument>(lhs->getOperand(j));
        if (!ba)
          continue;
        if (!isa<affine::AffineForOp>(ba.getOwner()->getParentOp()))
          continue;
        auto add2 =
            arith::AddFOp::create(rewriter, rewriteLocation(op.getLoc(), false),
                                  rhs, lhs->getOperand(1 - j));
        rewriter.replaceOpWithNewOp<arith::AddFOp>(op, add2, ba);
        return success();
      }
    }
    return failure();
  }
};

struct AffineToStableHLORaisingPass
    : public enzyme::impl::AffineToStableHLORaisingBase<
          AffineToStableHLORaisingPass> {
  using AffineToStableHLORaisingBase::AffineToStableHLORaisingBase;

  // A pointer comparison has no tensor form, so a null check of an optional
  // buffer computed inside the kernel blocks capturing the pointer. When
  // both pointers are defined outside the wrapper the comparison is the
  // host's to compute: hoist it out, so the kernel captures the resulting
  // flag instead.
  static void hoistWrapperInvariantPointerCompares(Operation *g) {
    auto definedOutside = [&](Value v) {
      if (auto ba = dyn_cast<BlockArgument>(v))
        return !g->isProperAncestor(ba.getOwner()->getParentOp()) &&
               ba.getOwner()->getParentOp() != g;
      return !g->isProperAncestor(v.getDefiningOp());
    };
    SmallVector<LLVM::ICmpOp> toHoist;
    g->walk([&](LLVM::ICmpOp cmp) {
      if (!isa<LLVM::LLVMPointerType>(cmp.getLhs().getType()))
        return;
      if (definedOutside(cmp.getLhs()) && definedOutside(cmp.getRhs()))
        toHoist.push_back(cmp);
    });
    for (auto cmp : toHoist)
      cmp->moveBefore(g);
  }

  // An access does not care about the address space of its base, but the
  // raising identifies buffers by SSA root: a memory_space_cast view would
  // split one buffer into two roots and lose store propagation. Retarget the
  // accesses to the source and drop the cast.
  // If `arg` (a memref view or a pointer) is the address of a constant
  // global, clone the address (and the view) to the region entry and redirect
  // the region's uses to the clone; being constant, nothing in the region
  // could have written through it.
  static bool moveConstantGlobalViewIntoRegion(Value arg, Operation *region,
                                               Block *body) {
    auto p2m = arg.getDefiningOp<enzymexla::Pointer2MemrefOp>();
    Value ptr = p2m ? p2m.getSource() : arg;
    auto addr = ptr.getDefiningOp<LLVM::AddressOfOp>();
    if (!addr || !constantGlobalInitializer(addr))
      return false;
    OpBuilder b(region->getContext());
    b.setInsertionPointToStart(body);
    IRMapping cl;
    Operation *c = b.clone(*addr, cl);
    if (p2m) {
      b.setInsertionPointAfter(c);
      b.clone(*p2m, cl);
    }
    arg.replaceUsesWithIf(cl.lookup(arg), [&](OpOperand &use) {
      return region->isProperAncestor(use.getOwner());
    });
    return true;
  }

  static void stripAccessMemorySpaceCasts(Operation *root) {
    SmallVector<memref::MemorySpaceCastOp> casts;
    root->walk([&](memref::MemorySpaceCastOp c) { casts.push_back(c); });
    for (auto c : casts) {
      if (!llvm::all_of(c->getUsers(), [](Operation *u) {
            return isa<affine::AffineLoadOp, affine::AffineStoreOp,
                       memref::LoadOp, memref::StoreOp, enzyme::AtomicRMWOp,
                       enzyme::AffineAtomicRMWOp>(u);
          }))
        continue;
      for (Operation *u : llvm::make_early_inc_range(c->getUsers()))
        u->replaceUsesOfWith(c.getResult(), c.getSource());
      c.erase();
    }
  }

  // A parallel dimension whose extent is only known at runtime cannot become
  // a tensor axis, but its iterations are still independent: peel each such
  // dimension into an affine.for tagged enzymexla.parallel, which the while
  // raising then iterates, leaving the constant-extent dimensions to raise as
  // axes. The tag rides onto the stablehlo.while so downstream passes know
  // the iterations commute.
  // The bound the relation `v REL C` puts on v when it holds, or when its
  // negation holds.
  static std::optional<int64_t> relationBound(arith::CmpIOp cmp, Value v,
                                              bool holds) {
    APInt cst;
    bool onLhs =
        cmp.getLhs() == v && matchPattern(cmp.getRhs(), m_ConstantInt(&cst));
    if (!onLhs &&
        !(cmp.getRhs() == v && matchPattern(cmp.getLhs(), m_ConstantInt(&cst))))
      return std::nullopt;
    arith::CmpIPredicate pred =
        onLhs ? cmp.getPredicate() : swapPredicate(cmp.getPredicate());
    if (!holds)
      pred = arith::invertPredicate(pred);
    int64_t c = cst.getSExtValue();
    switch (pred) {
    case arith::CmpIPredicate::eq:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      return c;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      return c - 1;
    default:
      return std::nullopt;
    }
  }

  // Upper bound on `v` from the guards dominating `anchor`: a verify
  // `if (v REL C) <noreturn>` leaves the complementary relation holding on
  // every path that reaches the anchor, and inside the surviving branch of an
  // enclosing `if (v REL C)` the relation holds.
  // Whether `ifOp` is a verify dominating `anchor`: exactly one arm aborts,
  // so on every path reaching the anchor the condition holds (true) or its
  // negation does (false).
  static std::optional<bool> dominatingVerify(scf::IfOp ifOp,
                                              Operation *anchor) {
    auto aborts = [](Region &region) {
      return region
          .walk([](LLVM::UnreachableOp) { return WalkResult::interrupt(); })
          .wasInterrupted();
    };
    bool thenAborts = aborts(ifOp.getThenRegion());
    bool elseAborts =
        !ifOp.getElseRegion().empty() && aborts(ifOp.getElseRegion());
    if (thenAborts == elseAborts)
      return std::nullopt;
    Operation *a = anchor;
    while (a && a->getBlock() != ifOp->getBlock())
      a = a->getParentOp();
    if (!a || a == ifOp || !ifOp->isBeforeInBlock(a))
      return std::nullopt;
    return elseAborts;
  }

  static std::optional<int64_t> guardBound(Value v, Operation *anchor) {
    if (!anchor)
      return std::nullopt;
    std::optional<int64_t> bound;
    for (Operation *user : v.getUsers()) {
      auto cmp = dyn_cast<arith::CmpIOp>(user);
      if (!cmp)
        continue;
      for (Operation *condUser : cmp->getUsers()) {
        auto ifOp = dyn_cast<scf::IfOp>(condUser);
        if (!ifOp || ifOp.getCondition() != cmp.getResult())
          continue;
        auto holds = dominatingVerify(ifOp, anchor);
        if (!holds)
          continue;
        if (auto b = relationBound(cmp, v, *holds))
          bound = std::min(bound.value_or(*b), *b);
      }
    }
    for (Operation *cur = anchor; cur->getParentOp();
         cur = cur->getParentOp()) {
      auto ifOp = dyn_cast<scf::IfOp>(cur->getParentOp());
      if (!ifOp)
        continue;
      auto cmp = ifOp.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        continue;
      bool inThen = cur->getParentRegion() == &ifOp.getThenRegion();
      if (auto b = relationBound(cmp, v, /*holds=*/inThen))
        bound = std::min(bound.value_or(*b), *b);
    }
    // In a function affine-cfg could not structure (MFEM's verify error
    // paths carry exception edges), the guard is a cf.cond_br. Its condition
    // holds at the anchor when every path there takes one of its edges: the
    // edge's target dominates the anchor's block and is entered only through
    // that edge.
    Block *block = anchor->getBlock();
    while (block && !isa<FunctionOpInterface>(block->getParentOp()))
      block = block->getParentOp()->getBlock();
    if (!block)
      return bound;
    DominanceInfo dominance(block->getParentOp());
    for (Operation *user : v.getUsers()) {
      auto cmp = dyn_cast<arith::CmpIOp>(user);
      if (!cmp)
        continue;
      for (Operation *condUser : cmp->getUsers()) {
        auto branch = dyn_cast<cf::CondBranchOp>(condUser);
        if (!branch || branch.getCondition() != cmp.getResult())
          continue;
        std::optional<bool> holds;
        for (auto [dest, taken] : {std::pair(branch.getTrueDest(), true),
                                   std::pair(branch.getFalseDest(), false)})
          if (dest->getSinglePredecessor() == branch->getBlock() &&
              dominance.dominates(dest, block))
            holds = taken;
        if (!holds)
          continue;
        if (auto b = relationBound(cmp, v, *holds))
          bound = std::min(bound.value_or(*b), *b);
      }
    }
    return bound;
  }

  // The constant upper bound of an extent value, where one can be derived:
  // the value itself when constant, the constant side of a min it is
  // clamped by (MFEM's block sizes arrive as min(1 << log2(N), 256)), the
  // arithmetic the launch plumbing wraps it in, or a guard dominating
  // `anchor`.
  static std::optional<int64_t>
  derivedExtentBound(Value v, unsigned depth = 0, Operation *anchor = nullptr) {
    if (depth > 8)
      return std::nullopt;
    while (true) {
      if (auto c = v.getDefiningOp<arith::IndexCastOp>()) {
        v = c.getIn();
        continue;
      }
      if (auto c = v.getDefiningOp<arith::IndexCastUIOp>()) {
        v = c.getIn();
        continue;
      }
      break;
    }
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst)))
      return cst.getSExtValue();
    Operation *def = v.getDefiningOp();
    auto operandBound = [&](unsigned i) {
      return derivedExtentBound(def->getOperand(i), depth + 1, anchor);
    };
    // A min is bounded by either bounded side; a max or a select needs both.
    if (isa_and_nonnull<arith::MinSIOp, arith::MinUIOp, LLVM::SMinOp,
                        LLVM::UMinOp>(def)) {
      auto l = operandBound(0), r = operandBound(1);
      if (l && r)
        return std::min(*l, *r);
      return l ? l : r;
    }
    if (isa_and_nonnull<arith::MaxSIOp, arith::MaxUIOp, LLVM::SMaxOp,
                        LLVM::UMaxOp, arith::SelectOp>(def)) {
      unsigned first = isa<arith::SelectOp>(def);
      auto l = operandBound(first), r = operandBound(first + 1);
      if (l && r)
        return std::max(*l, *r);
      return std::nullopt;
    }
    if (isa_and_nonnull<arith::ExtUIOp, arith::ExtSIOp>(def))
      return operandBound(0);
    APInt k;
    // Launch dims are non-negative by construction, so a product of two
    // bounded dims (a dof count like 2*(D1D-1)*D1D) stays under the product
    // of the bounds.
    if (auto mul = dyn_cast_or_null<arith::MulIOp>(def)) {
      auto l = operandBound(0);
      auto r = matchPattern(mul.getRhs(), m_ConstantInt(&k))
                   ? std::optional<int64_t>(k.getSExtValue())
                   : operandBound(1);
      if (l && r && *l >= 0 && *r >= 0 && (*l == 0 || *r <= INT64_MAX / *l))
        return *l * *r;
      return std::nullopt;
    }
    // A doubling like 2*(D1D-1) reaches here as a left shift.
    if (auto shl = dyn_cast_or_null<arith::ShLIOp>(def)) {
      if (!matchPattern(shl.getRhs(), m_ConstantInt(&k)) || k.uge(63))
        return std::nullopt;
      auto b = operandBound(0);
      if (b && *b >= 0 && *b <= (INT64_MAX >> k.getZExtValue()))
        return *b << k.getZExtValue();
      return std::nullopt;
    }
    if (isa_and_nonnull<arith::AddIOp, arith::SubIOp>(def)) {
      if (!matchPattern(def->getOperand(1), m_ConstantInt(&k)))
        return std::nullopt;
      auto b = operandBound(0);
      if (!b)
        return std::nullopt;
      return isa<arith::AddIOp>(def) ? *b + k.getSExtValue()
                                     : *b - k.getSExtValue();
    }
    return guardBound(v, anchor);
  }

  // Bound on a parallel axis implied by the static scratch buffers its iv
  // indexes: a lane past the buffer extent would access out of bounds, so
  // the axis cannot exceed it. Only accesses every lane is guaranteed to
  // execute count -- directly in the body, or under constant-trip loops.
  static std::optional<int64_t> allocaIndexBound(Operation *loop, Block *body,
                                                 Value iv) {
    std::optional<int64_t> bound;
    body->walk([&](Operation *op) {
      if (!isa<affine::AffineLoadOp, affine::AffineStoreOp, memref::LoadOp,
               memref::StoreOp>(op))
        return;
      for (Operation *a = op->getParentOp(); a != loop; a = a->getParentOp()) {
        auto f = dyn_cast<affine::AffineForOp>(a);
        if (!f || !f.hasConstantBounds() ||
            f.getConstantLowerBound() >= f.getConstantUpperBound())
          return;
      }
      bool isStore = isa<affine::AffineStoreOp, memref::StoreOp>(op);
      Value memref = op->getOperand(isStore);
      auto type = cast<MemRefType>(memref.getType());
      if (!isa_and_nonnull<memref::AllocaOp>(memref.getDefiningOp()) ||
          !type.hasStaticShape())
        return;
      auto indexedByIv = [&](unsigned dim) {
        bound = std::min(bound.value_or(type.getShape()[dim]),
                         type.getShape()[dim]);
      };
      if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op)) {
        affine::AffineValueMap accessMap;
        affine::MemRefAccess(op).getAccessMap(&accessMap);
        for (auto [dim, expr] :
             llvm::enumerate(accessMap.getAffineMap().getResults()))
          if (auto dimExpr = dyn_cast<AffineDimExpr>(expr);
              dimExpr && accessMap.getOperand(dimExpr.getPosition()) == iv)
            indexedByIv(dim);
      } else {
        for (auto [dim, index] :
             llvm::enumerate(op->getOperands().drop_front(1 + isStore)))
          if (index == iv)
            indexedByIv(dim);
      }
    });
    return bound;
  }

  // A launch dimension stripped of the casts between the host value and the
  // launch operand.
  static Value launchDimRoot(Value v) {
    while (isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp,
                           arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(
        v.getDefiningOp()))
      v = v.getDefiningOp()->getOperand(0);
    return v;
  }

  // Two values a dominating noreturn verify pins equal (MFEM_VERIFY(q == d))
  // share their launch-budget dimension.
  static bool guardEqual(Value a, Value b, Operation *anchor) {
    if (a == b)
      return true;
    auto fn = anchor->getParentOfType<FunctionOpInterface>();
    if (!fn)
      return false;
    bool eq = false;
    fn->walk([&](arith::CmpIOp cmp) {
      if (eq || !((cmp.getLhs() == a && cmp.getRhs() == b) ||
                  (cmp.getLhs() == b && cmp.getRhs() == a)))
        return;
      for (Operation *condUser : cmp->getUsers()) {
        auto ifOp = dyn_cast<scf::IfOp>(condUser);
        if (!ifOp || ifOp.getCondition() != cmp.getResult())
          continue;
        auto holds = dominatingVerify(ifOp, anchor);
        if (!holds)
          continue;
        auto pred = *holds ? cmp.getPredicate()
                           : arith::invertPredicate(cmp.getPredicate());
        if (pred == arith::CmpIPredicate::eq)
          eq = true;
      }
    });
    return eq;
  }

  // A CUDA launch whose block exceeds 1024 threads fails, so the reference
  // execution only ever runs block extents within the hardware budget.
  // When this extent is one of the launch's block dimensions, split the
  // budget over the dimensions sharing its value; other constant block
  // dims consume their share, and unmatched dynamic ones count as >= 1.
  static std::optional<int64_t> launchDimBound(Value ext,
                                               enzymexla::GPUWrapperOp g) {
    Value root = launchDimRoot(ext);
    if (g->getNumOperands() < 6)
      return std::nullopt;
    int64_t budget = 1024;
    unsigned sharing = 0;
    for (unsigned i = 3; i < 6; ++i) {
      Value bd = g->getOperand(i);
      APInt c;
      if (matchPattern(bd, m_ConstantInt(&c))) {
        budget /= std::max<int64_t>(1, c.getSExtValue());
        continue;
      }
      if (guardEqual(launchDimRoot(bd), root, g))
        ++sharing;
    }
    if (!sharing || budget <= 0)
      return std::nullopt;
    // The largest b with b^sharing <= budget.
    int64_t b = budget;
    if (sharing == 2)
      b = (int64_t)std::sqrt((double)budget);
    else if (sharing == 3)
      b = (int64_t)std::cbrt((double)budget);
    while (b > 1) {
      int64_t prod = 1;
      bool over = false;
      for (unsigned i = 0; i < sharing; ++i) {
        if (prod > budget / b) {
          over = true;
          break;
        }
        prod *= b;
      }
      if (!over && prod <= budget)
        break;
      --b;
    }
    return b;
  }

  // The range of an affine expression over ranges of its dims and symbols,
  // by interval arithmetic: exact for the linear expressions loop bounds are
  // made of, a superset otherwise.
  static std::optional<std::pair<int64_t, int64_t>>
  affineExprRange(AffineExpr e, ArrayRef<std::pair<int64_t, int64_t>> dimRanges,
                  ArrayRef<std::pair<int64_t, int64_t>> symRanges) {
    if (auto c = dyn_cast<AffineConstantExpr>(e))
      return std::make_pair(c.getValue(), c.getValue());
    if (auto d = dyn_cast<AffineDimExpr>(e))
      return dimRanges[d.getPosition()];
    if (auto s = dyn_cast<AffineSymbolExpr>(e))
      return symRanges[s.getPosition()];
    auto bin = cast<AffineBinaryOpExpr>(e);
    auto l = affineExprRange(bin.getLHS(), dimRanges, symRanges);
    if (!l)
      return std::nullopt;
    auto rc = dyn_cast<AffineConstantExpr>(bin.getRHS());
    switch (e.getKind()) {
    case AffineExprKind::Add: {
      auto r = affineExprRange(bin.getRHS(), dimRanges, symRanges);
      if (!r)
        return std::nullopt;
      return std::make_pair(l->first + r->first, l->second + r->second);
    }
    case AffineExprKind::Mul: {
      // Affine keeps the constant factor on the right.
      if (!rc)
        return std::nullopt;
      int64_t k = rc.getValue();
      if (k >= 0)
        return std::make_pair(l->first * k, l->second * k);
      return std::make_pair(l->second * k, l->first * k);
    }
    case AffineExprKind::FloorDiv:
      if (!rc || rc.getValue() <= 0)
        return std::nullopt;
      return std::make_pair(llvm::divideFloorSigned(l->first, rc.getValue()),
                            llvm::divideFloorSigned(l->second, rc.getValue()));
    case AffineExprKind::CeilDiv:
      if (!rc || rc.getValue() <= 0)
        return std::nullopt;
      return std::make_pair(llvm::divideCeilSigned(l->first, rc.getValue()),
                            llvm::divideCeilSigned(l->second, rc.getValue()));
    case AffineExprKind::Mod: {
      if (!rc || rc.getValue() <= 0)
        return std::nullopt;
      int64_t k = rc.getValue();
      // Within one period the residue grows with the value.
      if (llvm::divideFloorSigned(l->first, k) ==
          llvm::divideFloorSigned(l->second, k))
        return std::make_pair(llvm::mod(l->first, k), llvm::mod(l->second, k));
      return std::make_pair(int64_t(0), k - 1);
    }
    default:
      return std::nullopt;
    }
  }

  // An affine expression's value at a point, when it folds to one.
  static std::optional<int64_t>
  affineExprAt(AffineExpr e, ArrayRef<int64_t> dims, ArrayRef<int64_t> syms) {
    SmallVector<AffineExpr> dimExprs, symExprs;
    for (int64_t v : dims)
      dimExprs.push_back(getAffineConstantExpr(v, e.getContext()));
    for (int64_t v : syms)
      symExprs.push_back(getAffineConstantExpr(v, e.getContext()));
    AffineExpr folded =
        simplifyAffineExpr(e.replaceDimsAndSymbols(dimExprs, symExprs), 0, 0);
    if (auto c = dyn_cast<AffineConstantExpr>(folded))
      return c.getValue();
    return std::nullopt;
  }

  // The bounds of an axis whose lower bound is the max of `lbMap`'s results
  // and upper bound the min of `ubMap`'s, read as functions of the values
  // they depend on: the induction variables of enclosing loops, over their
  // constant ranges, and extents (a block size clamped by a min against a
  // constant, capped by a guard, the arithmetic launch plumbing wraps such a
  // value in), non-negative and bounded by what `derivedExtentBound` reads.
  struct AxisBounds {
    struct Operand {
      Value value;
      bool isIV;
      // The first and last value it takes (0 and the bound for an extent).
      std::pair<int64_t, int64_t> range;
    };
    // The distinct values the bounds read.
    SmallVector<Operand> operands;
    // For each bound map, which operand (an index into `operands`, or -1)
    // each of its dims and symbols is.
    SmallVector<int64_t> lbDims, lbSyms, ubDims, ubSyms;
    bool anyIV() const {
      return llvm::any_of(operands, [](const Operand &o) { return o.isIV; });
    }
  };

  // Which operands may give the axis a range.
  struct AxisBoundOptions {
    // Induction variables of enclosing affine.for loops (parallel axes
    // always may).
    bool forIVs = true;
    // Extent values bounded through `derivedExtentBound`, with `anchor` the
    // loop the guards dominating it hold at.
    bool extents = false;
    Operation *anchor = nullptr;
  };

  static std::optional<AxisBounds>
  readAxisBounds(AffineMap lbMap, ValueRange lbOperands, AffineMap ubMap,
                 ValueRange ubOperands, const AxisBoundOptions &opts) {
    AxisBounds bounds;
    auto operandOf = [&](Value v) -> int64_t {
      auto it = llvm::find_if(bounds.operands,
                              [&](const auto &o) { return o.value == v; });
      if (it != bounds.operands.end())
        return it - bounds.operands.begin();
      if (affine::isAffineInductionVar(v)) {
        if (!opts.forIVs && !affine::getAffineParallelInductionVarOwner(v))
          return -1;
        auto range = getIVRange(v);
        if (!range || range->getNumIters() <= 0)
          return -1;
        int64_t first = range->lb,
                last = range->lb + (range->getNumIters() - 1) * range->step;
        bounds.operands.push_back(
            {v, true, {std::min(first, last), std::max(first, last)}});
        return bounds.operands.size() - 1;
      }
      if (!opts.extents)
        return -1;
      auto bound = derivedExtentBound(v, 0, opts.anchor);
      if (!bound || *bound < 0)
        return -1;
      bounds.operands.push_back({v, false, {0, *bound}});
      return bounds.operands.size() - 1;
    };
    auto read = [&](AffineMap map, ValueRange operands,
                    SmallVectorImpl<int64_t> &dims,
                    SmallVectorImpl<int64_t> &syms) {
      for (unsigned i = 0; i < map.getNumDims(); ++i)
        dims.push_back(operandOf(operands[i]));
      for (unsigned i = 0; i < map.getNumSymbols(); ++i)
        syms.push_back(operandOf(operands[map.getNumDims() + i]));
      // Every operand a bound reads must have a range.
      for (AffineExpr e : map.getResults()) {
        for (unsigned i = 0; i < map.getNumDims(); ++i)
          if (dims[i] < 0 && e.isFunctionOfDim(i))
            return false;
        for (unsigned i = 0; i < map.getNumSymbols(); ++i)
          if (syms[i] < 0 && e.isFunctionOfSymbol(i))
            return false;
      }
      return true;
    };
    if (!read(lbMap, lbOperands, bounds.lbDims, bounds.lbSyms) ||
        !read(ubMap, ubOperands, bounds.ubDims, bounds.ubSyms))
      return std::nullopt;
    return bounds;
  }

  // The constant hull [lo, hi) of an axis whose bounds are not constant,
  // when it is worth iterating behind an `lb <= iv < ub` guard instead.
  //
  // An axis whose extent is a bounded dynamic value (a block size clamped by
  // a min against a constant, capped by a guard, limited by the launch
  // budget) batches at the bound rather than peeling to a serial loop: the
  // body sits behind a guard the masking machinery already understands, and
  // barriers over the axis stay batched no-ops.
  //
  // A loop whose bounds vary with the induction variables of enclosing
  // loops (`for j = i to N` under a parallel `i`) would otherwise raise per
  // lane, which skews every use of its induction variable by the lane's
  // lower bound: `j = i + k` turns the stores and loads of a triangular nest
  // into diagonal accesses no slice or dynamic_update_slice can express.
  // Iterating the hull leaves `j` a plain iota the index rewrites see
  // through; it is taken when the hull is no longer than the longest lane,
  // where it costs no more iterations than the masked while did (a
  // triangular nest's hull is exactly its longest lane; a banded loop's is
  // not).
  static std::optional<std::pair<int64_t, int64_t>>
  constantAxisHull(AffineMap lbMap, ValueRange lbOperands, AffineMap ubMap,
                   ValueRange ubOperands, const AxisBoundOptions &opts) {
    if (lbMap.isSingleConstant() && ubMap.isSingleConstant())
      return std::nullopt;
    auto bounds = readAxisBounds(lbMap, lbOperands, ubMap, ubOperands, opts);
    if (!bounds || bounds->operands.empty())
      return std::nullopt;
    // Corner enumeration below is exponential in the operands.
    if (bounds->operands.size() > 8)
      return std::nullopt;

    auto rangesOf = [&](ArrayRef<int64_t> idxs) {
      SmallVector<std::pair<int64_t, int64_t>> ranges;
      for (int64_t idx : idxs)
        ranges.push_back(idx < 0 ? std::make_pair(int64_t(0), int64_t(0))
                                 : bounds->operands[idx].range);
      return ranges;
    };
    auto lbDimRanges = rangesOf(bounds->lbDims),
         lbSymRanges = rangesOf(bounds->lbSyms),
         ubDimRanges = rangesOf(bounds->ubDims),
         ubSymRanges = rangesOf(bounds->ubSyms);

    // The hull: below every lane's lower bound (a max of results is at least
    // each result's minimum) and above every lane's upper bound.
    std::optional<int64_t> hullLo, hullHi;
    for (AffineExpr e : lbMap.getResults()) {
      auto r = affineExprRange(e, lbDimRanges, lbSymRanges);
      if (!r)
        return std::nullopt;
      hullLo = hullLo ? std::max(*hullLo, r->first) : r->first;
    }
    for (AffineExpr e : ubMap.getResults()) {
      auto r = affineExprRange(e, ubDimRanges, ubSymRanges);
      if (!r)
        return std::nullopt;
      hullHi = hullHi ? std::min(*hullHi, r->second) : r->second;
    }
    if (!hullLo || !hullHi || *hullHi <= *hullLo)
      return std::nullopt;
    // Bounded extents batch at the bound unconditionally.
    if (!bounds->anyIV())
      return std::make_pair(*hullLo, *hullHi);

    // The longest lane, bounded below by the lanes at the corners of the
    // enclosing iteration box (exactly the longest for the linear bounds of
    // a triangular nest).
    int64_t longest = 0;
    size_t n = bounds->operands.size();
    for (uint64_t corner = 0; corner < (uint64_t(1) << n); ++corner) {
      auto valuesOf = [&](ArrayRef<int64_t> idxs) {
        SmallVector<int64_t> values;
        for (int64_t idx : idxs) {
          if (idx < 0) {
            values.push_back(0);
            continue;
          }
          auto [first, last] = bounds->operands[idx].range;
          values.push_back((corner >> idx) & 1 ? last : first);
        }
        return values;
      };
      auto lbDims = valuesOf(bounds->lbDims), lbSyms = valuesOf(bounds->lbSyms),
           ubDims = valuesOf(bounds->ubDims), ubSyms = valuesOf(bounds->ubSyms);
      std::optional<int64_t> lb, ub;
      for (AffineExpr e : lbMap.getResults()) {
        auto v = affineExprAt(e, lbDims, lbSyms);
        if (!v)
          return std::nullopt;
        lb = lb ? std::max(*lb, *v) : *v;
      }
      for (AffineExpr e : ubMap.getResults()) {
        auto v = affineExprAt(e, ubDims, ubSyms);
        if (!v)
          return std::nullopt;
        ub = ub ? std::min(*ub, *v) : *v;
      }
      longest = std::max(longest, *ub - *lb);
    }
    if (*hullHi - *hullLo > longest)
      return std::nullopt;
    return std::make_pair(*hullLo, *hullHi);
  }

  // The guard that keeps a widened axis to its lane's own bounds: for the
  // axis' induction variable `iv`, `iv >= lb` for every non-constant lower
  // bound result and `iv < ub` for every non-constant upper bound result,
  // appended to `constraints` over a set whose dims are
  // [`ivs`..., lb dims, ub dims] and symbols [lb symbols, ub symbols].
  static void appendHullGuard(AffineMap lbMap, AffineMap ubMap, unsigned ivPos,
                              unsigned numIVs,
                              SmallVectorImpl<AffineExpr> &constraints) {
    MLIRContext *ctx = lbMap.getContext();
    AffineExpr iv = getAffineDimExpr(ivPos, ctx);
    for (AffineExpr e : lbMap.getResults()) {
      if (isa<AffineConstantExpr>(e))
        continue;
      e = e.shiftDims(lbMap.getNumDims(), numIVs);
      constraints.push_back(iv - e);
    }
    for (AffineExpr e : ubMap.getResults()) {
      if (isa<AffineConstantExpr>(e))
        continue;
      e = e.shiftDims(ubMap.getNumDims(), numIVs + lbMap.getNumDims())
              .shiftSymbols(ubMap.getNumSymbols(), lbMap.getNumSymbols());
      constraints.push_back(e - iv - 1);
    }
  }

  // Wraps the operations of `body` in an `affine.if` on `set(operands)`,
  // carrying the terminator's operands through: the then branch yields what
  // the body yielded, the else branch `carried`.
  static void guardBody(Block *body, IntegerSet set, ValueRange operands,
                        ValueRange carried) {
    Operation *term = body->getTerminator();
    OpBuilder b(term);
    Location loc = term->getLoc();
    SmallVector<Value> yielded(term->getOperands());
    auto ifOp = affine::AffineIfOp::create(b, loc, term->getOperandTypes(), set,
                                           operands,
                                           /*withElseRegion=*/!yielded.empty());
    Block *thenBlk = ifOp.getThenBlock();
    // The builder only terminates the branches of a resultless if.
    auto thenEnd = yielded.empty() ? std::prev(thenBlk->end()) : thenBlk->end();
    thenBlk->getOperations().splice(thenEnd, body->getOperations(),
                                    body->begin(), ifOp->getIterator());
    if (!yielded.empty()) {
      b.setInsertionPointToEnd(thenBlk);
      affine::AffineYieldOp::create(b, loc, yielded);
      b.setInsertionPointToEnd(ifOp.getElseBlock());
      affine::AffineYieldOp::create(b, loc, carried);
      term->setOperands(ifOp.getResults());
    }
  }

  // Gives every loop whose bounds are not constant, but whose constant hull
  // `constantAxisHull` finds worth iterating, that hull as its bounds, with
  // the body behind a guard keeping each lane to its own bounds. A parallel
  // axis so bounded stays an axis instead of peeling to a serial loop (a
  // lane-masked one when its bounds read other axes), whatever its bounds
  // read: even under a serial loop, an axis beats a serial loop. An
  // affine.for so bounded takes the constant-bound paths, which only pays
  // off when lockstep raising may turn it into an axis; otherwise only
  // bounds read from parallel axes (which the masked while would iterate to
  // the longest lane anyway) are widened, and never bounded extents, which
  // a serial loop iterates exactly. Enclosing loops go first, as bounding
  // one makes its induction variable's range constant for the loops inside.
  static void boundLoopAxes(Operation *root, bool lockstepFors) {
    SmallVector<Operation *> worklist;
    root->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<affine::AffineParallelOp, affine::AffineForOp>(op))
        worklist.push_back(op);
    });
    for (Operation *op : worklist) {
      if (auto forOp = dyn_cast<affine::AffineForOp>(op)) {
        if (forOp.hasConstantBounds() || forOp.getStepAsInt() != 1)
          continue;
        AxisBoundOptions opts;
        opts.forIVs = lockstepFors;
        auto hull = constantAxisHull(
            forOp.getLowerBoundMap(), forOp.getLowerBoundOperands(),
            forOp.getUpperBoundMap(), forOp.getUpperBoundOperands(), opts);
        if (!hull)
          continue;
        AffineMap lbMap = forOp.getLowerBoundMap(),
                  ubMap = forOp.getUpperBoundMap();
        SmallVector<AffineExpr> constraints;
        appendHullGuard(lbMap, ubMap, 0, 1, constraints);
        SmallVector<bool> eqs(constraints.size(), false);
        auto set = IntegerSet::get(
            1 + lbMap.getNumDims() + ubMap.getNumDims(),
            lbMap.getNumSymbols() + ubMap.getNumSymbols(), constraints, eqs);
        SmallVector<Value> operands{forOp.getInductionVar()};
        auto lbOps = forOp.getLowerBoundOperands(),
             ubOps = forOp.getUpperBoundOperands();
        operands.append(lbOps.begin(), lbOps.begin() + lbMap.getNumDims());
        operands.append(ubOps.begin(), ubOps.begin() + ubMap.getNumDims());
        operands.append(lbOps.begin() + lbMap.getNumDims(), lbOps.end());
        operands.append(ubOps.begin() + ubMap.getNumDims(), ubOps.end());
        affine::canonicalizeSetAndOperands(&set, &operands);
        guardBody(forOp.getBody(), set, operands, forOp.getRegionIterArgs());
        forOp.setConstantLowerBound(hull->first);
        forOp.setConstantUpperBound(hull->second);
        continue;
      }

      auto par = cast<affine::AffineParallelOp>(op);
      if (!par.getReductions().empty())
        continue;
      unsigned n = par.getNumDims();
      SmallVector<std::pair<unsigned, std::pair<int64_t, int64_t>>> bounded;
      for (unsigned i = 0; i < n; ++i) {
        if (par.getSteps()[i] != 1)
          continue;
        auto lm = par.getLowerBoundMap(i), um = par.getUpperBoundMap(i);
        AxisBoundOptions opts;
        opts.extents = true;
        opts.anchor = par;
        auto hull = constantAxisHull(lm, par.getLowerBoundsOperands(), um,
                                     par.getUpperBoundsOperands(), opts);
        // An extent nothing bounds from its operands is still bounded by the
        // static scratch buffers the axis indexes, or by the launch budget
        // when it is one of the launch's block dimensions. (An axis reading
        // other axes is a lane question `constantAxisHull` settled.)
        auto lb = getConstant(lm);
        if (lb && *lb == 0 && !getConstant(um) && um.getNumResults() == 1 &&
            llvm::none_of(par.getUpperBoundsOperands(),
                          affine::isAffineInductionVar)) {
          std::optional<int64_t> bound;
          if (hull)
            bound = hull->second;
          else
            bound = allocaIndexBound(par.getOperation(), par.getBody(),
                                     par.getBody()->getArgument(i));
          if (auto g = par->getParentOfType<enzymexla::GPUWrapperOp>()) {
            OpBuilder pre(par);
            Value ext = pre.createOrFold<affine::AffineApplyOp>(
                par.getLoc(), um, par.getUpperBoundsOperands());
            if (auto launch = launchDimBound(ext, g))
              bound = std::min(bound.value_or(*launch), *launch);
            // The extent was only needed to find the budget.
            if (auto *def = ext.getDefiningOp();
                def && def->use_empty() && isa<affine::AffineApplyOp>(def))
              def->erase();
          }
          if (bound)
            hull = std::make_pair(int64_t(0), *bound);
        }
        if (hull)
          bounded.push_back({i, *hull});
      }
      if (bounded.empty())
        continue;

      AffineMap lbsMap = par.getLowerBoundsMap(),
                ubsMap = par.getUpperBoundsMap();
      SmallVector<AffineExpr> constraints;
      SmallVector<Value> operands;
      for (auto &[dim, hull] : bounded)
        operands.push_back(par.getIVs()[dim]);
      for (auto [k, w] : llvm::enumerate(bounded))
        appendHullGuard(par.getLowerBoundMap(w.first),
                        par.getUpperBoundMap(w.first), k, bounded.size(),
                        constraints);
      SmallVector<bool> eqs(constraints.size(), false);
      auto set = IntegerSet::get(
          bounded.size() + lbsMap.getNumDims() + ubsMap.getNumDims(),
          lbsMap.getNumSymbols() + ubsMap.getNumSymbols(), constraints, eqs);
      auto lbOps = par.getLowerBoundsOperands(),
           ubOps = par.getUpperBoundsOperands();
      operands.append(lbOps.begin(), lbOps.begin() + lbsMap.getNumDims());
      operands.append(ubOps.begin(), ubOps.begin() + ubsMap.getNumDims());
      operands.append(lbOps.begin() + lbsMap.getNumDims(), lbOps.end());
      operands.append(ubOps.begin() + ubsMap.getNumDims(), ubOps.end());
      affine::canonicalizeSetAndOperands(&set, &operands);
      guardBody(par.getBody(), set, operands, {});

      // The bounded axes' bounds become constant; the rest keep theirs.
      SmallVector<AffineExpr> lbounds, ubounds;
      SmallVector<int32_t> lboundGroup, uboundGroup;
      for (unsigned i = 0; i < n; ++i) {
        auto w =
            llvm::find_if(bounded, [&](const auto &w) { return w.first == i; });
        auto lm = par.getLowerBoundMap(i), um = par.getUpperBoundMap(i);
        if (w != bounded.end()) {
          lbounds.push_back(
              getAffineConstantExpr(w->second.first, par.getContext()));
          ubounds.push_back(
              getAffineConstantExpr(w->second.second, par.getContext()));
          lboundGroup.push_back(1);
          uboundGroup.push_back(1);
          continue;
        }
        lbounds.append(lm.getResults().begin(), lm.getResults().end());
        lboundGroup.push_back(lm.getNumResults());
        ubounds.append(um.getResults().begin(), um.getResults().end());
        uboundGroup.push_back(um.getNumResults());
      }
      // When every bound came out constant, drop the stale operands:
      // downstream batching expects clean constant maps.
      bool allConstant = llvm::all_of(lbounds,
                                      [](AffineExpr e) {
                                        return isa<AffineConstantExpr>(e);
                                      }) &&
                         llvm::all_of(ubounds, [](AffineExpr e) {
                           return isa<AffineConstantExpr>(e);
                         });
      OpBuilder b(par);
      SmallVector<Value> lbOperands(lbOps), ubOperands(ubOps);
      unsigned lbDims = lbsMap.getNumDims(), lbSyms = lbsMap.getNumSymbols(),
               ubDims = ubsMap.getNumDims(), ubSyms = ubsMap.getNumSymbols();
      if (allConstant) {
        lbDims = lbSyms = ubDims = ubSyms = 0;
        lbOperands.clear();
        ubOperands.clear();
      }
      par.setLowerBounds(lbOperands, AffineMap::get(lbDims, lbSyms, lbounds,
                                                    par.getContext()));
      par.setLowerBoundsGroupsAttr(b.getI32TensorAttr(lboundGroup));
      par.setUpperBounds(ubOperands, AffineMap::get(ubDims, ubSyms, ubounds,
                                                    par.getContext()));
      par.setUpperBoundsGroupsAttr(b.getI32TensorAttr(uboundGroup));
    }
  }

  static void peelDynamicParallelDims(Operation *root) {
    SmallVector<affine::AffineParallelOp> worklist;
    root->walk([&](affine::AffineParallelOp par) { worklist.push_back(par); });
    for (auto par : worklist) {
      unsigned n = par.getNumDims();
      SmallVector<unsigned> dyn, stat;
      for (unsigned i = 0; i < n; ++i) {
        if (getConstant(par.getLowerBoundMap(i)) &&
            getConstant(par.getUpperBoundMap(i)))
          stat.push_back(i);
        else
          dyn.push_back(i);
      }
      if (dyn.empty())
        continue;

      // A reduction the loop computes is carried through the peeled loops,
      // from the kind's identity, each iteration combining its value in.
      SmallVector<arith::AtomicRMWKind> kinds;
      for (Attribute r : par.getReductions())
        kinds.push_back(cast<arith::AtomicRMWKindAttr>(r).getValue());
      TypeRange types = par.getResultTypes();

      OpBuilder b(par);
      Location loc = par.getLoc();
      SmallVector<Value> acc;
      for (auto [kind, ty] : llvm::zip_equal(kinds, types))
        acc.push_back(arith::getIdentityValue(kind, ty, b, loc));
      SmallVector<Value> ivRepl(n);
      SmallVector<affine::AffineForOp> fors;
      for (unsigned idx : dyn) {
        auto forOp = affine::AffineForOp::create(
            b, loc, par.getLowerBoundsOperands(), par.getLowerBoundMap(idx),
            par.getUpperBoundsOperands(), par.getUpperBoundMap(idx),
            par.getSteps()[idx], acc);
        forOp->setDiscardableAttrs(par->getDiscardableAttrDictionary());
        forOp->setAttr("enzymexla.parallel", b.getUnitAttr());
        // the yields are added below, carrying the reductions
        if (!forOp.getBody()->empty())
          forOp.getBody()->getTerminator()->erase();
        ivRepl[idx] = forOp.getInductionVar();
        acc.assign(forOp.getRegionIterArgs().begin(),
                   forOp.getRegionIterArgs().end());
        fors.push_back(forOp);
        b.setInsertionPointToStart(forOp.getBody());
      }

      Block *oldBody = par.getBody();
      Operation *oldYield = oldBody->getTerminator();
      SmallVector<Value> values;
      if (!stat.empty()) {
        SmallVector<AffineExpr> lbounds, ubounds;
        SmallVector<int32_t> lboundGroup, uboundGroup;
        SmallVector<int64_t> steps;
        for (unsigned idx : stat) {
          auto lm = par.getLowerBoundMap(idx);
          auto um = par.getUpperBoundMap(idx);
          lbounds.append(lm.getResults().begin(), lm.getResults().end());
          ubounds.append(um.getResults().begin(), um.getResults().end());
          lboundGroup.push_back(lm.getNumResults());
          uboundGroup.push_back(um.getNumResults());
          steps.push_back(par.getSteps()[idx]);
        }
        auto inner = affine::AffineParallelOp::create(
            b, loc, types, par.getReductions(),
            AffineMapAttr::get(
                AffineMap::get(par.getLowerBoundsMap().getNumDims(),
                               par.getLowerBoundsMap().getNumSymbols(), lbounds,
                               par.getContext())),
            b.getI32TensorAttr(lboundGroup),
            AffineMapAttr::get(
                AffineMap::get(par.getUpperBoundsMap().getNumDims(),
                               par.getUpperBoundsMap().getNumSymbols(), ubounds,
                               par.getContext())),
            b.getI32TensorAttr(uboundGroup), b.getI64ArrayAttr(steps),
            par.getOperands());
        inner->setDiscardableAttrs(par->getDiscardableAttrDictionary());
        Block *blk = new Block();
        for (auto [j, idx] : llvm::enumerate(stat))
          ivRepl[idx] = blk->addArgument(b.getIndexType(), loc);
        inner.getRegion().push_back(blk);
        for (unsigned i = 0; i < n; ++i)
          oldBody->getArgument(i).replaceAllUsesWith(ivRepl[i]);
        // the body, its yield included, is the inner loop's
        blk->getOperations().splice(blk->end(), oldBody->getOperations());
        values.assign(inner.getResults().begin(), inner.getResults().end());
      } else {
        for (unsigned i = 0; i < n; ++i)
          oldBody->getArgument(i).replaceAllUsesWith(ivRepl[i]);
        Block *target = b.getInsertionBlock();
        target->getOperations().splice(target->end(), oldBody->getOperations(),
                                       oldBody->begin(),
                                       std::prev(oldBody->end()));
        values.assign(oldYield->getOperands().begin(),
                      oldYield->getOperands().end());
        oldYield->erase();
      }
      b.setInsertionPointToEnd(fors.back().getBody());
      SmallVector<Value> next;
      for (auto [kind, a, v] : llvm::zip_equal(kinds, acc, values))
        next.push_back(arith::getReductionOp(kind, b, loc, a, v));
      affine::AffineYieldOp::create(b, loc, next);
      for (size_t k = fors.size() - 1; k > 0; --k) {
        b.setInsertionPointToEnd(fors[k - 1].getBody());
        affine::AffineYieldOp::create(b, loc, fors[k].getResults());
      }
      par.replaceAllUsesWith(fors.front().getResults());
      par.erase();
    }
  }

  // Residue of an integer/index value modulo m, when the defining arith
  // chain pins it down. Extension and truncation preserve residues for the
  // power-of-two moduli struct layouts produce.
  static std::optional<int64_t> staticResidue(Value v, int64_t m,
                                              unsigned depth = 0) {
    if (m == 1)
      return 0;
    if (depth > 16)
      return std::nullopt;
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst)))
      return ((cst.getSExtValue() % m) + m) % m;
    Operation *op = v.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
            arith::ExtUIOp>(op) ||
        (isa<arith::TruncIOp>(op) && llvm::isPowerOf2_64(m)))
      return staticResidue(op->getOperand(0), m, depth + 1);
    if (auto add = dyn_cast<arith::AddIOp>(op)) {
      auto a = staticResidue(add.getLhs(), m, depth + 1);
      auto b = staticResidue(add.getRhs(), m, depth + 1);
      if (a && b)
        return (*a + *b) % m;
      return std::nullopt;
    }
    if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      auto a = staticResidue(mul.getLhs(), m, depth + 1);
      auto b = staticResidue(mul.getRhs(), m, depth + 1);
      if (a && b)
        return (*a * *b) % m;
      if ((a && *a == 0) || (b && *b == 0))
        return 0;
      return std::nullopt;
    }
    if (auto shl = dyn_cast<arith::ShLIOp>(op)) {
      APInt sh;
      if (matchPattern(shl.getRhs(), m_ConstantInt(&sh)) &&
          sh.getZExtValue() < 63) {
        int64_t f = (int64_t(1) << sh.getZExtValue()) % m;
        if (f == 0)
          return 0;
        auto a = staticResidue(shl.getLhs(), m, depth + 1);
        if (a)
          return (*a * f) % m;
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  // Struct-element scratch (e.g. reduce-with-location value/index pairs)
  // cannot become a tensor whole. Every access reaches it through a flat
  // primitive view whose affine index resolves to a fixed byte offset within
  // the struct, so the array-of-structs splits into one primitive scratch
  // per field, with whole-struct integer moves split into their fields.
  static void splitStructScratch(Operation *root) {
    SmallVector<memref::AllocaOp> allocas;
    root->walk([&](memref::AllocaOp a) { allocas.push_back(a); });
    for (auto alloca : allocas) {
      auto MT = alloca.getType();
      if (!MT.hasStaticShape())
        continue;
      auto ST = dyn_cast<LLVM::LLVMStructType>(MT.getElementType());
      if (!ST)
        continue;
      DataLayout dl = DataLayout::closest(alloca);
      struct Field {
        uint64_t off, size;
        Type ty;
      };
      SmallVector<Field> fields;
      uint64_t byte = 0;
      bool ok = true;
      for (Type member : ST.getBody()) {
        if (!member.isIntOrFloat()) {
          ok = false;
          break;
        }
        if (!ST.isPacked())
          byte = llvm::alignTo(byte, dl.getTypeABIAlignment(member));
        fields.push_back({byte, dl.getTypeSize(member), member});
        byte += dl.getTypeSize(member);
      }
      if (!ok)
        continue;
      int64_t pairSize = dl.getTypeSize(ST);

      struct FieldAccess {
        Operation *op;
        unsigned field;
        AffineMap pairMap;
        bool bitcast;
      };
      struct WideAccess {
        Operation *op;
        SmallVector<unsigned> covered;
        uint64_t base;
        AffineMap pairMap;
      };
      struct DynAccess {
        Operation *op;
        unsigned field;
        int64_t q;
        bool bitcast;
      };
      SmallVector<FieldAccess> fieldAccesses;
      SmallVector<WideAccess> wideAccesses;
      SmallVector<DynAccess> dynAccesses;
      SmallVector<enzymexla::Pointer2MemrefOp> views;
      SmallVector<enzymexla::Memref2PointerOp> casts;

      auto classify = [&](Operation *op, Type elemTy, AffineMap map) -> bool {
        if (map.getNumResults() != 1)
          return false;
        int64_t s = dl.getTypeSize(elemTy);
        AffineExpr byteExpr = map.getResult(0) * s;
        AffineExpr rem = simplifyAffineExpr(
            byteExpr % pairSize, map.getNumDims(), map.getNumSymbols());
        auto remCst = dyn_cast<AffineConstantExpr>(rem);
        if (!remCst)
          return false;
        uint64_t off = remCst.getValue();
        AffineMap pairMap = AffineMap::get(
            map.getNumDims(), map.getNumSymbols(),
            simplifyAffineExpr(byteExpr.floorDiv(pairSize), map.getNumDims(),
                               map.getNumSymbols()));
        for (auto &&[i, f] : llvm::enumerate(fields))
          if (f.off == off && f.size == (uint64_t)s) {
            fieldAccesses.push_back({op, (unsigned)i, pairMap,
                                     /*bitcast=*/f.ty != elemTy});
            return true;
          }
        // A wider integer move covering whole fields splits into them.
        if (!isa<IntegerType>(elemTy))
          return false;
        SmallVector<unsigned> covered;
        for (auto &&[i, f] : llvm::enumerate(fields)) {
          if (f.off + f.size <= off || f.off >= off + s)
            continue;
          if (f.off < off || f.off + f.size > off + s ||
              !isa<IntegerType>(f.ty))
            return false;
          covered.push_back(i);
        }
        if (covered.empty())
          return false;
        wideAccesses.push_back({op, covered, off, pairMap});
        return true;
      };

      // The same classification for accesses whose index arrives through
      // plain arithmetic instead of an affine map: the field is fixed when
      // the index has a static residue modulo the per-struct element count.
      auto classifyDyn = [&](Operation *op, Type elemTy, Value idx) -> bool {
        int64_t s = dl.getTypeSize(elemTy);
        if (!s || pairSize % s)
          return false;
        int64_t q = pairSize / s;
        auto r = staticResidue(idx, q);
        if (!r)
          return false;
        uint64_t off = (uint64_t)*r * s;
        for (auto &&[i, f] : llvm::enumerate(fields))
          if (f.off == off && f.size == (uint64_t)s) {
            dynAccesses.push_back({op, (unsigned)i, q,
                                   /*bitcast=*/f.ty != elemTy});
            return true;
          }
        return false;
      };

      SmallVector<Operation *> spaceCasts;
      llvm::MapVector<Operation *, Value> pairGeps;
      llvm::SetVector<Operation *> pairCopies;
      DenseSet<Value> basePtrs;
      bool viewedOnly = true;
      for (Operation *user : alloca->getUsers()) {
        auto m2p = dyn_cast<enzymexla::Memref2PointerOp>(user);
        if (!m2p) {
          viewedOnly = false;
          break;
        }
        casts.push_back(m2p);
        basePtrs.insert(m2p.getResult());
        SmallVector<Operation *> viewUsers(m2p->getUsers());
        for (unsigned vi = 0; vi < viewUsers.size() && viewedOnly; ++vi) {
          Operation *viewUser = viewUsers[vi];
          if (isa<LLVM::AddrSpaceCastOp>(viewUser)) {
            spaceCasts.push_back(viewUser);
            basePtrs.insert(viewUser->getResult(0));
            viewUsers.append(viewUser->getUsers().begin(),
                             viewUser->getUsers().end());
            continue;
          }
          // A copy of pair zero addresses the scratch base directly.
          if (auto mc = dyn_cast<LLVM::MemcpyOp>(viewUser)) {
            APInt len;
            if (mc.getIsVolatile() ||
                !matchPattern(mc.getLen(), m_ConstantInt(&len)) ||
                len.getSExtValue() != pairSize) {
              viewedOnly = false;
              break;
            }
            pairCopies.insert(mc);
            continue;
          }
          // A whole-struct move arrives as a fixed-size memcpy between
          // struct-strided geps into the scratch: split it per field.
          if (auto gep = dyn_cast<LLVM::GEPOp>(viewUser)) {
            auto idxs = gep.getIndices();
            if (idxs.size() != 1 ||
                (int64_t)dl.getTypeSize(gep.getElemType()) != pairSize) {
              viewedOnly = false;
              break;
            }
            // The copy may address the gep through an address-space cast
            // (canonicalize-parallel sinks the shared-to-generic cast below
            // the gep); the cast stands for the gep's pair index.
            bool copiesOnly = true;
            SmallVector<Operation *> gepUsers(gep->getUsers());
            SmallVector<Operation *> gepCasts;
            for (unsigned ui = 0; ui < gepUsers.size(); ++ui) {
              Operation *gu = gepUsers[ui];
              if (isa<LLVM::AddrSpaceCastOp>(gu)) {
                gepCasts.push_back(gu);
                gepUsers.append(gu->getUsers().begin(), gu->getUsers().end());
                continue;
              }
              auto mc = dyn_cast<LLVM::MemcpyOp>(gu);
              APInt len;
              if (!mc || mc.getIsVolatile() ||
                  !matchPattern(mc.getLen(), m_ConstantInt(&len)) ||
                  len.getSExtValue() != pairSize) {
                copiesOnly = false;
                break;
              }
              pairCopies.insert(mc);
            }
            if (!copiesOnly) {
              viewedOnly = false;
              break;
            }
            Value gepIdx;
            if (!gep.getDynamicIndices().empty()) {
              gepIdx = gep.getDynamicIndices()[0];
            } else {
              OpBuilder gb(gep);
              gepIdx = arith::ConstantIndexOp::create(
                  gb, gep.getLoc(), cast<IntegerAttr>(idxs[0]).getInt());
            }
            pairGeps.insert({gep, gepIdx});
            for (Operation *sc : gepCasts)
              pairGeps.insert({sc, gepIdx});
            continue;
          }
          auto p2m = dyn_cast<enzymexla::Pointer2MemrefOp>(viewUser);
          if (!p2m || p2m.getType().getRank() != 1 ||
              !p2m.getType().getElementType().isIntOrFloat()) {
            viewedOnly = false;
            break;
          }
          for (Operation *access : p2m->getUsers()) {
            if (auto ld = dyn_cast<affine::AffineLoadOp>(access)) {
              if (classify(ld, ld.getType(), ld.getMap()))
                continue;
            } else if (auto st = dyn_cast<affine::AffineStoreOp>(access)) {
              if (st.getValueToStore() != p2m.getResult() &&
                  classify(st, st.getValueToStore().getType(), st.getMap()))
                continue;
            } else if (auto mld = dyn_cast<memref::LoadOp>(access)) {
              if (mld.getIndices().size() == 1 &&
                  classifyDyn(mld, mld.getType(), mld.getIndices()[0]))
                continue;
            } else if (auto mst = dyn_cast<memref::StoreOp>(access)) {
              if (mst.getMemRef() == p2m.getResult() &&
                  mst.getValueToStore() != p2m.getResult() &&
                  mst.getIndices().size() == 1 &&
                  classifyDyn(mst, mst.getValueToStore().getType(),
                              mst.getIndices()[0]))
                continue;
            }
            viewedOnly = false;
            break;
          }
          if (!viewedOnly)
            break;
          views.push_back(p2m);
        }
        if (!viewedOnly)
          break;
      }
      // Every pair copy must connect two classified geps or scratch bases.
      auto copyEnd = [&](Value p) {
        return basePtrs.contains(p) ||
               (p.getDefiningOp() && pairGeps.count(p.getDefiningOp()));
      };
      for (Operation *mc : pairCopies) {
        auto cp = cast<LLVM::MemcpyOp>(mc);
        if (!copyEnd(cp.getDst()) || !copyEnd(cp.getSrc()))
          viewedOnly = false;
      }
      if (!viewedOnly || (fieldAccesses.empty() && wideAccesses.empty()))
        continue;

      OpBuilder b(alloca);
      SmallVector<Value> fieldBufs;
      for (auto &f : fields)
        fieldBufs.push_back(memref::AllocaOp::create(
            b, alloca.getLoc(), MemRefType::get({MT.getNumElements()}, f.ty)));

      for (auto &fa : fieldAccesses) {
        if (auto ld = dyn_cast<affine::AffineLoadOp>(fa.op)) {
          OpBuilder ab(ld);
          Value newLd =
              affine::AffineLoadOp::create(ab, ld.getLoc(), fieldBufs[fa.field],
                                           fa.pairMap, ld.getMapOperands());
          if (fa.bitcast)
            newLd =
                arith::BitcastOp::create(ab, ld.getLoc(), ld.getType(), newLd);
          ld.getResult().replaceAllUsesWith(newLd);
          ld.erase();
        } else {
          auto st = cast<affine::AffineStoreOp>(fa.op);
          OpBuilder ab(st);
          Value val = st.getValueToStore();
          if (fa.bitcast)
            val = arith::BitcastOp::create(ab, st.getLoc(), fields[fa.field].ty,
                                           val);
          affine::AffineStoreOp::create(ab, st.getLoc(), val,
                                        fieldBufs[fa.field], fa.pairMap,
                                        st.getMapOperands());
          st.erase();
        }
      }
      for (auto &wa : wideAccesses) {
        if (auto ld = dyn_cast<affine::AffineLoadOp>(wa.op)) {
          OpBuilder ab(ld);
          Location loc = ld.getLoc();
          Type wideTy = ld.getType();
          Value acc = arith::ConstantOp::create(ab, loc, wideTy,
                                                ab.getIntegerAttr(wideTy, 0));
          for (unsigned i : wa.covered) {
            Value v = affine::AffineLoadOp::create(
                ab, loc, fieldBufs[i], wa.pairMap, ld.getMapOperands());
            Value z = arith::ExtUIOp::create(ab, loc, wideTy, v);
            uint64_t sh = (fields[i].off - wa.base) * 8;
            if (sh) {
              Value shv = arith::ConstantOp::create(
                  ab, loc, wideTy, ab.getIntegerAttr(wideTy, sh));
              z = arith::ShLIOp::create(ab, loc, z, shv);
            }
            acc = arith::OrIOp::create(ab, loc, acc, z);
          }
          ld.getResult().replaceAllUsesWith(acc);
          ld.erase();
        } else {
          auto st = cast<affine::AffineStoreOp>(wa.op);
          OpBuilder ab(st);
          Location loc = st.getLoc();
          Value val = st.getValueToStore();
          Type wideTy = val.getType();
          for (unsigned i : wa.covered) {
            Value part = val;
            uint64_t sh = (fields[i].off - wa.base) * 8;
            if (sh) {
              Value shv = arith::ConstantOp::create(
                  ab, loc, wideTy, ab.getIntegerAttr(wideTy, sh));
              part = arith::ShRUIOp::create(ab, loc, part, shv);
            }
            part = arith::TruncIOp::create(ab, loc, fields[i].ty, part);
            affine::AffineStoreOp::create(ab, loc, part, fieldBufs[i],
                                          wa.pairMap, st.getMapOperands());
          }
          st.erase();
        }
      }
      for (auto &da : dynAccesses) {
        OpBuilder ab(da.op);
        Location loc = da.op->getLoc();
        Value idx = isa<memref::LoadOp>(da.op)
                        ? cast<memref::LoadOp>(da.op).getIndices()[0]
                        : cast<memref::StoreOp>(da.op).getIndices()[0];
        Value pairIdx = idx;
        if (da.q != 1) {
          Value qc = arith::ConstantIndexOp::create(ab, loc, da.q);
          pairIdx = arith::DivUIOp::create(ab, loc, idx, qc);
        }
        if (auto mld = dyn_cast<memref::LoadOp>(da.op)) {
          Value newLd = memref::LoadOp::create(ab, loc, fieldBufs[da.field],
                                               ValueRange{pairIdx});
          if (da.bitcast)
            newLd = arith::BitcastOp::create(ab, loc, mld.getType(), newLd);
          mld.getResult().replaceAllUsesWith(newLd);
          mld.erase();
        } else {
          auto mst = cast<memref::StoreOp>(da.op);
          Value val = mst.getValueToStore();
          if (da.bitcast)
            val = arith::BitcastOp::create(ab, loc, fields[da.field].ty, val);
          memref::StoreOp::create(ab, loc, val, fieldBufs[da.field],
                                  ValueRange{pairIdx});
          mst.erase();
        }
      }
      for (Operation *mc : pairCopies) {
        auto cp = cast<LLVM::MemcpyOp>(mc);
        OpBuilder ab(cp);
        Location loc = cp.getLoc();
        // Constant pair indices stay affine so the accesses raise directly.
        auto toIdx = [&](Value p) -> std::pair<Value, std::optional<int64_t>> {
          if (basePtrs.contains(p))
            return {Value(), 0};
          Value v = pairGeps.find(p.getDefiningOp())->second;
          APInt c;
          if (matchPattern(v, m_ConstantInt(&c)))
            return {Value(), c.getSExtValue()};
          if (!isa<IndexType>(v.getType()))
            v = arith::IndexCastUIOp::create(ab, loc, ab.getIndexType(), v);
          return {v, std::nullopt};
        };
        auto [dstIdx, dstC] = toIdx(cp.getDst());
        auto [srcIdx, srcC] = toIdx(cp.getSrc());
        for (auto &&[i, f] : llvm::enumerate(fields)) {
          Value v;
          if (srcC)
            v = affine::AffineLoadOp::create(
                ab, loc, fieldBufs[i],
                AffineMap::getConstantMap(*srcC, ab.getContext()),
                ValueRange());
          else
            v = memref::LoadOp::create(ab, loc, fieldBufs[i],
                                       ValueRange{srcIdx});
          if (dstC)
            affine::AffineStoreOp::create(
                ab, loc, v, fieldBufs[i],
                AffineMap::getConstantMap(*dstC, ab.getContext()),
                ValueRange());
          else
            memref::StoreOp::create(ab, loc, v, fieldBufs[i],
                                    ValueRange{dstIdx});
        }
        cp.erase();
      }
      // Casts of a gep were recorded after it: erase users first.
      for (auto &g : llvm::reverse(pairGeps))
        g.first->erase();
      for (auto p2m : views)
        p2m.erase();
      for (Operation *sc : llvm::reverse(spaceCasts))
        sc->erase();
      for (auto m2p : casts)
        m2p.erase();
      alloca.erase();
    }
  }

  void runOnOperation() override {
    ParallelContext::Options options{
        enable_lockstep_for,  dump_failed_lockstep, prefer_while_raising,
        strip_llvm_debuginfo, unroll_budget,        raise_tridiagonal_solve};
    std::vector<func::FuncOp> funcs;

    auto context = getOperation()->getContext();

    if (enable_lockstep_for) {

      RewritePatternSet patterns(context);
      patterns.add<PushReductionsDown>(context);
      GreedyRewriteConfig config;
      config.enableFolding();
      // The canonicalizer's default: no identical-block merging. Merging adds
      // successor operands for the values the blocks differed in, and e.g.
      // llvm.invoke cannot carry an index-typed successor operand.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                       config))) {
        signalPassFailure();
      }
    }

    auto op = getOperation();

    op->walk([&](func::FuncOp func) {
      auto FT = dyn_cast<FunctionType>(func.getFunctionType());

      // Identify raised kernels which takes in memrefs instead of tensors
      if (FT &&
          llvm::all_of(FT.getInputs(),
                       [](Type argTy) { return isa<MemRefType>(argTy); }) &&
          FT.getNumResults() == 0 && FT.getNumInputs() != 0) {
        funcs.push_back(func);
      }
    });

    // Peeling rewrites loops, so it stays scoped to the regions this pass
    // actually raises.
    for (auto func : funcs) {
      stripAccessMemorySpaceCasts(func);
      splitStructScratch(func);
      boundLoopAxes(func, enable_lockstep_for);
      peelDynamicParallelDims(func);
    }

    SymbolTableCollection symbolTable;
    SymbolUserMap userMap(symbolTable, op);

    bool anyRaised = false;
    while (!funcs.empty()) {
      auto kernelFunc = funcs.back();
      ArrayRef<Operation *> users = userMap.getUsers(kernelFunc);
      bool raised = tryRaisingToStableHLO(kernelFunc, users, options);
      anyRaised |= raised;
      if (!raised && err_if_not_fully_raised) {
        llvm::errs() << "failed to raise func: " << *kernelFunc << "\n";
        signalPassFailure();
      }
      funcs.pop_back();
    }
    std::vector<enzymexla::GPUWrapperOp> gwrap;
    op->walk([&](enzymexla::GPUWrapperOp g) { gwrap.push_back(g); });
    for (auto g : gwrap) {
      stripAccessMemorySpaceCasts(g);
      splitStructScratch(g);
      hoistWrapperInvariantPointerCompares(g);
      boundLoopAxes(g, enable_lockstep_for);
      peelDynamicParallelDims(g);
    }
    size_t raised_count = 0;
    for (auto g : gwrap) {
      auto modOp = g->getParentOfType<ModuleOp>();
      Block *body = &g->getRegion(0).front();
      Block *newBlock = new Block();

      IRMapping mapping;
      llvm::DenseMap<Value, affine::AffineValueMap> maps;
      mapping.map(body, newBlock);

      SetVector<Value> operands;
      // The host scalar each buffered device scalar was copied from, and the
      // buffer's dealloc: a specialized scalar is passed as the host value
      // and needs no buffer.
      DenseMap<Value, Value> hostScalarOf;
      DenseMap<Value, Operation *> deallocOf;
      {
        SetVector<Value> operands0;
        getUsedValuesDefinedAbove(g->getRegion(0), operands0);

        DenseMap<Value, Value> buffered;
        SmallVector<Operation *> loads;

        for (auto arg : operands0) {

          Attribute attr;

          // Only splat what a tensor can hold; a pointer constant (null, a
          // global's address) falls through to the pointer handling and, if
          // unhandled there, to the unraised-operand report.
          if (isa<IntegerType, FloatType, IndexType>(arg.getType()) &&
              matchPattern(arg, m_Constant(&attr))) {
            affine::AffineValueMap accessMap(AffineMap::get(arg.getContext()),
                                             {});

            auto isIndex = isa<IndexType>(arg.getType());
            auto ET = isIndex ? IntegerType::get(arg.getContext(), 64)
                              : arg.getType();
            auto unrankedTensorType = RankedTensorType::get({}, ET);
            OpBuilder builder(arg.getContext());
            builder.setInsertionPointToEnd(newBlock);
            Value newVal;
            if (arg.getDefiningOp<ub::PoisonOp>() ||
                arg.getDefiningOp<LLVM::UndefOp>() ||
                arg.getDefiningOp<LLVM::PoisonOp>() ||
                arg.getDefiningOp<LLVM::ZeroOp>()) {
              // A poison scalar reads as zero, as a rank-0 tensor like every
              // other raised scalar so loop carrying can broadcast it.
              auto newConst = stablehlo::ConstantOp::create(
                  builder,
                  rewriteLocation(arg.getLoc(), options.strip_llvm_debuginfo),
                  unrankedTensorType,
                  SplatElementsAttr::get(unrankedTensorType,
                                         builder.getZeroAttr(ET)));
              newVal = newConst.getResult();
            } else {
              auto newConst = stablehlo::ConstantOp::create(
                  builder,
                  rewriteLocation(arg.getLoc(), options.strip_llvm_debuginfo),
                  unrankedTensorType,
                  SplatElementsAttr::get(
                      unrankedTensorType,
                      ArrayRef<Attribute>(
                          isIndex ? IntegerAttr::get(
                                        ET, cast<IntegerAttr>(attr).getValue())
                                  : attr)));
              newVal = newConst.getResult();
            }
            mapping.map(arg, newVal);
            maps[newVal] = accessMap;
            continue;
          }

          if (auto ic = arg.getDefiningOp<arith::IndexCastOp>()) {
            if (arg.getType().isIndex()) {
              OpBuilder b(g);
              b.setInsertionPointToStart(body);
              auto cl = b.clone(*ic);

              auto found = buffered.find(ic.getOperand());
              if (found != buffered.end()) {
                cast<arith::IndexCastOp>(cl).setOperand(found->second);
              }

              arg.replaceUsesWithIf(
                  cl->getResult(0), [&](OpOperand &opOperand) {
                    return g->isProperAncestor(opOperand.getOwner());
                  });
              arg = ic.getOperand();

              llvm::errs() << " unfolded cast to index new arg: " << arg
                           << ", old arg: " << ic << "\n";
            }
          }

          // A view of a constant global (a lookup table promoted to rodata)
          // is no buffer the kernel could receive: move its address chain
          // into the region, where it raises as a constant tensor. The view
          // is taken either outside the region (a memref operand) or inside
          // it (a pointer operand).
          if (moveConstantGlobalViewIntoRegion(arg, g, body))
            continue;

          if (isa<LLVM::LLVMPointerType>(arg.getType())) {
            OpBuilder b(g);
            b.setInsertionPoint(g);
            bool legal = true;
            MemRefType T = nullptr;
            for (auto &U : arg.getUses()) {
              if (g->isProperAncestor(U.getOwner())) {
                auto p2m = dyn_cast<enzymexla::Pointer2MemrefOp>(U.getOwner());
                if (!p2m) {
                  legal = false;
                  llvm::errs()
                      << " non pointermemref user of pointer arg in kernel: "
                      << *U.getOwner() << "\n";
                  break;
                }
                if (!T) {
                  T = p2m.getType();
                } else {
                  if (T != p2m.getType()) {
                    if (T.getElementType().isInteger(8)) {
                      T = p2m.getType();
                      continue;
                    }
                    if (p2m.getType().getElementType().isInteger(8)) {
                      continue;
                    }
                    legal = false;
                    llvm::errs() << " inconsistent pointer2memref type " << T
                                 << " and " << p2m << " \n";
                    break;
                  }
                }
              }
            }

            if (legal) {
              auto cl = enzymexla::Pointer2MemrefOp::create(
                  b,
                  rewriteLocation(arg.getLoc(), options.strip_llvm_debuginfo),
                  T, arg);
              for (auto U : llvm::make_early_inc_range(arg.getUsers())) {
                if (!g->isProperAncestor(U))
                  continue;
                if (U == cl)
                  continue;
                if (U->getResult(0).getType() == T) {
                  U->replaceAllUsesWith(cl);
                  U->erase();
                } else {
                  OpBuilder B(U);
                  U->setOperand(
                      0, enzymexla::Memref2PointerOp::create(
                             B,
                             rewriteLocation(arg.getLoc(),
                                             options.strip_llvm_debuginfo),
                             arg.getType(), cl));
                }
              }
              operands.insert(cl);
              continue;
            }
          }

          if (buffered.find(arg) != buffered.end()) {
            continue;
          }

          if (isa<IntegerType, FloatType, IndexType>(arg.getType())) {
            OpBuilder b(g);
            b.setInsertionPoint(g);
            auto isIndex = isa<IndexType>(arg.getType());
            auto ET = isIndex ? b.getI64Type() : arg.getType();

            auto MT0 = MemRefType::get({}, ET, MemRefLayoutAttrInterface{},
                                       b.getI64IntegerAttr(0));
            auto MT = MemRefType::get({}, ET, MemRefLayoutAttrInterface{},
                                      b.getI64IntegerAttr(1));

            auto res =
                gpu::AllocOp::create(
                    b,
                    rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                    MT, (mlir::Type) nullptr, ValueRange(), ValueRange(),
                    ValueRange())
                    ->getResult(0);

            Block *allocaBlock = enzyme::getAllocaBlock(g);
            assert(allocaBlock &&
                   "GPUWrapperOp must be inside an allocation scope");
            Value res0;
            {
              OpBuilder::InsertionGuard guard(b);
              b.setInsertionPointToStart(allocaBlock);
              res0 = memref::AllocaOp::create(
                  b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                  MT0);
            }

            Value storeVal = arg;
            if (isIndex) {
              storeVal = arith::IndexCastOp::create(
                  b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                  b.getI64Type(), arg);
            }

            affine::AffineStoreOp::create(
                b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                storeVal, res0, b.getMultiDimIdentityMap(0), ValueRange());
            // The memcpy size is in bytes: a count of one only copies the
            // low byte of the scalar.
            int64_t elemBytes = (cast<MemRefType>(res0.getType())
                                     .getElementType()
                                     .getIntOrFloatBitWidth() +
                                 7) /
                                8;
            auto csz = arith::ConstantIndexOp::create(
                b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                elemBytes);
            enzymexla::MemcpyOp::create(
                b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                (mlir::Type) nullptr, ValueRange(), res, res0, csz);
            b.setInsertionPointToStart(body);
            auto ld = affine::AffineLoadOp::create(
                b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                res, b.getMultiDimIdentityMap(0), ValueRange());
            loads.push_back(ld);
            Value ldVal = ld;
            if (isIndex) {
              ldVal = arith::IndexCastOp::create(
                  b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                  b.getIndexType(), ld);

              llvm::SmallSetVector<Operation *, 4> opsToReplace;
              for (OpOperand &use : llvm::make_early_inc_range(arg.getUses())) {
                if (!g->isProperAncestor(use.getOwner())) {
                  continue;
                }
                auto op = use.getOwner();
                if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
                  opsToReplace.insert(op);
                  continue;
                }
                if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
                  bool isIndexUse = false;
                  for (auto idx : storeOp.getIndices()) {
                    if (idx == arg) {
                      isIndexUse = true;
                      break;
                    }
                  }
                  if (isIndexUse) {
                    opsToReplace.insert(op);
                    continue;
                  }
                }
                use.set(ldVal);
              }

              for (auto op : opsToReplace) {
                if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
                  OpBuilder B(loadOp);
                  SmallVector<Value> indices;
                  for (auto idx : loadOp.getIndices()) {
                    if (idx == arg) {
                      indices.push_back(ldVal);
                    } else {
                      indices.push_back(idx);
                    }
                  }
                  auto maybeExpanded = mlir::affine::expandAffineMap(
                      B, loadOp.getLoc(), loadOp.getAffineMap(), indices);
                  assert(maybeExpanded.has_value() &&
                         "failed to expand affine map");
                  auto newLoad = memref::LoadOp::create(
                      B, loadOp.getLoc(), loadOp.getMemref(), *maybeExpanded,
                      /*nontemporal=*/false, loadOp.getMaybeAlign());
                  loadOp.replaceAllUsesWith(newLoad.getResult());
                  loadOp.erase();
                } else {
                  auto storeOp = cast<affine::AffineStoreOp>(op);

                  OpBuilder B(storeOp);
                  SmallVector<Value> indices;
                  for (auto idx : storeOp.getIndices()) {
                    if (idx == arg) {
                      indices.push_back(ldVal);
                    } else {
                      indices.push_back(idx);
                    }
                  }
                  auto maybeExpanded = mlir::affine::expandAffineMap(
                      B, storeOp.getLoc(), storeOp.getAffineMap(), indices);
                  assert(maybeExpanded.has_value() &&
                         "failed to expand affine map");
                  memref::StoreOp::create(
                      B, storeOp.getLoc(), storeOp.getValueToStore(),
                      storeOp.getMemref(), *maybeExpanded,
                      /*nontemporal=*/false, storeOp.getMaybeAlign());
                  storeOp.erase();
                }
              }
            } else {
              arg.replaceUsesWithIf(ld, [&](OpOperand &opOperand) {
                return g->isProperAncestor(opOperand.getOwner());
              });
            }

            b.setInsertionPointAfter(g);
            deallocOf[res] = gpu::DeallocOp::create(
                b, rewriteLocation(g.getLoc(), options.strip_llvm_debuginfo),
                (mlir::Type) nullptr, ValueRange(), res);
            hostScalarOf[res] = storeVal;
            buffered[arg] = ld;
            operands.insert(res);
            continue;
          }

          if (isa<MemRefType>(arg.getType())) {
            operands.insert(arg);
            continue;
          }

          operands.insert(arg);
        }

        for (auto ld : loads) {
          if (ld != &body->front()) {
            ld->moveBefore(&body->front());
          }
        }
      }

      SmallVector<Type> tensorTypes;
      bool failed = false;
      for (auto arg : operands) {
        auto MT = dyn_cast<MemRefType>(arg.getType());
        if (!MT) {
          failed = true;
          if (err_if_not_fully_raised) {
            llvm::errs() << "failed to raise operand: " << arg << "\n"
                         << " within " << g << "\n";
            signalPassFailure();
          }
          break;
        }
        auto TT = RankedTensorType::get(MT.getShape(), MT.getElementType());
        auto newArg = newBlock->addArgument(
            TT, rewriteLocation(arg.getLoc(), options.strip_llvm_debuginfo));
        mapping.map(arg, newArg);
        tensorTypes.push_back(TT);
      }
      if (failed) {
        delete newBlock;
        continue;
      }

      auto newFuncType =
          FunctionType::get(g->getContext(), tensorTypes, tensorTypes);

      std::string name = "rxla$raised_" + std::to_string(raised_count);
      raised_count++;

      auto newFunc = func::FuncOp::create(
          rewriteLocation(g->getLoc(), options.strip_llvm_debuginfo), name,
          newFuncType);
      newFunc.setVisibility(mlir::SymbolTable::Visibility::Private);
      newFunc.getBody().push_back(newBlock);

      OpBuilder builder(newBlock, newBlock->end());

      bool anyFailed = false;

      ParallelContext emptyPc = ParallelContext::getEmpty(options);
      for (auto &it : body->without_terminator()) {
        anyFailed =
            tryRaisingOpToStableHLO(&it, mapping, builder, maps, emptyPc)
                .failed();
        if (anyFailed) {
          if (err_if_not_fully_raised) {
            llvm::errs() << "failed to raise operation: " << *&it << "\n"
                         << " within " << g << "\n";
            signalPassFailure();
          }
          break;
        }
      }

      if (anyFailed) {
        newFunc->erase();
        continue;
      }

      // A scalar integer argument a while loop's exit test reads (`e < NE`)
      // is a trip count. The runtime specializes an executable over such
      // scalars (one per distinct value, `num_specialized` trailing inputs),
      // which makes the loop's trip count a constant to every pass after it.
      // Only an argument the kernel does not write qualifies: a specialized
      // scalar is not returned.
      SmallVector<unsigned> specialized;
      // the arguments the two walks below ask to specialize
      DenseSet<Value> wanted;
      if (specialize_loop_bounds) {
        // An exit test `compare(%iv, %bound)` of a loop's own argument
        // against a value from outside the loop, where the bound is a
        // function argument, or a scalar elementwise expression of function
        // arguments (`min(NE, chunk)`, widening converts): each argument it
        // reads is specialized, and the expression folds to a constant after
        // them.
        DenseSet<Value> &bounds = wanted;
        newFunc.walk([&](stablehlo::WhileOp whileOp) {
          auto ret = cast<stablehlo::ReturnOp>(
              whileOp.getCond().front().getTerminator());
          auto cmp = ret.getOperand(0).getDefiningOp<stablehlo::CompareOp>();
          if (!cmp)
            return;
          Value bound;
          for (auto [side, other] : {std::pair(cmp.getLhs(), cmp.getRhs()),
                                     std::pair(cmp.getRhs(), cmp.getLhs())}) {
            auto BA = dyn_cast<BlockArgument>(side);
            if (BA && BA.getOwner() == &whileOp.getCond().front() &&
                !whileOp->isProperAncestor(
                    other.getParentBlock()->getParentOp()))
              bound = other;
          }
          if (!bound)
            return;
          SmallVector<Value> work{bound};
          while (!work.empty()) {
            Value v = work.pop_back_val();
            if (auto BA = dyn_cast<BlockArgument>(v)) {
              if (BA.getOwner() == newBlock)
                bounds.insert(v);
              continue;
            }
            Operation *def = v.getDefiningOp();
            if (def && def->hasTrait<OpTrait::Elementwise>() &&
                llvm::all_of(def->getOperands(), [](Value o) {
                  auto t = dyn_cast<RankedTensorType>(o.getType());
                  return t && t.getRank() == 0;
                }))
              work.append(def->operand_begin(), def->operand_end());
          }
        });
      }
      // A scalar argument an access index reads (`e * ND + d`) is a stride.
      // Specialized, the index folds to a constant: a gather of constant
      // indices becomes a slice, and a pass after this can tell which
      // elements each iteration of a loop touches, where `row * ND + col`
      // with ND a runtime value is decidable only with a bound on ND, which
      // nothing carries. Every scalar reached from an index qualifies, so a
      // scalar that differs from call to call costs an executable per value;
      // this is opt-in for that reason.
      if (specialize_index_strides) {
        newFunc.walk([&](Operation *op) {
          SmallVector<Value> work;
          if (auto sc = dyn_cast<stablehlo::ScatterOp>(op))
            work.push_back(sc.getScatterIndices());
          else if (auto g = dyn_cast<stablehlo::GatherOp>(op))
            work.push_back(g.getStartIndices());
          else if (auto ds = dyn_cast<stablehlo::DynamicSliceOp>(op))
            work.append(ds.getStartIndices().begin(),
                        ds.getStartIndices().end());
          else if (auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op))
            work.append(dus.getStartIndices().begin(),
                        dus.getStartIndices().end());
          else
            return;
          DenseSet<Value> seen;
          while (!work.empty()) {
            Value v = work.pop_back_val();
            if (!seen.insert(v).second)
              continue;
            if (auto BA = dyn_cast<BlockArgument>(v)) {
              // a scalar argument of the kernel; a loop's own argument is
              // the induction variable, and a buffer is not a stride
              auto TT = dyn_cast<RankedTensorType>(BA.getType());
              if (BA.getOwner() == newBlock && TT && TT.getRank() == 0)
                wanted.insert(v);
              continue;
            }
            Operation *def = v.getDefiningOp();
            if (!def || def->getNumRegions() != 0 ||
                isa<stablehlo::ConstantOp, stablehlo::IotaOp>(def))
              continue;
            work.append(def->operand_begin(), def->operand_end());
          }
        });
      }
      // Every scalar integer argument (a length, a flag): the host passes it
      // by value, and specialized it never reaches the device as a buffer
      // of its own -- an allocation, a copy and a free each launch. A scalar
      // that differs from call to call costs an executable per value.
      if (specialize_int_scalars)
        for (BlockArgument arg : newBlock->getArguments()) {
          auto TT = dyn_cast<RankedTensorType>(arg.getType());
          if (TT && TT.getRank() == 0 && TT.getElementType().isInteger())
            wanted.insert(arg);
        }
      if (!wanted.empty()) {
        for (auto [i, arg] : llvm::enumerate(operands)) {
          Value newArg = newBlock->getArgument(i);
          auto TT = cast<RankedTensorType>(newArg.getType());
          if (!wanted.contains(newArg) || TT.getRank() != 0 ||
              !TT.getElementType().isInteger() || !hostScalarOf.count(arg))
            continue;
          bool readOnly = true;
          for (Operation *user : arg.getUsers())
            if (g->isAncestor(user) &&
                !isa<affine::AffineLoadOp, memref::LoadOp>(user))
              readOnly = false;
          if (readOnly)
            specialized.push_back(i);
        }
      }

      SmallVector<Value> wrapperOperands;
      SmallVector<Value> results;
      for (auto [i, arg] : llvm::enumerate(operands)) {
        if (llvm::is_contained(specialized, i))
          continue;
        wrapperOperands.push_back(arg);
        results.push_back(mapping.lookup(arg));
      }
      if (!specialized.empty()) {
        // The specialized scalars move to the end of the argument list.
        SmallVector<Type> newTypes;
        for (auto [i, arg] : llvm::enumerate(operands))
          if (!llvm::is_contained(specialized, i))
            newTypes.push_back(newBlock->getArgument(i).getType());
        for (unsigned i : specialized) {
          Value old = newBlock->getArgument(i);
          Value moved = newBlock->addArgument(old.getType(), old.getLoc());
          old.replaceAllUsesWith(moved);
          newTypes.push_back(old.getType());
          wrapperOperands.push_back(hostScalarOf.lookup(operands[i]));
        }
        llvm::BitVector erase(newBlock->getNumArguments());
        for (unsigned i : specialized)
          erase.set(i);
        newBlock->eraseArguments(erase);
        SmallVector<Type> resultTypes;
        for (Value r : results)
          resultTypes.push_back(r.getType());
        newFunc.setType(
            FunctionType::get(g->getContext(), newTypes, resultTypes));
      }

      func::ReturnOp::create(
          builder, rewriteLocation(g->getLoc(), options.strip_llvm_debuginfo),
          results);
      modOp.getBody()->push_back(newFunc);
      SymbolTable::setSymbolVisibility(newFunc,
                                       SymbolTable::Visibility::Private);

      {
        OpBuilder builder(g);
        auto wrapper = enzymexla::XLAWrapperOp::create(
            builder, g->getLoc(), SymbolRefAttr::get(newFunc), wrapperOperands,
            nullptr, nullptr);
        if (!specialized.empty())
          wrapper.setNumSpecialized(specialized.size());
        // The device buffers the specialized scalars were copied into have
        // no reader left once the wrapper region goes.
        for (unsigned i : specialized) {
          Value res = operands[i];
          deallocOf.lookup(res)->erase();
          for (Operation *user : llvm::make_early_inc_range(res.getUsers()))
            if (!g->isAncestor(user))
              user->erase();
        }
        if (g->getNumResults() > 0) {
          Value zero = arith::ConstantIndexOp::create(builder, g->getLoc(), 0);
          g->getResult(0).replaceAllUsesWith(zero);
        }
        g->erase();
        for (unsigned i : specialized)
          if (operands[i].use_empty())
            operands[i].getDefiningOp()->erase();
        anyRaised = true;
      }
    }

    if (!anyRaised) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace
