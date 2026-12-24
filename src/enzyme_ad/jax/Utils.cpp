//===- PolygeistOps.cpp - BFV dialect ops ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Utils.h"

#include "Interfaces/AutoDiffTypeInterface.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include <functional>

#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/mlir_hlo/utils/unregistered_attributes.h"

#include <cassert>
#include <cmath>
#include <iterator>
#include <limits>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Value.h>
#include <numeric>
#include <optional>
#include <set>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::arith;

namespace mlir {
namespace enzyme {

/// Returns true if `value` is a block argument owned by a non-entry block of a
/// `FunctionOpInterface` operation.
static bool isNonEntryFunctionBlockArg(Value value) {
  auto blockArg = dyn_cast<BlockArgument>(value);
  if (!blockArg)
    return false;
  Block *owner = blockArg.getOwner();
  return isa_and_present<FunctionOpInterface>(owner->getParentOp()) &&
         !owner->isEntryBlock();
}

/// Returns the `sdy.sharding` attached to `value`, or null when absent or when
/// `sdy::getShardableValue` resolves to a non-entry `FunctionOpInterface` block
/// argument. Shardy's `sdy::getSharding` forwards any `FunctionOpInterface`
/// block argument directly to `getArgAttrOfType` without an entry-block check.
static sdy::TensorShardingAttr getSdySharding(Value value) {
  Value shardable = sdy::getShardableValue(value);
  if (!shardable || isNonEntryFunctionBlockArg(shardable))
    return sdy::TensorShardingAttr();
  return sdy::getSharding(value);
}

/// Returns the single-value `mhlo.sharding` attribute attached to `value`, a
/// null `Attribute` if none is attached, or `std::nullopt` when `value` is
/// produced by a multi-result operation carrying `mhlo.sharding` (whose tuple
/// sharding is not unpacked here).
static std::optional<Attribute> getMhloSharding(Value value) {
  if (Operation *definingOp = value.getDefiningOp()) {
    Attribute shardingAttr = definingOp->getAttr(xla::kMhloSharding);
    if (!shardingAttr)
      return Attribute();
    if (definingOp->getNumResults() != 1)
      return std::nullopt;
    return shardingAttr;
  }
  auto blockArg = cast<BlockArgument>(value);
  Block *owner = blockArg.getOwner();
  if (auto func =
          dyn_cast_if_present<FunctionOpInterface>(owner->getParentOp());
      func && owner->isEntryBlock()) {
    if (Attribute shardingAttr =
            func.getArgAttr(blockArg.getArgNumber(), xla::kMhloSharding))
      return shardingAttr;
  }
  return Attribute();
}

bool hasCompatibleSharding(Value fromValue, Value toValue) {
  if (sdy::TensorShardingAttr fromSdy = getSdySharding(fromValue)) {
    if (getSdySharding(toValue) != fromSdy)
      return false;
  }
  std::optional<Attribute> fromMhlo = getMhloSharding(fromValue);
  if (!fromMhlo)
    return false;
  if (*fromMhlo) {
    std::optional<Attribute> toMhlo = getMhloSharding(toValue);
    if (!toMhlo || *toMhlo != *fromMhlo)
      return false;
  }
  return true;
}

Block *getAllocaBlock(Operation *op) {
  Operation *currentOp = op;
  while (Operation *parentOp = currentOp->getParentOp()) {
    if (parentOp->mightHaveTrait<OpTrait::IsIsolatedFromAbove>() ||
        parentOp->mightHaveTrait<OpTrait::AutomaticAllocationScope>()) {
      return &currentOp->getParentRegion()->front();
    }
    currentOp = parentOp;
  }
  return nullptr;
}

std::string getLegalPTXIdentifier(StringRef name) {
  // A PTX identifier may only contain [A-Za-z0-9_$], and may not start with a
  // digit.
  std::string legalName = name.str();
  for (char &c : legalName)
    if (!llvm::isAlnum(c) && c != '_' && c != '$')
      c = '_';
  if (!legalName.empty() && llvm::isDigit(legalName.front()))
    legalName.insert(legalName.begin(), '_');
  return legalName;
}

void commonLowerUpdateWithoutCorners(enzymexla::UpdateWithoutCornersOp extend,
                                     PatternRewriter &rewriter) {

  auto extendSharding = mlir::sdy::getSharding(extend);

  auto iotaX = stablehlo::IotaOp::create(
      rewriter, extend.getLoc(),
      RankedTensorType::get(extend.getType().getShape(), rewriter.getI32Type()),
      extend.getDimensionX());
  if (extendSharding)
    sdy::setSharding(iotaX, extendSharding);

  auto iotaY = stablehlo::IotaOp::create(
      rewriter, extend.getLoc(),
      RankedTensorType::get(extend.getType().getShape(), rewriter.getI32Type()),
      extend.getDimensionY());
  if (extendSharding)
    sdy::setSharding(iotaY, extendSharding);

  Value x1 = stablehlo::ConstantOp::create(
      rewriter, extend.getLoc(),
      SplatElementsAttr::get(iotaX.getType(),
                             rewriter.getI32IntegerAttr(extend.getX1())));

  Value x2 = stablehlo::ConstantOp::create(
      rewriter, extend.getLoc(),
      SplatElementsAttr::get(iotaX.getType(),
                             rewriter.getI32IntegerAttr(extend.getX2())));

  Value y1 = stablehlo::ConstantOp::create(
      rewriter, extend.getLoc(),
      SplatElementsAttr::get(iotaY.getType(),
                             rewriter.getI32IntegerAttr(extend.getY1())));

  Value y2 = stablehlo::ConstantOp::create(
      rewriter, extend.getLoc(),
      SplatElementsAttr::get(iotaY.getType(),
                             rewriter.getI32IntegerAttr(extend.getY2())));

  auto xCmp1 = stablehlo::CompareOp::create(
      rewriter, extend.getLoc(), iotaX, x1, stablehlo::ComparisonDirection::LT);
  if (extendSharding)
    sdy::setSharding(xCmp1, extendSharding);

  auto xCmp2 = stablehlo::CompareOp::create(
      rewriter, extend.getLoc(), iotaX, x2, stablehlo::ComparisonDirection::GE);
  if (extendSharding)
    sdy::setSharding(xCmp2, extendSharding);

  auto xVals = stablehlo::OrOp::create(rewriter, extend.getLoc(), xCmp1, xCmp2);
  if (extendSharding)
    sdy::setSharding(xVals, extendSharding);

  auto yCmp1 = stablehlo::CompareOp::create(
      rewriter, extend.getLoc(), iotaY, y1, stablehlo::ComparisonDirection::LT);
  if (extendSharding)
    sdy::setSharding(yCmp1, extendSharding);

  auto yCmp2 = stablehlo::CompareOp::create(
      rewriter, extend.getLoc(), iotaY, y2, stablehlo::ComparisonDirection::GE);
  if (extendSharding)
    sdy::setSharding(yCmp2, extendSharding);

  auto yVals = stablehlo::OrOp::create(rewriter, extend.getLoc(), yCmp1, yCmp2);
  if (extendSharding)
    sdy::setSharding(yVals, extendSharding);

  auto inCorner =
      stablehlo::AndOp::create(rewriter, extend.getLoc(), xVals, yVals);
  if (extendSharding)
    sdy::setSharding(inCorner, extendSharding);

  auto result =
      stablehlo::SelectOp::create(rewriter, extend.getLoc(), inCorner,
                                  extend.getOperand(), extend.getUpdate());
  if (extendSharding)
    sdy::setSharding(result, extendSharding);

  rewriter.replaceOp(extend, result);
}

/// Collect the memory effects of the given op in 'effects'. Returns 'true' it
/// could extract the effect information from the op, otherwise returns 'false'
/// and conservatively populates the list with all possible effects.
bool collectEffects(Operation *op,
                    SmallVectorImpl<MemoryEffects::EffectInstance> &effects,
                    bool ignoreBarriers) {
  // Skip over barriers to avoid infinite recursion (those barriers would ask
  // this barrier again).
  if (ignoreBarriers && isa<enzymexla::BarrierOp>(op))
    return true;

  // Ignore CacheLoads as they are already guaranteed to not have side effects
  // in the context of a parallel op, these only exist while we are in the
  // CPUifyPass
  // if (isa<enzymexla::CacheLoadOp>(op))
  //   return true;

  // Collect effect instances the operation. Note that the implementation of
  // getEffects erases all effect instances that have the type other than the
  // template parameter so we collect them first in a local buffer and then
  // copy.
  if (auto iface = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> localEffects;
    iface.getEffects(localEffects);
    llvm::append_range(effects, localEffects);
    return true;
  }
  if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
    for (auto &region : op->getRegions()) {
      for (auto &block : region) {
        for (auto &innerOp : block)
          if (!collectEffects(&innerOp, effects, ignoreBarriers))
            return false;
      }
    }
    return true;
  }

  if (auto cop = dyn_cast<LLVM::CallOp>(op)) {
    if (auto callee = cop.getCallee()) {
      if (*callee == "scanf" || *callee == "__isoc99_scanf") {
        // Global read
        effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());

        bool first = true;
        for (auto &arg : cop.getArgOperandsMutable()) {
          if (first)
            effects.emplace_back(::mlir::MemoryEffects::Read::get(), &arg);
          else
            effects.emplace_back(::mlir::MemoryEffects::Write::get(), &arg,
                                 ::mlir::SideEffects::DefaultResource::get());
          first = false;
        }

        return true;
      }
      if (*callee == "fscanf" || *callee == "__isoc99_fscanf") {
        // Global read
        effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());

        for (auto &&[idx, arg] : llvm::enumerate(cop.getArgOperandsMutable())) {
          if (idx == 0) {
            effects.emplace_back(::mlir::MemoryEffects::Read::get(), &arg,
                                 ::mlir::SideEffects::DefaultResource::get());
            effects.emplace_back(::mlir::MemoryEffects::Write::get(), &arg,
                                 ::mlir::SideEffects::DefaultResource::get());
          } else if (idx == 1) {
            effects.emplace_back(::mlir::MemoryEffects::Read::get(), &arg,
                                 ::mlir::SideEffects::DefaultResource::get());
          } else
            effects.emplace_back(::mlir::MemoryEffects::Write::get(), &arg,
                                 ::mlir::SideEffects::DefaultResource::get());
        }

        return true;
      }
      if (*callee == "printf") {
        // Global read
        effects.emplace_back(
            MemoryEffects::Effect::get<MemoryEffects::Write>());
        for (auto &arg : cop.getArgOperandsMutable()) {
          effects.emplace_back(::mlir::MemoryEffects::Read::get(), &arg,
                               ::mlir::SideEffects::DefaultResource::get());
        }
        return true;
      }
      if (*callee == "free") {
        for (auto &arg : cop.getArgOperandsMutable()) {
          effects.emplace_back(::mlir::MemoryEffects::Free::get(), &arg,
                               ::mlir::SideEffects::DefaultResource::get());
        }
        return true;
      }
      if (*callee == "strlen") {
        for (auto &arg : cop.getArgOperandsMutable()) {
          effects.emplace_back(::mlir::MemoryEffects::Read::get(), &arg,
                               ::mlir::SideEffects::DefaultResource::get());
        }
        return true;
      }
    }
  }

  // We need to be conservative here in case the op doesn't have the interface
  // and assume it can have any possible effect.
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Write>());
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Allocate>());
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Free>());
  return false;
}

// Rethrns if we are non-conservative whether we have filled with all possible
// effects.
bool getEffectsBefore(Operation *op,
                      SmallVectorImpl<MemoryEffects::EffectInstance> &effects,
                      bool stopAtBarrier) {
  if (op != &op->getBlock()->front())
    for (Operation *it = op->getPrevNode(); it != nullptr;
         it = it->getPrevNode()) {
      if (isa<enzymexla::BarrierOp>(it)) {
        if (stopAtBarrier)
          return true;
        else
          continue;
      }
      if (!collectEffects(it, effects, /* ignoreBarriers */ true)) {
        return false;
      }
    }

  bool conservative = false;

  Operation *parent = op->getParentOp();
  if (isa<scf::ParallelOp, affine::AffineParallelOp>(parent))
    return true;

  if (isa<FunctionOpInterface>(parent)) {
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Write>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Allocate>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Free>());
    return false;
  }

  // As we didn't hit another barrier, we must check the predecessors of this
  // operation.
  if (!getEffectsBefore(parent, effects, stopAtBarrier)) {
    return false;
  }
  // If the parent operation is not guaranteed to execute its (single-block)
  // region once, walk the block.
  if (!isa<scf::IfOp, affine::AffineIfOp, memref::AllocaScopeOp>(
          op->getParentOp()))
    op->getParentOp()->walk([&](Operation *in) {
      if (conservative)
        return WalkResult::interrupt();
      if (!collectEffects(in, effects, /* ignoreBarriers */ true)) {
        conservative = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
  return !conservative;
}
bool getEffectsAfter(Operation *op,
                     SmallVectorImpl<MemoryEffects::EffectInstance> &effects,
                     bool stopAtBarrier) {
  if (op != &op->getBlock()->back())
    for (Operation *it = op->getNextNode(); it != nullptr;
         it = it->getNextNode()) {
      if (isa<enzymexla::BarrierOp>(it)) {
        if (stopAtBarrier)
          return true;
        continue;
      }
      if (!collectEffects(it, effects, /* ignoreBarriers */ true))
        return false;
    }

  bool conservative = false;

  Operation *parent = op->getParentOp();
  if (isa<scf::ParallelOp, affine::AffineParallelOp>(parent))
    return true;

  if (isa<FunctionOpInterface>(parent)) {
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Write>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Allocate>());
    effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Free>());
    return false;
  }

  // As we didn't hit another barrier, we must check the predecessors of this
  // operation.
  if (!getEffectsAfter(parent, effects, stopAtBarrier))
    return false;

  // If the parent operation is not guaranteed to execute its (single-block)
  // region once, walk the block.
  if (!isa<scf::IfOp, affine::AffineIfOp, memref::AllocaScopeOp>(
          op->getParentOp()))
    op->getParentOp()->walk([&](Operation *in) {
      if (conservative)
        return WalkResult::interrupt();
      if (!collectEffects(in, effects, /* ignoreBarriers */ true)) {
        conservative = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

  return !conservative;
}

bool isStackAlloca(Value v) {
  return v.getDefiningOp<memref::AllocaOp>() ||
         v.getDefiningOp<memref::AllocOp>() ||
         v.getDefiningOp<LLVM::AllocaOp>();
}

bool mayWriteTo(Operation *op, Value val, bool ignoreBarrier) {
  bool hasRecursiveEffects = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  if (hasRecursiveEffects) {
    for (Region &region : op->getRegions()) {
      for (auto &block : region) {
        for (auto &nestedOp : block)
          if (mayWriteTo(&nestedOp, val, ignoreBarrier))
            return true;
      }
    }
    return false;
  }

  if (ignoreBarrier && isa<enzymexla::BarrierOp>(op))
    return false;

  // If the op has memory effects, try to characterize them to see if the op
  // is trivially dead here.
  if (auto effectInterface = dyn_cast<MemoryEffectOpInterface>(op)) {
    // Check to see if this op either has no effects, or only allocates/reads
    // memory.
    SmallVector<MemoryEffects::EffectInstance, 1> effects;
    effectInterface.getEffects(effects);
    for (auto it : effects) {
      if (!isa<MemoryEffects::Write>(it.getEffect()))
        continue;
      if (mayAlias(it, val))
        return true;
    }
    return false;
  }

  // Calls which do not use a derived pointer of a known alloca, which is not
  // captured can not write to said memory.
  if (auto callOp = dyn_cast<CallOpInterface>(op)) {
    auto base = enzyme::oputils::getBaseObject(val);
    bool seenuse = false;
    if (isStackAlloca(base) &&
        !enzyme::oputils::isCaptured(base, op, &seenuse) && !seenuse) {
      return false;
    }
  }
  return true;
}

bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type Ty) {
  Ty = getElementTypeOrSelf(Ty);
  if (Ty.isInteger())
    return true;
  return allowOnFloatingPointMath;
}

bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type Ty,
                          mlir::Operation *op, PatternRewriter &rewriter) {
  Ty = getElementTypeOrSelf(Ty);
  if (Ty.isInteger())
    return true;
  return allowOnFloatingPointMath || guaranteedNoNanResult(op, rewriter);
}

bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type outTy,
                          Type inTy) {
  outTy = getElementTypeOrSelf(outTy);
  inTy = getElementTypeOrSelf(inTy);
  if (outTy.isInteger() && inTy.isInteger())
    return true;
  return allowOnFloatingPointMath;
}

bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type outTy, Type inTy,
                          mlir::Operation *op, PatternRewriter &rewriter) {
  outTy = getElementTypeOrSelf(outTy);
  inTy = getElementTypeOrSelf(inTy);
  if (outTy.isInteger() && inTy.isInteger())
    return true;
  return allowOnFloatingPointMath || guaranteedNoNanResult(op, rewriter);
}

bool canApplySymmetricPattern(mlir::Operation *op, PatternRewriter &rewriter) {
  return guaranteedSymmetricResult(op, rewriter);
}
bool canApplySymmetricPattern(Value val, PatternRewriter &rewriter) {
  return guaranteedSymmetricResult(val, rewriter);
}

SymmetricResultAnalysis initSymmetricResultAnalysis() {
  return SymmetricResultAnalysis();
}

PurelyRealResultAnalysis initPurelyRealResultAnalysis() {
  return PurelyRealResultAnalysis();
}

PurelyImagResultAnalysis initPurelyImagResultAnalysis() {
  return PurelyImagResultAnalysis();
}

bool checkNotEqual(APInt a, APInt b) { return a != b; }

bool checkNotEqual(APFloat a, APFloat b) {
  return a.compare(b) != llvm::APFloat::cmpEqual;
}

template <typename Ty> bool checkConstantSymmetric(DenseElementsAttr attr) {
  if (!attr)
    return false;

  auto type = dyn_cast<RankedTensorType>(attr.getType());
  if (!type)
    return false;

  if (type.getRank() == 0)
    return true;
  if (type.getRank() != 2)
    return false;

  auto shape = type.getShape();
  int64_t rows = shape[0];
  int64_t cols = shape[1];

  if (rows != cols)
    return false;
  if (attr.isSplat())
    return true;

  auto values = attr.getValues<Ty>();
  auto it = values.begin();

  for (int64_t i = 0; i < rows; i++) {
    for (int64_t j = i + 1; j < cols; j++) {
      auto a = *(it + i * cols + j);
      auto b = *(it + j * cols + i);
      if (checkNotEqual(a, b))
        return false;
    }
  }

  return true;
}

bool SymmetricResultAnalysis::constantIntCheck(DenseElementsAttr attr) {
  return checkConstantSymmetric<APInt>(attr);
}

bool SymmetricResultAnalysis::constantFloatCheck(DenseElementsAttr attr) {
  return checkConstantSymmetric<APFloat>(attr);
}

SymmetricResultAnalysis::State SymmetricResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto valTy = cast<RankedTensorType>(val.getType());
  if (valTy.getRank() != 2)
    return State::NOTGUARANTEED; // this pass only checks for symmetric matrices
  if (valTy.getDimSize(0) != valTy.getDimSize(1))
    return State::NOTGUARANTEED; // quick check and exit

  SplatElementsAttr splatAttr;
  if (matchPattern(val, m_Constant(&splatAttr))) {
    return State::GUARANTEED;
  }

  auto op = val.getDefiningOp();
  if (!op)
    return State::NOTGUARANTEED;

  if (isa<enzymexla::SyrkOp>(op))
    return State::GUARANTEED;

  // check that transpose dimensions are [1,0]
  auto isTrueTranspose = [](stablehlo::TransposeOp tOp) -> bool {
    auto perm = tOp.getPermutation();
    return perm.size() == 2 && perm[0] == 1 && perm[1] == 0;
  };

  if (auto broadcastOp = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
    auto operand = broadcastOp.getOperand();
    auto operandTy = cast<RankedTensorType>(operand.getType());
    auto dims = broadcastOp.getBroadcastDimensions();
    if (operandTy.getRank() == 0 && dims.empty()) {
      return State::GUARANTEED;
    }
  }

  // commutative operation with A and A^T will always be symmetric
  // op(A, A^T) will also always be symmetric
  if (stablehlo::hasTraitElementwise(op) &&
      (op->hasTrait<OpTrait::IsCommutative>() ||
       op->hasTrait<hlo::OpTrait::IsCommutative>())) {
    auto lhs = op->getOperand(0);
    auto rhs = op->getOperand(1);

    // op(A, A^T)
    if (auto rhsT = rhs.getDefiningOp<stablehlo::TransposeOp>()) {
      if (isTrueTranspose(rhsT)) {
        if (lhs == rhsT.getOperand()) {
          return State::GUARANTEED;
        }
      }
    }

    // op(A^T, A)
    if (auto lhsT = lhs.getDefiningOp<stablehlo::TransposeOp>()) {
      if (isTrueTranspose(lhsT)) {
        if (rhs == lhsT.getOperand()) {
          return State::GUARANTEED;
        }
      }
    }
  }

  // A x (A^T) / (A^T) x A will always be symmetric
  if (auto dotOp = dyn_cast<stablehlo::DotGeneralOp>(op)) {
    auto dotDimNumbers = dotOp.getDotDimensionNumbers();
    auto lhs = dotOp.getLhs();
    auto rhs = dotOp.getRhs();

    auto lhsCDims = dotDimNumbers.getLhsContractingDimensions();
    auto rhsCDims = dotDimNumbers.getRhsContractingDimensions();

    if (dotDimNumbers.getLhsBatchingDimensions().size() == 0 &&
        dotDimNumbers.getRhsBatchingDimensions().size() == 0 &&
        lhsCDims.size() == 1 && rhsCDims.size() == 1) {
      if (lhs == rhs && lhsCDims[0] == rhsCDims[0]) {
        return State::GUARANTEED;
      }

      if (lhs == rhs && lhsCDims[0] == 1 - rhsCDims[0]) {
        auto found = valueCache.find(lhs);
        if (found != valueCache.end()) {
          if (found->second) {
            return State::GUARANTEED;
          } else {
            return State::NOTGUARANTEED;
          }
        }

        localtodo.push_back(lhs);
        return State::PENDING;
      }

      if (auto lhsT = lhs.getDefiningOp<stablehlo::TransposeOp>()) {
        if (isTrueTranspose(lhsT) && lhsT.getOperand() == rhs &&
            lhsCDims[0] == 1 - rhsCDims[0]) {
          return State::GUARANTEED;
        }
      }

      if (auto rhsT = rhs.getDefiningOp<stablehlo::TransposeOp>()) {
        if (isTrueTranspose(rhsT) && rhsT.getOperand() == lhs &&
            lhsCDims[0] == 1 - rhsCDims[0]) {
          return State::GUARANTEED;
        }
      }
    }
  }

  // diagonal implies symmetric
  if (auto scatterOp = dyn_cast<stablehlo::ScatterOp>(op)) {
    Value outValues;
    // TODO: technically we only need that the scatter indices touch exclusively
    // the diagonal indices
    if (detectDiagonalTensor(scatterOp, &outValues, [](auto scatterInput) {
          SplatElementsAttr attr;
          return matchPattern(scatterInput, m_Constant(&attr));
        }).ok()) {
      return State::GUARANTEED;
    }
  }

  bool recursiveCheck = false;

  // elementwise ops
  if (stablehlo::hasTraitElementwise(op)) {
    recursiveCheck = true;
  }

  /**
   * TODO
   * - check if its * 0 -> symmetric
   */

  if (recursiveCheck) {
    bool allOperandsGuaranteed = true;
    for (auto operand : op->getOperands()) {
      {
        auto found = valueCache.find(operand);
        if (found != valueCache.end()) {
          if (found->second) {
            continue;
          } else {
            return State::NOTGUARANTEED;
          }
        }
      }

      localtodo.push_back(operand);
      allOperandsGuaranteed = false;
    }

    if (allOperandsGuaranteed)
      return State::GUARANTEED;
    else
      return State::PENDING;
  } else {
    return State::NOTGUARANTEED;
  }
}

NoNanResultAnalysis initNoNanResultAnalysis() {
  auto finiteAnalysis = std::make_shared<FiniteResultAnalysis>();
  auto noNanAnalysis = std::make_shared<NoNanResultAnalysis>();
  noNanAnalysis->setFiniteResultAnalysis(finiteAnalysis);
  finiteAnalysis->setNoNanResultAnalysis(noNanAnalysis);
  return *noNanAnalysis;
}

bool NoNanResultAnalysis::constantIntCheck(DenseElementsAttr attr) {
  return true;
}

bool NoNanResultAnalysis::constantFloatCheck(DenseElementsAttr attr) {
  for (auto elem : attr.getValues<APFloat>()) {
    if (elem.isNaN())
      return false;
  }
  return true;
}

NoNanResultAnalysis::State NoNanResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto op = val.getDefiningOp();
  if (!op)
    return State::NOTGUARANTEED;

  // integer ops
  if (isa<stablehlo::AndOp, stablehlo::OrOp, stablehlo::XorOp, stablehlo::NotOp,
          stablehlo::IotaOp>(op)) {
    return State::GUARANTEED;
  }

  bool recursiveCheck = false;
  SmallVector<Value> operandsToCheck;

  if (isa<stablehlo::SliceOp, stablehlo::ConcatenateOp,
          stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp,
          stablehlo::TransposeOp>(op)) {
    // data movement ops
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::AbsOp, stablehlo::ExpOp, stablehlo::Exp2Op,
                 stablehlo::ConvertOp, stablehlo::CompareOp, stablehlo::TanhOp,
                 stablehlo::LogisticOp, stablehlo::FloorOp, stablehlo::CeilOp>(
                 op)) {
    // elementwise ops that are no-nan if all operands are not nan
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::AddOp, stablehlo::SubtractOp>(op)) {
    // If any one of the operands is a Inf, the result is Inf. If both are Inf,
    // the result is NaN.
    auto lhsFinite =
        finiteResultAnalysis->guaranteed(op->getOperand(0), rewriter);
    auto rhsFinite =
        finiteResultAnalysis->guaranteed(op->getOperand(1), rewriter);

    if (lhsFinite && rhsFinite) {
      return State::GUARANTEED;
    }

    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::SineOp, stablehlo::CosineOp>(op)) {

    if (!finiteResultAnalysis->guaranteed(op->getOperand(0), rewriter)) {
      return State::NOTGUARANTEED;
    }

    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (auto mulOp = dyn_cast<stablehlo::MulOp>(op)) {
    // if lhs is Inf & rhs is 0 or the other way around, mul is going to be NaN

    // TODO: If one is inf check if the other is zero. We can significantly
    // relax this check if we can prove that the other is not zero.
    if (!finiteResultAnalysis->guaranteed(mulOp.getLhs(), rewriter) ||
        !finiteResultAnalysis->guaranteed(mulOp.getRhs(), rewriter)) {
      return State::NOTGUARANTEED;
    }

    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::SelectOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(1));
    operandsToCheck.push_back(op->getOperand(2));
  } else if (isa<stablehlo::DynamicSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
  } else if (isa<stablehlo::DynamicUpdateSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
    operandsToCheck.push_back(op->getOperand(1));
  }

  if (recursiveCheck) {
    return recursivelyCheckOperands(localtodo, operandsToCheck, true);
  } else {
    return State::NOTGUARANTEED;
  }
}

FiniteResultAnalysis initFiniteResultAnalysis() {
  auto noNanAnalysis = std::make_shared<NoNanResultAnalysis>();
  auto finiteAnalysis = std::make_shared<FiniteResultAnalysis>();
  noNanAnalysis->setFiniteResultAnalysis(finiteAnalysis);
  finiteAnalysis->setNoNanResultAnalysis(noNanAnalysis);
  return *finiteAnalysis;
}

bool FiniteResultAnalysis::constantFloatCheck(DenseElementsAttr attr) {
  for (auto elem : attr.getValues<APFloat>()) {
    if (!elem.isFinite())
      return false;
  }
  return true;
}

bool FiniteResultAnalysis::constantIntCheck(DenseElementsAttr attr) {
  return true;
}

FiniteResultAnalysis::State FiniteResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto op = val.getDefiningOp();
  if (!op)
    return State::NOTGUARANTEED;

  // integer ops
  if (isa<stablehlo::AndOp, stablehlo::OrOp, stablehlo::XorOp, stablehlo::NotOp,
          stablehlo::IotaOp>(op)) {
    return State::GUARANTEED;
  }

  bool recursiveCheck = false;
  SmallVector<Value> operandsToCheck;

  if (isa<stablehlo::SliceOp, stablehlo::ConcatenateOp,
          stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp,
          stablehlo::TransposeOp>(op)) {
    // data movement ops
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::AddOp, stablehlo::SubtractOp, stablehlo::MulOp,
                 stablehlo::AbsOp, stablehlo::ExpOp, stablehlo::Exp2Op,
                 stablehlo::ConvertOp, stablehlo::CompareOp>(op)) {
    // if both finite [but possibly nan], the result is finite, or nan
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::TanhOp, stablehlo::LogisticOp, stablehlo::SineOp,
                 stablehlo::CosineOp>(op)) {
    // guaranteed finite or nan result, always
    return State::GUARANTEED;
  } else if (isa<stablehlo::SelectOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(1));
    operandsToCheck.push_back(op->getOperand(2));
  } else if (isa<stablehlo::DynamicSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
  } else if (isa<stablehlo::DynamicUpdateSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
    operandsToCheck.push_back(op->getOperand(1));
  }

  if (recursiveCheck) {
    return recursivelyCheckOperands(localtodo, operandsToCheck, true);
  } else {
    return State::NOTGUARANTEED;
  }
}

bool NonNegativeResultAnalysis::constantIntCheck(DenseElementsAttr attr) {
  for (auto elem : attr.getValues<APInt>()) {
    if (elem.isNegative())
      return false;
  }
  return true;
}

bool NonNegativeResultAnalysis::constantFloatCheck(DenseElementsAttr attr) {
  for (auto elem : attr.getValues<APFloat>()) {
    if (elem.isNegative())
      return false;
  }
  return true;
}

NonNegativeResultAnalysis::State NonNegativeResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto op = val.getDefiningOp();
  if (!op)
    return State::NOTGUARANTEED;

  // integer ops
  if (isa<stablehlo::AbsOp, stablehlo::SqrtOp, stablehlo::ExpOp,
          stablehlo::Exp2Op>(op)) {
    return State::GUARANTEED;
  }

  if (auto iota = dyn_cast<stablehlo::IotaOp>(op)) {
    auto ty = cast<RankedTensorType>(val.getType());
    auto intTy = dyn_cast<IntegerType>(ty.getElementType());
    if (intTy && !intTy.isUnsignedInteger() && intTy.getWidth() > 1 &&
        intTy.getWidth() <= 64) {
      int64_t dimSize = ty.getDimSize(iota.getIotaDimension());
      if (ShapedType::isDynamic(dimSize) ||
          dimSize - 1 >
              APInt::getSignedMaxValue(intTy.getWidth()).getSExtValue())
        return State::NOTGUARANTEED;
    }
    return State::GUARANTEED;
  }

  if (isa<chlo::ErfInvOp>(op)) {
    return State::NOTGUARANTEED;
  }

  // Either non-negative operand guarantees a non-negative maximum or bitwise
  // AND result. For AND, that operand clears the sign bit.
  // Here we recur on the rhs, as that is more likely to be a constant.
  if (isa<stablehlo::MaxOp, stablehlo::AndOp>(op)) {
    if (guaranteed(op->getOperand(1), rewriter)) {
      return State::GUARANTEED;
    }

    auto operand = op->getOperand(0);

    {
      auto found = valueCache.find(operand);
      if (found != valueCache.end()) {
        if (found->second) {
          return State::GUARANTEED;
        } else {
          return State::NOTGUARANTEED;
        }
      }
    }

    localtodo.push_back(operand);
    return State::PENDING;
  }

  // (mul a a) is always non-negative
  if (auto mulOp = dyn_cast<stablehlo::MulOp>(op)) {
    if (mulOp.getLhs() == mulOp.getRhs()) {
      return State::GUARANTEED;
    }
  }

  if (auto clampOp = dyn_cast<stablehlo::ClampOp>(op)) {
    // Clamp is non-negative if the min operand is non-negative
    auto operand = clampOp.getMin();

    {
      auto found = valueCache.find(operand);
      if (found != valueCache.end()) {
        if (found->second) {
          return State::GUARANTEED;
        } else {
          return State::NOTGUARANTEED;
        }
      }
    }

    localtodo.push_back(operand);
    return State::PENDING;
  }

  if (auto logisticOp = dyn_cast<stablehlo::LogisticOp>(op)) {
    // Logistic is always non-negative for real numbers
    auto eltype = cast<RankedTensorType>(logisticOp.getType()).getElementType();
    if (isa<FloatType>(eltype))
      return State::GUARANTEED;
  }

  bool recursiveCheck = false;
  SmallVector<Value> operandsToCheck;

  if (isa<stablehlo::MinOp, stablehlo::AddOp, stablehlo::MulOp, stablehlo::OrOp,
          stablehlo::XorOp, stablehlo::ConcatenateOp, stablehlo::ReshapeOp,
          stablehlo::TransposeOp, stablehlo::SliceOp,
          stablehlo::BroadcastInDimOp>(op)) {
    // All non-negative operations that produce a non-negative result
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::SelectOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(1));
    operandsToCheck.push_back(op->getOperand(2));
  } else if (isa<stablehlo::DynamicSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
  } else if (isa<stablehlo::DynamicUpdateSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
    operandsToCheck.push_back(op->getOperand(1));
  }

  if (recursiveCheck) {
    return recursivelyCheckOperands(localtodo, operandsToCheck, false);
  } else {
    return State::NOTGUARANTEED;
  }
}

bool PurelyRealResultAnalysis::constantComplexCheck(DenseElementsAttr attr) {
  for (auto value : attr.getValues<mlir::Complex<llvm::APFloat>>()) {
    if (!value.imag().isZero()) {
      return false;
    }
  }
  return true;
}

PurelyRealResultAnalysis::State PurelyRealResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto elT = cast<RankedTensorType>(val.getType()).getElementType();
  if (!isa<ComplexType>(elT)) {
    return State::GUARANTEED;
  }

  auto op = val.getDefiningOp();
  if (!op) {
    return State::NOTGUARANTEED;
  }

  bool recursiveCheck = false;
  SmallVector<Value> operandsToCheck;

  if (auto convertOp = dyn_cast<stablehlo::ConvertOp>(op)) {
    // real -> complex conversion means no imag component
    auto operand = convertOp.getOperand();
    if (!isa<ComplexType>(
            cast<RankedTensorType>(operand.getType()).getElementType())) {
      return State::GUARANTEED;
    }
    recursiveCheck = true;
    operandsToCheck.push_back(operand);
  } else if (auto complexOp = dyn_cast<stablehlo::ComplexOp>(op)) {
    // TODO: use a general analysis to determine if the imag values are zero
    if (matchPattern(complexOp.getRhs(), m_AnyZeroFloat()) ||
        matchPattern(complexOp.getRhs(), m_Zero())) {
      return State::GUARANTEED;
    }
    return State::NOTGUARANTEED;
  } else if (isa<stablehlo::AddOp, stablehlo::SubtractOp,
                 stablehlo::ConcatenateOp, stablehlo::ReshapeOp,
                 stablehlo::TransposeOp, stablehlo::SliceOp,
                 stablehlo::BroadcastInDimOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::SelectOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(1));
    operandsToCheck.push_back(op->getOperand(2));
  } else if (isa<stablehlo::DynamicSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
  } else if (isa<stablehlo::DynamicUpdateSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
    operandsToCheck.push_back(op->getOperand(1));
  }

  if (recursiveCheck) {
    return recursivelyCheckOperands(localtodo, operandsToCheck, false);
  } else {
    return State::NOTGUARANTEED;
  }
}

bool PurelyImagResultAnalysis::constantComplexCheck(DenseElementsAttr attr) {
  for (auto value : attr.getValues<mlir::Complex<llvm::APFloat>>()) {
    if (!value.real().isZero()) {
      return false;
    }
  }
  return true;
}

PurelyImagResultAnalysis::State PurelyImagResultAnalysis::localGuaranteed(
    Value val, SmallVectorImpl<Value> &localtodo, PatternRewriter &rewriter) {
  auto elT = cast<RankedTensorType>(val.getType()).getElementType();
  if (!isa<ComplexType>(elT)) {
    return State::NOTGUARANTEED;
  }

  auto op = val.getDefiningOp();
  if (!op) {
    return State::NOTGUARANTEED;
  }

  bool recursiveCheck = false;
  SmallVector<Value> operandsToCheck;

  if (auto complexOp = dyn_cast<stablehlo::ComplexOp>(op)) {
    // TODO: use a general analysis to determine if the real values are zero
    if (matchPattern(complexOp.getLhs(), m_AnyZeroFloat()) ||
        matchPattern(complexOp.getLhs(), m_Zero())) {
      return State::GUARANTEED;
    }
    return State::NOTGUARANTEED;
  } else if (isa<stablehlo::AddOp, stablehlo::SubtractOp,
                 stablehlo::ConcatenateOp, stablehlo::ReshapeOp,
                 stablehlo::TransposeOp, stablehlo::SliceOp,
                 stablehlo::BroadcastInDimOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.append(op->getOperands().begin(), op->getOperands().end());
  } else if (isa<stablehlo::SelectOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(1));
    operandsToCheck.push_back(op->getOperand(2));
  } else if (isa<stablehlo::DynamicSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
  } else if (isa<stablehlo::DynamicUpdateSliceOp>(op)) {
    recursiveCheck = true;
    operandsToCheck.push_back(op->getOperand(0));
    operandsToCheck.push_back(op->getOperand(1));
  }

  if (recursiveCheck) {
    return recursivelyCheckOperands(localtodo, operandsToCheck, false);
  } else {
    return State::NOTGUARANTEED;
  }
}

bool anyOperandIsConstant(mlir::Operation *op) {
  DenseElementsAttr attr;
  for (auto operand : op->getOperands()) {
    if (matchPattern(operand, m_Constant(&attr)))
      return true;
  }
  return false;
}

bool allOperandsAreConstant(mlir::Operation *op) {
  DenseElementsAttr attr;
  for (auto operand : op->getOperands()) {
    if (!matchPattern(operand, m_Constant(&attr)))
      return false;
  }
  return true;
}

SmallVector<int64_t> findReshapeInsertionDims(RankedTensorType inputType,
                                              RankedTensorType outputType) {
  return findReshapeInsertionDims(inputType.getShape(), outputType.getShape());
}

SmallVector<int64_t> findReshapeInsertionDims(ArrayRef<int64_t> inputShape,
                                              ArrayRef<int64_t> outputShape) {
  if (inputShape.size() >= outputShape.size())
    return {}; // trivial no insertion case

  SmallVector<int64_t> insertionDims;
  size_t inputDimIndex = 0;

  for (size_t i = 0; i < outputShape.size(); ++i) {
    auto dim = outputShape[i];
    if (inputDimIndex < inputShape.size() && dim == inputShape[inputDimIndex]) {
      ++inputDimIndex;
    } else if (dim == 1 && (inputDimIndex >= inputShape.size() ||
                            dim != inputShape[inputDimIndex])) {
      // Singleton dimension inserted by reshape.
      insertionDims.push_back(i);
    } else {
      // Reshape modifies existing dimensions, which we don't handle here.
      return {};
    }
  }

  // If we haven't seen all of the input dimensions, we don't have a valid
  // insertion point.
  if (inputDimIndex != inputShape.size())
    return {};

  return insertionDims;
}

bool isInsertDimOp(stablehlo::ReshapeOp reshapeOp) {
  RankedTensorType inputTy = reshapeOp.getOperand().getType();
  RankedTensorType outputTy = reshapeOp.getType();
  auto insertDims = findReshapeInsertionDims(inputTy, outputTy);
  return !insertDims.empty();
}

bool isDeleteDimOp(stablehlo::ReshapeOp reshapeOp) {
  RankedTensorType inputTy = reshapeOp.getOperand().getType();
  RankedTensorType outputTy = reshapeOp.getType();
  auto deleteDims = findReshapeInsertionDims(outputTy, inputTy);
  return !deleteDims.empty();
}

void getSingletonInsertionDims(stablehlo::BroadcastInDimOp bcastOp,
                               SmallVectorImpl<int64_t> &insertionDims) {
  RankedTensorType outputTy = bcastOp.getType();

  for (size_t i = 0; i < outputTy.getRank(); ++i) {
    if (llvm::is_contained(bcastOp.getBroadcastDimensions(), i)) {
      continue;
    }
    if (outputTy.getDimSize(i) == 1) {
      insertionDims.push_back(i);
    }
  }
}

bool areValidInsertionDims(RankedTensorType inputType,
                           RankedTensorType outputType,
                           SmallVector<int64_t> insertionDims) {
  if (insertionDims.size() != outputType.getRank() - inputType.getRank())
    return false;

  auto inputShape = inputType.getShape();
  auto outputShape = outputType.getShape();

  for (auto dim : insertionDims) {
    if (dim >= outputType.getRank() || dim < 0 || outputShape[dim] != 1)
      return false;
  }

  SmallVector<int64_t> outShapeAfterDeletion;
  outShapeAfterDeletion.reserve(outputShape.size() - insertionDims.size());
  for (size_t i = 0; i < outputShape.size(); ++i) {
    if (llvm::is_contained(insertionDims, i))
      continue;
    outShapeAfterDeletion.push_back(outputShape[i]);
  }

  for (auto [inDim, outDim] : llvm::zip(inputShape, outShapeAfterDeletion)) {
    if (inDim != outDim)
      return false;
  }

  return true;
}

bool getCollapsingMapping(ArrayRef<int64_t> oldShape,
                          ArrayRef<int64_t> newShape,
                          DenseMap<int64_t, SmallVector<int64_t, 2>> &mapping) {
  if (newShape.size() >= oldShape.size()) {
    return false;
  }
  if (newShape.empty()) {
    return llvm::product_of(oldShape) == 1;
  }

  size_t oldIdx = 0;
  for (size_t newIdx = 0; newIdx < newShape.size(); ++newIdx) {
    int64_t target = newShape[newIdx];
    int64_t current = 1;
    bool consumed = false;
    SmallVector<int64_t, 2> group;

    while (oldIdx < oldShape.size()) {
      if (consumed && current == target) {
        if (newIdx == newShape.size() - 1) {
          if (oldShape[oldIdx] == 1) {
            // keep going to consume trailing dims
          } else {
            break;
          }
        } else {
          break;
        }
      }

      current *= oldShape[oldIdx];
      group.push_back(oldIdx);
      consumed = true;
      oldIdx++;

      if (current > target) {
        return false;
      }
    }

    if (current != target || !consumed) {
      return false;
    }
    mapping[newIdx] = group;
  }

  return oldIdx == oldShape.size();
}

bool isOnlyUsedInOperation(Operation *operation, Operation *parentOp) {
  if (!operation || !parentOp)
    return false;

  for (Operation *user : operation->getUsers()) {
    if (user != parentOp)
      return false;
  }
  return true;
}

bool isValueOnlyUsedInOperation(Value value, Operation *parentOp) {
  if (!parentOp)
    return false;

  for (Operation *user : value.getUsers()) {
    if (user != parentOp)
      return false;
  }
  return true;
}

bool mayReadFrom(Operation *op, Value val) {
  bool hasRecursiveEffects = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  if (hasRecursiveEffects) {
    for (Region &region : op->getRegions()) {
      for (auto &block : region) {
        for (auto &nestedOp : block)
          if (mayReadFrom(&nestedOp, val))
            return true;
      }
    }
    return false;
  }

  // If the op has memory effects, try to characterize them to see if the op
  // is trivially dead here.
  if (auto effectInterface = dyn_cast<MemoryEffectOpInterface>(op)) {
    // Check to see if this op either has no effects, or only allocates/reads
    // memory.
    SmallVector<MemoryEffects::EffectInstance, 1> effects;
    effectInterface.getEffects(effects);
    for (auto it : effects) {
      if (!isa<MemoryEffects::Read>(it.getEffect()))
        continue;
      if (mayAlias(it, val))
        return true;
    }
    return false;
  }
  if (auto callOp = dyn_cast<CallOpInterface>(op)) {
    auto base = enzyme::oputils::getBaseObject(val);
    bool seenuse = false;
    if (isStackAlloca(base) &&
        !enzyme::oputils::isCaptured(base, op, &seenuse) && !seenuse) {
      return false;
    }
  }
  return true;
}

RankedTensorType removeBatchedDims(RankedTensorType Ty,
                                   ArrayRef<int64_t> dims) {
  SmallVector<int64_t> newShape;
  for (auto i : llvm::enumerate(Ty.getShape())) {
    if (!llvm::is_contained(dims, i.index())) {
      newShape.push_back(i.value());
    }
  }
  return RankedTensorType::get(newShape, Ty.getElementType());
}

enzymexla::LapackTranspose
transposeLapackTranspose(enzymexla::LapackTranspose trans, bool canBeComplex) {
  switch (trans) {
  case enzymexla::LapackTranspose::none:
    return enzymexla::LapackTranspose::transpose;
  case enzymexla::LapackTranspose::transpose:
    return enzymexla::LapackTranspose::none;
  case enzymexla::LapackTranspose::adjoint:
    assert(!canBeComplex &&
           "cannot trivially tranpose adjoint of complex numbers");
    return enzymexla::LapackTranspose::none;
  }
  llvm_unreachable("Unknown LapackTranspose");
}

enzymexla::LapackUplo transposeLapackUplo(enzymexla::LapackUplo uplo) {
  switch (uplo) {
  case enzymexla::LapackUplo::F:
    return enzymexla::LapackUplo::F;
  case enzymexla::LapackUplo::L:
    return enzymexla::LapackUplo::U;
  case enzymexla::LapackUplo::U:
    return enzymexla::LapackUplo::L;
  }
  llvm_unreachable("Unknown LapackUplo");
}

enzymexla::LapackUplo standardizeUplo(enzymexla::LapackUplo uplo) {
  switch (uplo) {
  case enzymexla::LapackUplo::F:
    return enzymexla::LapackUplo::U;
  default:
    return uplo;
  }
}

absl::Status detectConstantSetindexScatterOp(stablehlo::ScatterOp scatterOp,
                                             bool allowedMultipleUses,
                                             InputValidatorFn inputValidator) {
  SplatElementsAttr constSetIndexValue = nullptr;
  return detectConstantSetindexScatterOp(scatterOp, allowedMultipleUses,
                                         inputValidator, constSetIndexValue);
}

absl::Status detectConstantSetindexScatterOp(
    stablehlo::ScatterOp scatterOp, bool allowedMultipleUses,
    InputValidatorFn inputValidator, SplatElementsAttr &constSetIndexValue) {
  if (scatterOp.getInputs().size() != 1) {
    return absl::UnimplementedError(
        "Detection not implemented for scatter op with >1 input.");
  }

  if (!allowedMultipleUses && !scatterOp.getResult(0).hasOneUse()) {
    return absl::InvalidArgumentError(
        "ScatterOp has multiple uses, not supported.");
  }

  auto checkCommonScatterOp = mlir::stablehlo::CheckCommonScatterOp(scatterOp);

  using ScatterOpKind = mlir::stablehlo::ScatterOpKind;
  if (checkCommonScatterOp.kind != ScatterOpKind::Setindex &&
      checkCommonScatterOp.kind != ScatterOpKind::ConstantSetindex) {
    return absl::InvalidArgumentError("ScatterOp is not a setindex op.");
  }

  if (checkCommonScatterOp.kind == ScatterOpKind::ConstantSetindex) {
    constSetIndexValue = checkCommonScatterOp.constant;
  }

  auto input = scatterOp.getInputs()[0];
  if (inputValidator(input)) {
    return absl::OkStatus();
  }

  return absl::InvalidArgumentError(
      "Scatter Op is not a constant setindex op.");
}

// TODO: detect batched diagonal tensors
absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp,
                                  mlir::Value *outUpdates,
                                  InputValidatorFn inputValidator) {
  auto status =
      detectConstantSetindexScatterOp(scatterOp, true, inputValidator);
  if (!status.ok())
    return status;

  auto input = scatterOp.getInputs()[0];
  auto inputShape = cast<ShapedType>(input.getType()).getShape();
  // TODO: support the non-square case
  if (inputShape.size() != 2 || inputShape[0] != inputShape[1])
    return absl::InvalidArgumentError("Input is not a diagonal tensor.");

  auto indices = scatterOp.getScatterIndices();
  auto indicesShape = cast<ShapedType>(indices.getType()).getShape();
  if (indicesShape.size() != 2 || indicesShape[0] != inputShape[0] ||
      indicesShape[1] != 2)
    return absl::InvalidArgumentError("Indices are not for a diagonal tensor.");

  auto updates = scatterOp.getUpdates()[0];
  if (cast<RankedTensorType>(updates.getType()).getRank() != 1)
    return absl::InvalidArgumentError("Updates are not a vector.");

  auto scatterDimNumbers = scatterOp.getScatterDimensionNumbers();
  auto validScatterDimNumbers = stablehlo::ScatterDimensionNumbersAttr::get(
      scatterOp.getContext(), ArrayRef<int64_t>(), ArrayRef<int64_t>({0, 1}),
      ArrayRef<int64_t>(), ArrayRef<int64_t>(), ArrayRef<int64_t>({0, 1}), 1);
  if (scatterDimNumbers != validScatterDimNumbers)
    return absl::InvalidArgumentError(
        "Scatter dimension numbers are not valid for a diagonal tensor.");

  auto isIotaLikeTensor = detectIotaLikeTensor(indices);
  if (isIotaLikeTensor) {
    auto iotaLikeTensor = isIotaLikeTensor.value();
    if (iotaLikeTensor.dimension == 0 && isZeroAttr(iotaLikeTensor.start) &&
        isOneAttr(iotaLikeTensor.scale)) {
      *outUpdates = updates;
      return absl::OkStatus();
    }
  }

  return absl::InvalidArgumentError("Not a diagonal tensor.");
}

absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp) {
  mlir::Value updates;
  return detectDiagonalTensor(scatterOp, &updates);
}

absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp,
                                  mlir::Value *outUpdates) {
  return detectDiagonalTensor(scatterOp, outUpdates, [](mlir::Value input) {
    return matchPattern(input, m_AnyZeroFloat()) ||
           matchPattern(input, m_Zero());
  });
}

namespace {

// Helper to get a "one" value for APFloat/APInt
template <typename T> T getOneValue(T example);

template <> APFloat getOneValue<APFloat>(APFloat example) {
  return APFloat(example.getSemantics(), 1);
}

template <> APInt getOneValue<APInt>(APInt example) {
  return APInt(example.getBitWidth(), (int64_t)1, /*isSigned=*/true);
}

// Helper to multiply T by an int64_t index
template <typename T> T multiplyByIndex(T value, int64_t index);

template <> APFloat multiplyByIndex<APFloat>(APFloat value, int64_t index) {
  APFloat indexFloat(value.getSemantics());
  indexFloat.convertFromAPInt(APInt(64, index, /*isSigned=*/true),
                              /*isSigned=*/true, APFloat::rmNearestTiesToEven);
  value.multiply(indexFloat, APFloat::rmNearestTiesToEven);
  return value;
}

template <> APInt multiplyByIndex<APInt>(APInt value, int64_t index) {
  APInt indexInt(value.getBitWidth(), index, /*isSigned=*/true);
  return value * indexInt;
}

// Helper for exact comparison
template <typename T> bool valuesAreEqual(T lhs, T rhs);

template <> bool valuesAreEqual<APFloat>(APFloat lhs, APFloat rhs) {
  return lhs.bitwiseIsEqual(rhs);
}

template <> bool valuesAreEqual<APInt>(APInt lhs, APInt rhs) {
  return lhs == rhs;
}

// Helper to create TypedAttr from APFloat/APInt
template <typename T>
TypedAttr createAttrFromValue(MLIRContext *ctx, Type elemType, T value);

template <>
TypedAttr createAttrFromValue<APFloat>(MLIRContext *ctx, Type elemType,
                                       APFloat value) {
  if (auto floatType = dyn_cast<FloatType>(elemType)) {
    // Convert APFloat to the target semantics if needed
    bool losesInfo = false;
    value.convert(floatType.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                  &losesInfo);
    return FloatAttr::get(floatType, value);
  }
  return nullptr;
}

template <>
TypedAttr createAttrFromValue<APInt>(MLIRContext *ctx, Type elemType,
                                     APInt value) {
  if (auto intType = dyn_cast<IntegerType>(elemType)) {
    // Extend or truncate to match the target bitwidth
    if (value.getBitWidth() != intType.getWidth()) {
      value = value.sextOrTrunc(intType.getWidth());
    }
    return IntegerAttr::get(intType, value);
  }
  return nullptr;
}

template <typename T>
std::optional<IotaLikeTensor>
detectIotaLikeTensorImpl(DenseElementsAttr denseAttr) {
  auto constType = dyn_cast<RankedTensorType>(denseAttr.getType());
  if (!constType) {
    return std::nullopt;
  }
  auto shape = constType.getShape();
  auto elemType = constType.getElementType();
  MLIRContext *ctx = denseAttr.getContext();

  auto strides = computeStrides(shape);

  auto values = denseAttr.getValues<T>();
  int64_t numElements = constType.getNumElements();

  for (int64_t dim = 0; dim < constType.getRank(); dim++) {
    bool isIotaAlongDim = true;
    std::optional<T> detectedStart;
    std::optional<T> detectedScale;

    SmallVector<int64_t> indices;

    for (int64_t idx = 0; idx < numElements && isIotaAlongDim; idx++) {
      linearToMultiIndex(idx, strides, indices);

      T actualValue = values[idx];

      if (!detectedStart) {
        detectedStart = actualValue;
      } else if (!detectedScale && indices[dim] == 1) {
        // Detect scale from the second element along this dimension
        detectedScale = actualValue - detectedStart.value();
        if (detectedScale.value().isZero()) {
          // Scale of 0 means all values are the same, not an iota
          isIotaAlongDim = false;
          break;
        }
      }

      // Compute expected value: start + indices[dim] * scale
      T scale = detectedScale.value_or(getOneValue(actualValue));
      T expectedValue =
          detectedStart.value() + multiplyByIndex(scale, indices[dim]);

      if (!valuesAreEqual(actualValue, expectedValue)) {
        isIotaAlongDim = false;
        break;
      }
    }

    if (isIotaAlongDim && detectedStart) {
      TypedAttr startAttr =
          createAttrFromValue(ctx, elemType, detectedStart.value());
      TypedAttr scaleAttr = createAttrFromValue(
          ctx, elemType,
          detectedScale.value_or(getOneValue(detectedStart.value())));
      return IotaLikeTensor{startAttr, dim, scaleAttr, constType};
    }
  }

  return std::nullopt;
}

} // namespace

bool isZero(mlir::ElementsAttr v) {
  if (auto iface =
          llvm::dyn_cast<mlir::enzyme::AutoDiffTypeInterface>(v.getType())) {
    if (iface.isZeroAttr(v)) {
      return true;
    }
  }

  if (auto denseAttr = dyn_cast<mlir::DenseElementsAttr>(v)) {
    auto type = denseAttr.getElementType();
    if (isa<mlir::FloatType>(type)) {
      for (const auto &apFloat : denseAttr.getValues<llvm::APFloat>()) {
        if (!apFloat.isZero())
          return false;
      }
      return true;
    } else if (isa<mlir::IntegerType>(type)) {
      for (const auto &apInt : denseAttr.getValues<llvm::APInt>()) {
        if (!apInt.isZero())
          return false;
      }
      return true;
    }
  }

  return false;
}

bool isZero(mlir::Value v) {
  if (auto iface =
          llvm::dyn_cast<mlir::enzyme::AutoDiffTypeInterface>(v.getType())) {
    if (iface.isZero(v)) {
      return true;
    }
  }

  mlir::ElementsAttr elementsAttr;
  if (matchPattern(v, m_Constant(&elementsAttr))) {
    return isZero(elementsAttr);
  }

  // Handle sdy.constant if it doesn't match m_Constant
  if (auto sdyConst =
          dyn_cast_if_present<mlir::sdy::ConstantOp>(v.getDefiningOp())) {
    if (auto attr = dyn_cast<mlir::ElementsAttr>(sdyConst.getValue())) {
      return isZero(attr);
    }
  }

  return false;
}

std::optional<IotaLikeTensor>
detectIotaLikeTensor(DenseElementsAttr denseAttr) {
  if (!denseAttr || denseAttr.isSplat()) {
    return std::nullopt;
  }

  auto elemType = denseAttr.getType().getElementType();
  if (isa<FloatType, IntegerType>(elemType)) {
    if (elemType.getIntOrFloatBitWidth() == 1) {
      return std::nullopt;
    }
  }

  if (isa<FloatType>(elemType)) {
    return detectIotaLikeTensorImpl<APFloat>(denseAttr);
  } else if (isa<IntegerType>(elemType)) {
    return detectIotaLikeTensorImpl<APInt>(denseAttr);
  }

  return std::nullopt;
}

namespace {
// The elements of an integer tensor, row-major, each as wide as its type.
using ConstantValues = SmallVector<APInt>;

// A value `evaluateIntegerConstant` computed: its elements, or, when `splat`,
// its one element that every element of it equals.
struct EvaluatedConstant {
  std::shared_ptr<const ConstantValues> values;
  bool splat;
};
} // namespace

// Whether `evaluateIntegerConstant` computes `op` element by element.
static bool isEvaluatedElementwise(Operation *op) {
  return isa<stablehlo::AddOp, stablehlo::SubtractOp, stablehlo::MulOp,
             stablehlo::DivOp, stablehlo::RemOp, stablehlo::AndOp,
             stablehlo::OrOp, stablehlo::XorOp, stablehlo::ShiftLeftOp,
             stablehlo::ShiftRightLogicalOp, stablehlo::ShiftRightArithmeticOp,
             stablehlo::MaxOp, stablehlo::MinOp, stablehlo::NegOp,
             stablehlo::CompareOp, stablehlo::SelectOp, stablehlo::ConvertOp>(
      op);
}

// Whether `evaluateIntegerConstant` computes `op` by moving the elements of
// its one operand.
static bool isEvaluatedMovement(Operation *op) {
  return isa<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp,
             stablehlo::TransposeOp, stablehlo::SliceOp>(op);
}

// The elements of `ty`, each the element of `from` that `source` gives for
// its coordinates.
static ConstantValues
moveConstantElements(const ConstantValues &from, RankedTensorType ty,
                     function_ref<int64_t(ArrayRef<int64_t>)> source) {
  ConstantValues out;
  out.reserve(ty.getNumElements());
  SmallVector<int64_t> coord(ty.getRank(), 0);
  for (int64_t i = 0, e = ty.getNumElements(); i < e; ++i) {
    out.push_back(from[source(coord)]);
    for (int64_t d = ty.getRank() - 1; d >= 0; --d) {
      if (++coord[d] < ty.getDimSize(d))
        break;
      coord[d] = 0;
    }
  }
  return out;
}

// `op` applied to the operands `args`, giving a value of type `ty`, as the
// reference interpreter would compute it; none where its semantics are not
// plain (a divide by zero, a shift past the width, arithmetic on booleans).
static std::optional<ConstantValues>
evaluateConstantOp(Operation *op, RankedTensorType ty,
                   ArrayRef<const ConstantValues *> args) {
  Type elemTy = ty.getElementType();
  unsigned width = elemTy.getIntOrFloatBitWidth();
  bool isBool = width == 1;
  bool isUnsigned = elemTy.isUnsignedInteger();
  int64_t n = ty.getNumElements();

  auto elementwise = [&](auto f) -> std::optional<ConstantValues> {
    ConstantValues out;
    out.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
      std::optional<APInt> r = f(i);
      if (!r)
        return std::nullopt;
      out.push_back(std::move(*r));
    }
    return out;
  };
  auto binary = [&](auto f) -> std::optional<ConstantValues> {
    return elementwise([&](int64_t i) -> std::optional<APInt> {
      return f((*args[0])[i], (*args[1])[i]);
    });
  };
  auto shiftAmount = [&](const APInt &b) -> std::optional<unsigned> {
    if (b.uge(width))
      return std::nullopt;
    return b.getZExtValue();
  };

  if (isBool &&
      isa<stablehlo::AddOp, stablehlo::SubtractOp, stablehlo::MulOp,
          stablehlo::DivOp, stablehlo::RemOp, stablehlo::ShiftLeftOp,
          stablehlo::ShiftRightLogicalOp, stablehlo::ShiftRightArithmeticOp,
          stablehlo::MaxOp, stablehlo::MinOp, stablehlo::NegOp>(op))
    return std::nullopt;

  if (isa<stablehlo::AddOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a + b; });
  if (isa<stablehlo::SubtractOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a - b; });
  if (isa<stablehlo::MulOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a * b; });
  if (isa<stablehlo::DivOp, stablehlo::RemOp>(op)) {
    bool rem = isa<stablehlo::RemOp>(op);
    return binary([&](const APInt &a, const APInt &b) -> std::optional<APInt> {
      if (b.isZero() || (!isUnsigned && a.isMinSignedValue() && b.isAllOnes()))
        return std::nullopt;
      if (isUnsigned)
        return rem ? a.urem(b) : a.udiv(b);
      return rem ? a.srem(b) : a.sdiv(b);
    });
  }
  if (isa<stablehlo::AndOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a & b; });
  if (isa<stablehlo::OrOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a | b; });
  if (isa<stablehlo::XorOp>(op))
    return binary([](const APInt &a, const APInt &b) { return a ^ b; });
  if (isa<stablehlo::ShiftLeftOp>(op))
    return binary([&](const APInt &a, const APInt &b) -> std::optional<APInt> {
      if (auto s = shiftAmount(b))
        return a.shl(*s);
      return std::nullopt;
    });
  if (isa<stablehlo::ShiftRightLogicalOp>(op))
    return binary([&](const APInt &a, const APInt &b) -> std::optional<APInt> {
      if (auto s = shiftAmount(b))
        return a.lshr(*s);
      return std::nullopt;
    });
  if (isa<stablehlo::ShiftRightArithmeticOp>(op))
    return binary([&](const APInt &a, const APInt &b) -> std::optional<APInt> {
      if (auto s = shiftAmount(b))
        return a.ashr(*s);
      return std::nullopt;
    });
  if (isa<stablehlo::MaxOp, stablehlo::MinOp>(op)) {
    bool max = isa<stablehlo::MaxOp>(op);
    return binary([&](const APInt &a, const APInt &b) {
      bool less = isUnsigned ? a.ult(b) : a.slt(b);
      return less == max ? b : a;
    });
  }
  if (isa<stablehlo::NegOp>(op))
    return elementwise(
        [&](int64_t i) -> std::optional<APInt> { return -(*args[0])[i]; });
  if (auto cmp = dyn_cast<stablehlo::CompareOp>(op)) {
    using stablehlo::ComparisonDirection;
    using stablehlo::ComparisonType;
    Type operandTy = getElementTypeOrSelf(cmp.getLhs().getType());
    bool operandBool = operandTy.isInteger(1);
    bool operandUnsigned = operandTy.isUnsignedInteger();
    auto kind =
        operandUnsigned ? ComparisonType::UNSIGNED : ComparisonType::SIGNED;
    auto direction = cmp.getComparisonDirection();
    auto given = cmp.getCompareType();
    if ((given && *given != kind && *given != ComparisonType::NOTYPE) ||
        (operandBool && direction != ComparisonDirection::EQ &&
         direction != ComparisonDirection::NE))
      return std::nullopt;
    return binary([&](const APInt &a, const APInt &b) {
      bool holds;
      switch (direction) {
      case ComparisonDirection::EQ:
        holds = a == b;
        break;
      case ComparisonDirection::NE:
        holds = a != b;
        break;
      case ComparisonDirection::GE:
        holds = operandUnsigned ? a.uge(b) : a.sge(b);
        break;
      case ComparisonDirection::GT:
        holds = operandUnsigned ? a.ugt(b) : a.sgt(b);
        break;
      case ComparisonDirection::LE:
        holds = operandUnsigned ? a.ule(b) : a.sle(b);
        break;
      case ComparisonDirection::LT:
        holds = operandUnsigned ? a.ult(b) : a.slt(b);
        break;
      }
      return APInt(1, holds);
    });
  }
  if (isa<stablehlo::SelectOp>(op)) {
    bool scalarPred = args[0]->size() == 1 && n != 1;
    return elementwise([&](int64_t i) -> std::optional<APInt> {
      return !(*args[0])[scalarPred ? 0 : i].isZero() ? (*args[1])[i]
                                                      : (*args[2])[i];
    });
  }
  if (auto convert = dyn_cast<stablehlo::ConvertOp>(op)) {
    Type fromTy = getElementTypeOrSelf(convert.getOperand().getType());
    bool fromSigned = !fromTy.isUnsignedInteger() && !fromTy.isInteger(1);
    return elementwise([&](int64_t i) -> std::optional<APInt> {
      const APInt &a = (*args[0])[i];
      if (isBool)
        return APInt(1, !a.isZero());
      return fromSigned ? a.sextOrTrunc(width) : a.zextOrTrunc(width);
    });
  }
  if (isa<stablehlo::ReshapeOp>(op))
    return *args[0];
  if (auto bcast = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
    auto operandTy = bcast.getOperand().getType();
    auto strides = computeStrides(operandTy.getShape());
    auto dims = bcast.getBroadcastDimensions();
    return moveConstantElements(*args[0], ty, [&](ArrayRef<int64_t> c) {
      int64_t at = 0;
      for (auto [k, d] : llvm::enumerate(dims))
        if (operandTy.getDimSize(k) != 1)
          at += c[d] * strides[k];
      return at;
    });
  }
  if (auto tr = dyn_cast<stablehlo::TransposeOp>(op)) {
    auto strides = computeStrides(
        cast<RankedTensorType>(tr.getOperand().getType()).getShape());
    auto perm = tr.getPermutation();
    return moveConstantElements(*args[0], ty, [&](ArrayRef<int64_t> c) {
      int64_t at = 0;
      for (auto [i, p] : llvm::enumerate(perm))
        at += c[i] * strides[p];
      return at;
    });
  }
  if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
    auto strides = computeStrides(slice.getOperand().getType().getShape());
    auto starts = slice.getStartIndices();
    auto steps = slice.getStrides();
    return moveConstantElements(*args[0], ty, [&](ArrayRef<int64_t> c) {
      int64_t at = 0;
      for (int64_t d = 0, e = c.size(); d < e; ++d)
        at += (starts[d] + c[d] * steps[d]) * strides[d];
      return at;
    });
  }
  if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
    auto operandTy = cast<RankedTensorType>(pad.getOperand().getType());
    auto strides = computeStrides(operandTy.getShape());
    auto low = pad.getEdgePaddingLow();
    auto interior = pad.getInteriorPadding();
    // the padding value, after the operand's elements
    ConstantValues from = *args[0];
    int64_t padding = from.size();
    from.push_back((*args[1])[0]);
    return moveConstantElements(from, ty, [&](ArrayRef<int64_t> c) {
      int64_t at = 0;
      for (int64_t d = 0, e = c.size(); d < e; ++d) {
        // the operand's elements are `interior + 1` apart from `low` on,
        // which crops the operand when it is negative
        int64_t offset = c[d] - low[d], step = interior[d] + 1;
        if (offset < 0 || offset % step != 0 ||
            offset / step >= operandTy.getDimSize(d))
          return padding;
        at += offset / step * strides[d];
      }
      return at;
    });
  }
  auto cat = cast<stablehlo::ConcatenateOp>(op);
  int64_t dim = cat.getDimension();
  ConstantValues out;
  out.reserve(n);
  // Row-major, the result is each operand's run along `dim` in turn, for
  // each coordinate of the dimensions before it.
  int64_t outer = 1;
  for (int64_t d = 0; d < dim; ++d)
    outer *= ty.getDimSize(d);
  for (int64_t o = 0; o < outer; ++o)
    for (auto [arg, operand] : llvm::zip_equal(args, cat.getInputs())) {
      int64_t run =
          cast<RankedTensorType>(operand.getType()).getNumElements() / outer;
      out.append(arg->begin() + o * run, arg->begin() + (o + 1) * run);
    }
  return out;
}

static std::optional<EvaluatedConstant>
evaluateIntegerConstantImpl(Value v, int64_t maxElements, bool iotas,
                            DenseMap<Value, EvaluatedConstant> &memo,
                            unsigned depth) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty || !ty.hasStaticShape() || !isa<IntegerType>(ty.getElementType()) ||
      depth > 32)
    return std::nullopt;
  if (auto found = memo.find(v); found != memo.end())
    return found->second;
  Operation *op = v.getDefiningOp();
  if (!op || op->getNumResults() != 1)
    return std::nullopt;

  auto fits = [&](RankedTensorType t) {
    return t.getNumElements() <= maxElements;
  };
  auto scalarTy = RankedTensorType::get({}, ty.getElementType());
  std::optional<ConstantValues> values;
  bool splat = false;
  DenseElementsAttr attr;
  if (matchPattern(v, m_Constant(&attr))) {
    if (attr.isSplat()) {
      values.emplace({attr.getSplatValue<APInt>()});
      splat = true;
    } else if (fits(ty)) {
      values.emplace(attr.getValues<APInt>());
    }
  } else if (auto iota = dyn_cast<stablehlo::IotaOp>(op)) {
    if (iotas && fits(ty)) {
      unsigned width = ty.getElementType().getIntOrFloatBitWidth();
      int64_t dim = iota.getIotaDimension();
      int64_t stride = computeStrides(ty.getShape())[dim];
      values.emplace();
      values->reserve(ty.getNumElements());
      for (int64_t i = 0, e = ty.getNumElements(); i < e; ++i)
        values->push_back(APInt(width, (i / stride) % ty.getDimSize(dim),
                                /*isSigned=*/false, /*implicitTrunc=*/true));
    }
  } else if (isEvaluatedElementwise(op) || isEvaluatedMovement(op) ||
             isa<stablehlo::ConcatenateOp, stablehlo::PadOp>(op)) {
    SmallVector<EvaluatedConstant> args;
    splat = true;
    for (Value operand : op->getOperands()) {
      auto arg = evaluateIntegerConstantImpl(operand, maxElements, iotas, memo,
                                             depth + 1);
      if (!arg)
        return std::nullopt;
      splat &= arg->splat;
      args.push_back(*arg);
    }
    if (splat) {
      // one element, whatever the shape: moving it gives itself, a
      // concatenation of one value is it, as is a pad of it with itself, the
      // rest act on it alone
      if (isEvaluatedMovement(op)) {
        values = *args[0].values;
      } else if (isa<stablehlo::ConcatenateOp, stablehlo::PadOp>(op)) {
        if (llvm::all_of(args, [&](const EvaluatedConstant &arg) {
              return (*arg.values)[0] == (*args[0].values)[0];
            }))
          values = *args[0].values;
        else
          splat = false;
      } else {
        SmallVector<const ConstantValues *> in;
        for (const EvaluatedConstant &arg : args)
          in.push_back(arg.values.get());
        values = evaluateConstantOp(op, scalarTy, in);
        if (!values)
          return std::nullopt;
      }
    }
    if (!splat && fits(ty)) {
      SmallVector<ConstantValues> expanded;
      // `in` points into `expanded`, so it must not grow past its reservation
      expanded.reserve(args.size());
      SmallVector<const ConstantValues *> in;
      for (auto [arg, operand] : llvm::zip_equal(args, op->getOperands())) {
        auto operandTy = cast<RankedTensorType>(operand.getType());
        if (!arg.splat) {
          in.push_back(arg.values.get());
          continue;
        }
        if (!fits(operandTy))
          return std::nullopt;
        expanded.emplace_back(operandTy.getNumElements(), (*arg.values)[0]);
        in.push_back(&expanded.back());
      }
      values = evaluateConstantOp(op, ty, in);
    }
  }
  if (!values)
    return std::nullopt;
  return memo
      .try_emplace(v, EvaluatedConstant{std::make_shared<const ConstantValues>(
                                            std::move(*values)),
                                        splat})
      .first->second;
}

std::optional<DenseElementsAttr>
evaluateIntegerConstant(Value v, int64_t maxElements, bool iotas) {
  DenseMap<Value, EvaluatedConstant> memo;
  auto value = evaluateIntegerConstantImpl(v, maxElements, iotas, memo, 0);
  if (!value)
    return std::nullopt;
  // one element given for every one is a splat
  return DenseElementsAttr::get(cast<ShapedType>(v.getType()),
                                ArrayRef<APInt>(*value->values));
}

std::optional<IotaLikeTensor> detectIotaLikeTensor(mlir::Value tensor) {
  if (!tensor) {
    return std::nullopt;
  }
  auto tensorType = dyn_cast<RankedTensorType>(tensor.getType());
  if (!tensorType ||
      !isa<mlir::IntegerType, mlir::FloatType>(tensorType.getElementType())) {
    return std::nullopt;
  }

  struct ChainItem {
    mlir::Operation *op;
    TypedAttr offset; // only populated for AddOp/SubtractOp (nullptr otherwise)
    TypedAttr scale;  // only populated for MulOp (nullptr otherwise)
    // For SubtractOp: true when the constant is the lhs (`c - x`), which
    // negates the progression in addition to offsetting it.
    bool constantLhs = false;
  };

  // Build a chain of operations from startOp to the base case
  SmallVector<ChainItem> chain;
  llvm::DenseSet<mlir::Operation *> visited;
  mlir::Operation *currentOp = tensor.getDefiningOp();

  // Traverse to find base case
  while (currentOp && !visited.contains(currentOp)) {
    visited.insert(currentOp);

    // check if we found a base case
    if (isa<stablehlo::IotaOp, stablehlo::ConstantOp>(currentOp)) {
      chain.push_back({currentOp, nullptr, nullptr});
      break;
    }

    // navigate to the next op. If any unsupported intermediate op is found,
    // then return std::nullopt
    auto nextOp =
        llvm::TypeSwitch<Operation *, Operation *>(currentOp)
            .Case<stablehlo::TransposeOp, stablehlo::ReshapeOp>([&](auto op) {
              chain.push_back({currentOp, nullptr, nullptr});
              return op.getOperand().getDefiningOp();
            })
            .Case<stablehlo::BroadcastInDimOp>(
                [&](auto broadcastOp) -> Operation * {
                  chain.push_back({currentOp, nullptr, nullptr});
                  return broadcastOp.getOperand().getDefiningOp();
                })
            .Case<stablehlo::ConvertOp>([&](auto convertOp) -> Operation * {
              auto elemType = cast<TensorType>(convertOp.getOperand().getType())
                                  .getElementType();
              if (!isa<mlir::IntegerType, mlir::FloatType>(elemType)) {
                return nullptr;
              }
              chain.push_back({currentOp, nullptr, nullptr});
              return convertOp.getOperand().getDefiningOp();
            })
            .Case<stablehlo::AddOp>([&](auto addOp) -> Operation * {
              SplatElementsAttr rhsAttr, lhsAttr;
              if (matchPattern(addOp.getRhs(), m_Constant(&rhsAttr))) {
                chain.push_back(
                    {currentOp, rhsAttr.getSplatValue<TypedAttr>(), nullptr});
                return addOp.getLhs().getDefiningOp();
              } else if (matchPattern(addOp.getLhs(), m_Constant(&lhsAttr))) {
                chain.push_back(
                    {currentOp, lhsAttr.getSplatValue<TypedAttr>(), nullptr});
                return addOp.getRhs().getDefiningOp();
              }
              return nullptr;
            })
            .Case<stablehlo::SubtractOp>([&](auto subOp) -> Operation * {
              SplatElementsAttr rhsAttr, lhsAttr;
              if (matchPattern(subOp.getRhs(), m_Constant(&rhsAttr))) {
                chain.push_back(
                    {currentOp, rhsAttr.getSplatValue<TypedAttr>(), nullptr});
                return subOp.getLhs().getDefiningOp();
              } else if (matchPattern(subOp.getLhs(), m_Constant(&lhsAttr))) {
                chain.push_back({currentOp, lhsAttr.getSplatValue<TypedAttr>(),
                                 nullptr,
                                 /*constantLhs=*/true});
                return subOp.getRhs().getDefiningOp();
              }
              return nullptr;
            })
            .Case<stablehlo::NegOp>([&](auto negOp) -> Operation * {
              chain.push_back({currentOp, nullptr, nullptr});
              return negOp.getOperand().getDefiningOp();
            })
            .Case<stablehlo::MulOp>([&](auto mulOp) -> Operation * {
              SplatElementsAttr rhsAttr, lhsAttr;
              if (matchPattern(mulOp.getRhs(), m_Constant(&rhsAttr))) {
                chain.push_back(
                    {currentOp, nullptr, rhsAttr.getSplatValue<TypedAttr>()});
                return mulOp.getLhs().getDefiningOp();
              } else if (matchPattern(mulOp.getLhs(), m_Constant(&lhsAttr))) {
                chain.push_back(
                    {currentOp, nullptr, lhsAttr.getSplatValue<TypedAttr>()});
                return mulOp.getRhs().getDefiningOp();
              }
              return nullptr;
            })
            .Default([](Operation *) -> Operation * { return nullptr; });

    if (!nextOp)
      return std::nullopt;

    currentOp = nextOp;
  }

  if (chain.empty()) {
    return std::nullopt;
  }

  // process the base case
  IotaLikeTensor result;
  MLIRContext *ctx = tensor.getContext();

  auto baseCaseResult =
      llvm::TypeSwitch<Operation *, std::optional<IotaLikeTensor>>(
          chain.back().op)
          .Case<stablehlo::IotaOp>(
              [&](auto iotaOp) -> std::optional<IotaLikeTensor> {
                auto iotaType =
                    cast<RankedTensorType>(iotaOp.getResult().getType());
                auto iotaDim = static_cast<int64_t>(iotaOp.getIotaDimension());
                auto elemType = iotaType.getElementType();
                TypedAttr zeroAttr = createAttrFromDouble(ctx, elemType, 0.0);
                TypedAttr oneAttr = createAttrFromDouble(ctx, elemType, 1.0);
                return IotaLikeTensor{zeroAttr, iotaDim, oneAttr, iotaType};
              })
          .Case<stablehlo::ConstantOp>(
              [&](auto constantOp) -> std::optional<IotaLikeTensor> {
                auto denseAttr =
                    dyn_cast<DenseElementsAttr>(constantOp.getValue());
                return detectIotaLikeTensor(denseAttr);
              })
          .Default([](Operation *) -> std::optional<IotaLikeTensor> {
            return std::nullopt;
          });

  if (!baseCaseResult)
    return std::nullopt;
  result = *baseCaseResult;

  // traverse the chain in reverse order
  for (int64_t i = chain.size() - 2; i >= 0; i--) {
    auto item = chain[i];

    auto success =
        llvm::TypeSwitch<Operation *, bool>(item.op)
            .Case<stablehlo::ConvertOp>([&](auto) {
              auto newElemType =
                  cast<TensorType>(item.op->getResult(0).getType())
                      .getElementType();
              auto startVal = getDoubleFromAttr(result.start);
              auto scaleVal = getDoubleFromAttr(result.scale);
              if (!startVal || !scaleVal)
                return false;
              result.start = createAttrFromDouble(ctx, newElemType, *startVal);
              result.scale = createAttrFromDouble(ctx, newElemType, *scaleVal);
              return true;
            })
            .Case<stablehlo::TransposeOp>([&](auto transposeOp) {
              auto permutation = transposeOp.getPermutation();
              for (int64_t idx = 0;
                   idx < static_cast<int64_t>(permutation.size()); idx++) {
                if (permutation[idx] == result.dimension) {
                  result.dimension = idx;
                  break;
                }
              }
              return true;
            })
            .Case<stablehlo::ReshapeOp>([&](auto reshapeOp) {
              auto inputType = reshapeOp.getOperand().getType();
              auto outputType = reshapeOp.getType();
              if (!inputType.hasStaticShape() || !outputType.hasStaticShape() ||
                  result.dimension < 0 ||
                  result.dimension >= inputType.getRank())
                return false;

              auto inputShape = inputType.getShape();
              auto outputShape = outputType.getShape();
              if (llvm::is_contained(inputShape, 0) ||
                  llvm::is_contained(outputShape, 0))
                return false;

              // At a linear position p, the iota coordinate is
              // (p / stride) % extent. Reshaping preserves it when both the
              // extent and the product of trailing dimensions stay the same.
              // Other dimensions may be regrouped, including inserting or
              // removing unit dimensions, but the varying axis cannot split
              // or merge with another axis.
              int64_t inputStride = 1;
              for (int64_t size : inputShape.drop_front(result.dimension + 1))
                if (llvm::MulOverflow(inputStride, size, inputStride))
                  return false;

              int64_t outputStride = 1;
              for (int64_t dim = outputType.getRank() - 1; dim >= 0; --dim) {
                if (outputShape[dim] == inputShape[result.dimension] &&
                    outputStride == inputStride) {
                  result.dimension = dim;
                  return true;
                }
                if (llvm::MulOverflow(outputStride, outputShape[dim],
                                      outputStride))
                  return false;
              }
              return false;
            })
            .Case<stablehlo::BroadcastInDimOp>([&](auto broadcastOp) {
              auto broadcastDims = broadcastOp.getBroadcastDimensions();
              if (result.dimension >= 0 &&
                  result.dimension <
                      static_cast<int64_t>(broadcastDims.size())) {
                result.dimension = broadcastDims[result.dimension];
                return true;
              }
              return false;
            })
            .Case<stablehlo::AddOp>([&](auto) {
              auto startVal = getDoubleFromAttr(result.start);
              auto offsetVal = getDoubleFromAttr(item.offset);
              if (!startVal || !offsetVal)
                return false;
              auto elemType = result.start.getType();
              result.start =
                  createAttrFromDouble(ctx, elemType, *startVal + *offsetVal);
              return true;
            })
            .Case<stablehlo::SubtractOp>([&](auto) {
              auto startVal = getDoubleFromAttr(result.start);
              auto scaleVal = getDoubleFromAttr(result.scale);
              auto offsetVal = getDoubleFromAttr(item.offset);
              if (!startVal || !scaleVal || !offsetVal)
                return false;
              auto elemType = result.start.getType();
              if (item.constantLhs) {
                // c - (start + scale * i) = (c - start) + (-scale) * i
                result.start =
                    createAttrFromDouble(ctx, elemType, *offsetVal - *startVal);
                result.scale = createAttrFromDouble(ctx, elemType, -*scaleVal);
              } else {
                result.start =
                    createAttrFromDouble(ctx, elemType, *startVal - *offsetVal);
              }
              return true;
            })
            .Case<stablehlo::NegOp>([&](auto) {
              auto startVal = getDoubleFromAttr(result.start);
              auto scaleVal = getDoubleFromAttr(result.scale);
              if (!startVal || !scaleVal)
                return false;
              auto elemType = result.start.getType();
              result.start = createAttrFromDouble(ctx, elemType, -*startVal);
              result.scale = createAttrFromDouble(ctx, elemType, -*scaleVal);
              return true;
            })
            .Case<stablehlo::MulOp>([&](auto) {
              auto startVal = getDoubleFromAttr(result.start);
              auto scaleVal = getDoubleFromAttr(result.scale);
              auto mulVal = getDoubleFromAttr(item.scale);
              if (!startVal || !scaleVal || !mulVal)
                return false;
              auto elemType = result.start.getType();
              result.start =
                  createAttrFromDouble(ctx, elemType, *startVal * *mulVal);
              result.scale =
                  createAttrFromDouble(ctx, elemType, *scaleVal * *mulVal);
              return true;
            })
            .Default([](Operation *) {
              assert(false && "reached unreachable case...");
              return false;
            });

    if (!success)
      return std::nullopt;
  }

  result.tensorType = cast<RankedTensorType>(tensor.getType());
  return result;
}

namespace {

struct PaddingResult {
  SmallVector<int64_t> lowPadding;
  SmallVector<int64_t> highPadding;
  Attribute paddingValueAttr;
  int64_t totalPaddingElements = 0;
};

template <typename T>
std::optional<PaddedTensor> detectPaddedTensorImpl(DenseElementsAttr attr) {
  auto tensorType = cast<RankedTensorType>(attr.getType());
  auto shape = tensorType.getShape();
  int64_t rank = tensorType.getRank();

  auto elemType = tensorType.getElementType();
  auto strides = computeStrides(shape);
  int64_t numElements = tensorType.getNumElements();

  auto values = attr.getValues<T>();

  // Generic helper to detect padding using a specific padding value
  // Optimized O(numElements * rank) algorithm: single pass to find
  // min/max non-padding indices per dimension
  auto detectPaddingWithValue = [&](T paddingVal) -> PaddingResult {
    PaddingResult result;
    result.lowPadding.resize(rank, 0);
    result.highPadding.resize(rank, 0);
    result.paddingValueAttr = makeAttr(elemType, paddingVal);

    // Track the min and max non-padding index for each dimension
    SmallVector<int64_t> minNonPadIdx(rank);
    SmallVector<int64_t> maxNonPadIdx(rank);
    for (int64_t dim = 0; dim < rank; dim++) {
      minNonPadIdx[dim] = shape[dim]; // Initialize to beyond max valid index
      maxNonPadIdx[dim] = -1;         // Initialize to before min valid index
    }

    // Single pass through all elements
    SmallVector<int64_t> indices;
    for (int64_t linearIdx = 0; linearIdx < numElements; linearIdx++) {
      if (values[linearIdx] != paddingVal) {
        // This element is NOT padding - update min/max for all dimensions
        linearToMultiIndex(linearIdx, strides, indices);
        for (int64_t dim = 0; dim < rank; dim++) {
          minNonPadIdx[dim] = std::min(minNonPadIdx[dim], indices[dim]);
          maxNonPadIdx[dim] = std::max(maxNonPadIdx[dim], indices[dim]);
        }
      }
    }

    // Convert min/max non-padding indices to low/high padding amounts
    for (int64_t dim = 0; dim < rank; dim++) {
      if (maxNonPadIdx[dim] < 0) {
        // All elements are padding in this dimension (entire tensor is padding)
        result.lowPadding[dim] = shape[dim];
        result.highPadding[dim] = 0;
      } else {
        result.lowPadding[dim] = minNonPadIdx[dim];
        result.highPadding[dim] = shape[dim] - 1 - maxNonPadIdx[dim];
      }
    }

    // Calculate total padding elements saved
    int64_t innerElements = 1;
    for (int64_t dim = 0; dim < rank; dim++) {
      innerElements *=
          shape[dim] - result.lowPadding[dim] - result.highPadding[dim];
    }
    result.totalPaddingElements = numElements - innerElements;

    return result;
  };

  // Try both first element and last element as potential padding values
  // and pick the one that gives maximum padding
  auto resultFirst = detectPaddingWithValue(values[0]);
  auto resultLast = detectPaddingWithValue(values[numElements - 1]);
  PaddingResult bestResult =
      (resultLast.totalPaddingElements > resultFirst.totalPaddingElements)
          ? std::move(resultLast)
          : std::move(resultFirst);

  auto &lowPadding = bestResult.lowPadding;
  auto &highPadding = bestResult.highPadding;
  auto &paddingValueAttr = bestResult.paddingValueAttr;

  // Check if we found any padding at all
  bool hasPadding = false;
  for (int64_t dim = 0; dim < rank; dim++) {
    if (lowPadding[dim] > 0 || highPadding[dim] > 0) {
      hasPadding = true;
      break;
    }
  }

  if (!hasPadding) {
    return std::nullopt;
  }

  // Calculate the inner tensor shape
  SmallVector<int64_t> innerShape(rank);
  for (int64_t dim = 0; dim < rank; dim++) {
    innerShape[dim] = shape[dim] - lowPadding[dim] - highPadding[dim];
    if (innerShape[dim] <= 0) {
      return std::nullopt;
    }
  }

  // Calculate number of elements in inner tensor
  int64_t innerNumElements = 1;
  for (int64_t dim = 0; dim < rank; dim++) {
    innerNumElements *= innerShape[dim];
  }

  // Ensure we're actually saving something substantial
  if (innerNumElements * 2 >= numElements) {
    return std::nullopt;
  }

  auto innerStrides = computeStrides(innerShape);

  auto innerTensorType = RankedTensorType::get(innerShape, elemType);

  SmallVector<T> innerValues;
  innerValues.reserve(innerNumElements);

  for (int64_t innerLinear = 0; innerLinear < innerNumElements; innerLinear++) {
    SmallVector<int64_t> innerIndices;
    linearToMultiIndex(innerLinear, innerStrides, innerIndices);

    SmallVector<int64_t> origIndices(rank);
    for (int64_t d = 0; d < rank; d++) {
      origIndices[d] = innerIndices[d] + lowPadding[d];
    }

    int64_t origLinear = multiToLinearIndex(origIndices, strides);
    innerValues.push_back(values[origLinear]);
  }

  auto innerTensorAttr =
      DenseElementsAttr::get(innerTensorType, ArrayRef<T>(innerValues));

  PaddedTensor result;
  result.innerTensorAttr = innerTensorAttr;
  result.paddingValue = paddingValueAttr;
  result.lowPadding = std::move(lowPadding);
  result.highPadding = std::move(highPadding);
  result.resultType = cast<RankedTensorType>(tensorType);
  return result;
}

} // namespace

std::optional<PaddedTensor> detectPaddedTensor(DenseElementsAttr attr) {
  if (!attr || attr.isSplat()) {
    return std::nullopt;
  }

  auto tensorType = attr.getType();
  int64_t rank = tensorType.getRank();

  if (rank == 0) {
    return std::nullopt;
  }

  auto elemType = tensorType.getElementType();
  if (isa<FloatType>(elemType)) {
    return detectPaddedTensorImpl<APFloat>(attr);
  } else if (isa<IntegerType>(elemType)) {
    return detectPaddedTensorImpl<APInt>(attr);
  }

  return std::nullopt;
}

bool allAccessesAreOnMainDiagonalPostReshape(stablehlo::ReshapeOp op,
                                             stablehlo::SliceOp sliceOp) {
  auto reshapeInTy = cast<RankedTensorType>(op.getOperand().getType());
  auto reshapeOutTy = cast<RankedTensorType>(op.getType());

  if (reshapeOutTy.getRank() != 1 ||
      reshapeInTy.getRank() != 2) // [M, N] -> [M * N] vector
    return false;

  auto M = reshapeInTy.getDimSize(0);
  auto N = reshapeInTy.getDimSize(1);
  auto diagLen = std::min(M, N);
  auto diagStride = N + 1;

  int64_t start = sliceOp.getStartIndices()[0];
  int64_t limit = sliceOp.getLimitIndices()[0];
  int64_t stride = sliceOp.getStrides()[0];

  if (stride % diagStride != 0)
    return false;

  // start can be on any of the diagonal elements
  if (start % diagStride != 0)
    return false;

  if (limit > M * N)
    return false; // technically this is illegal

  // sanity check
  int64_t count = (limit - start + stride - 1) / stride;
  if (count <= 0 || count > diagLen)
    return false;

  return true;
}

bool allAccessesAreOnMainDiagonalPostReshape(
    stablehlo::ReshapeOp op, Operation *user,
    llvm::SetVector<Operation *> &opsToReplace) {
  if (auto sliceOp = dyn_cast<stablehlo::SliceOp>(user)) {
    if (allAccessesAreOnMainDiagonalPostReshape(op, sliceOp)) {
      opsToReplace.insert(sliceOp);
      return true;
    }
    return false;
  }
  return false;
}

bool allAccessesAreOnMainDiagonal(Operation *op,
                                  llvm::SetVector<Operation *> &opsToReplace) {
  if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(op)) {
    return allAccessesAreOnMainDiagonal(reshapeOp, opsToReplace);
  } else if (auto gatherOp = dyn_cast<stablehlo::GatherOp>(op)) {
    return allAccessesAreOnMainDiagonal(gatherOp, opsToReplace);
  }
  return false;
}

bool allAccessesAreOnMainDiagonal(stablehlo::ReshapeOp op,
                                  llvm::SetVector<Operation *> &opsToReplace) {
  auto reshapeInTy = cast<RankedTensorType>(op.getOperand().getType());
  if (reshapeInTy.getRank() != 2) // [M, N] matrix
    return false;                 // quick exit

  llvm::SmallPtrSet<Operation *, 4> seenOps;
  for (auto user : op->getUsers()) {
    if (seenOps.count(user))
      continue;

    if (!allAccessesAreOnMainDiagonalPostReshape(op, user, opsToReplace))
      return false;

    seenOps.insert(user);
  }

  return true;
}

bool allAccessesAreOnMainDiagonal(stablehlo::GatherOp op,
                                  llvm::SetVector<Operation *> &opsToReplace) {
  return false; // TODO: implement this where we are doing gather with iota
}

std::optional<std::pair<int64_t, int64_t>> getConstantRange(Value v) {
  if (auto c = getConstantIntValue(v))
    return std::make_pair(*c, *c);
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Operation *owner = arg.getOwner()->getParentOp();
    std::optional<int64_t> lb, ub, step;
    if (auto forOp = dyn_cast_or_null<scf::ForOp>(owner);
        forOp && forOp.getInductionVar() == v) {
      lb = getConstantIntValue(forOp.getLowerBound());
      ub = getConstantIntValue(forOp.getUpperBound());
      step = getConstantIntValue(forOp.getStep());
    } else if (auto par = dyn_cast_or_null<scf::ParallelOp>(owner);
               par && arg.getArgNumber() < par.getNumLoops()) {
      unsigned i = arg.getArgNumber();
      lb = getConstantIntValue(par.getLowerBound()[i]);
      ub = getConstantIntValue(par.getUpperBound()[i]);
      step = getConstantIntValue(par.getStep()[i]);
    }
    if (lb && ub && step) {
      if (*step <= 0 || *ub <= *lb)
        return std::nullopt;
      return std::make_pair(*lb, *lb + (*ub - 1 - *lb) / *step * *step);
    }
  }
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>())
    return getConstantRange(cast.getIn());
  if (auto cast = v.getDefiningOp<arith::IndexCastUIOp>())
    return getConstantRange(cast.getIn());
  if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
    return getConstantRange(ext.getIn());
  if (auto ext = v.getDefiningOp<arith::ExtUIOp>()) {
    auto range = getConstantRange(ext.getIn());
    if (range && range->first >= 0)
      return range;
    return std::nullopt;
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    auto l = getConstantRange(add.getLhs()), r = getConstantRange(add.getRhs());
    if (!l || !r)
      return std::nullopt;
    return std::make_pair(l->first + r->first, l->second + r->second);
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto l = getConstantRange(sub.getLhs()), r = getConstantRange(sub.getRhs());
    if (!l || !r)
      return std::nullopt;
    return std::make_pair(l->first - r->second, l->second - r->first);
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    auto l = getConstantRange(mul.getLhs()), r = getConstantRange(mul.getRhs());
    if (!l || !r || (l->first != l->second && r->first != r->second))
      return std::nullopt;
    if (r->first != r->second)
      std::swap(l, r);
    int64_t c = r->first;
    return std::make_pair(std::min(l->first * c, l->second * c),
                          std::max(l->first * c, l->second * c));
  }
  if (auto forOp = affine::getForInductionVarOwner(v)) {
    if (!forOp.hasConstantBounds() ||
        forOp.getConstantUpperBound() <= forOp.getConstantLowerBound())
      return std::nullopt;
    return std::make_pair(forOp.getConstantLowerBound(),
                          forOp.getConstantUpperBound() - 1);
  }
  if (auto par = affine::getAffineParallelInductionVarOwner(v)) {
    unsigned i = cast<BlockArgument>(v).getArgNumber();
    AffineMap lb = par.getLowerBoundMap(i), ub = par.getUpperBoundMap(i);
    if (!lb.isSingleConstant() || !ub.isSingleConstant() ||
        ub.getSingleConstantResult() <= lb.getSingleConstantResult())
      return std::nullopt;
    return std::make_pair(lb.getSingleConstantResult(),
                          ub.getSingleConstantResult() - 1);
  }
  return std::nullopt;
}

std::optional<std::pair<int64_t, int64_t>>
getConstantRange(AffineMap map, ValueRange operands) {
  if (map.getNumResults() != 1)
    return std::nullopt;
  SmallVector<int64_t> flat;
  if (failed(getFlattenedAffineExpr(map.getResult(0), map.getNumDims(),
                                    map.getNumSymbols(), &flat)) ||
      flat.size() != operands.size() + 1)
    return std::nullopt;
  int64_t lo = flat.back(), hi = flat.back();
  for (auto [coef, operand] :
       llvm::zip_equal(ArrayRef(flat).drop_back(), operands)) {
    if (coef == 0)
      continue;
    auto range = getConstantRange(operand);
    if (!range)
      return std::nullopt;
    lo += std::min(coef * range->first, coef * range->second);
    hi += std::max(coef * range->first, coef * range->second);
  }
  return std::make_pair(lo, hi);
}

void privatizeSharedMemory(RewriterBase &rewriter, Operation *root,
                           Block *blockBody,
                           SymbolTableCollection &symbolTables) {
  OpBuilder::InsertionGuard guard(rewriter);
  llvm::StringMap<memref::AllocaOp> allocas;
  root->walk([&](LLVM::AddressOfOp addressOf) {
    auto ptrType = cast<LLVM::LLVMPointerType>(addressOf.getType());
    if (ptrType.getAddressSpace() != 3)
      return;
    LLVM::GlobalOp global = addressOf.getGlobal(symbolTables);
    if (!global)
      return;

    memref::AllocaOp &alloca = allocas[global.getName()];
    if (!alloca) {
      // Arrays of arrays become the dimensions of the memref.
      SmallVector<int64_t> shape;
      Type elementType = global.getGlobalType();
      while (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(elementType)) {
        shape.push_back(arrayType.getNumElements());
        elementType = arrayType.getElementType();
      }
      rewriter.setInsertionPointToStart(blockBody);
      alloca = memref::AllocaOp::create(rewriter, addressOf.getLoc(),
                                        MemRefType::get(shape, elementType));
      if (std::optional<uint64_t> alignment = global.getAlignment())
        alloca.setAlignment(*alignment);
    }
    rewriter.setInsertionPoint(addressOf);
    rewriter.replaceOpWithNewOp<enzymexla::Memref2PointerOp>(addressOf, ptrType,
                                                             alloca);
  });
}

namespace {

/// Path-sensitive range constraint on an integer tensor value `var` pushed when
/// descending into `stablehlo.select` arms. Non-scalar constraints only hold at
/// the same `laneEpoch` (bumping `laneEpoch` across lane-rearranging ops keeps
/// nested vector selects inside e.g. `reverse` precise while blocking outer
/// vector constraints from leaking across the rearrangement).
struct IntegerRangeConstraint {
  Value var;
  llvm::APSInt lo;
  llvm::APSInt hi;
  bool isScalar;
  unsigned laneEpoch;
  const IntegerRangeConstraint *prev = nullptr;
};

bool compareSignednessMatches(std::optional<stablehlo::ComparisonType> cmpType,
                              bool isUns) {
  if (!cmpType || *cmpType == stablehlo::ComparisonType::NOTYPE)
    return true;
  return isUns ? (*cmpType == stablehlo::ComparisonType::UNSIGNED)
               : (*cmpType == stablehlo::ComparisonType::SIGNED);
}

/// If `arg` is the scalar induction variable of a simple counting
/// `stablehlo.while` loop (`arg = init`, body returns `arg +/- c`, cond
/// compares `arg` to constant `limit` with no wraparound), returns its
/// inclusive `[lo, hi]` range inside the loop body.
std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getWhileInductionVarRange(BlockArgument arg, IntegerType ety) {
  auto ty = dyn_cast<RankedTensorType>(arg.getType());
  if (!ty || ty.getRank() != 0)
    return std::nullopt;
  Block *bodyBlock = arg.getOwner();
  auto whileOp = dyn_cast_or_null<stablehlo::WhileOp>(bodyBlock->getParentOp());
  if (!whileOp || &whileOp.getBody().front() != bodyBlock)
    return std::nullopt;

  unsigned width = ety.getWidth();
  bool isUns = isUnsignedOrBool(ety);
  unsigned argIdx = arg.getArgNumber();

  SplatElementsAttr initAttr;
  if (!matchPattern(whileOp->getOperand(argIdx), m_Constant(&initAttr)))
    return std::nullopt;
  llvm::APSInt start(initAttr.getSplatValue<APInt>(), isUns);

  auto bodyRet =
      dyn_cast_or_null<stablehlo::ReturnOp>(bodyBlock->getTerminator());
  if (!bodyRet || argIdx >= bodyRet.getNumOperands())
    return std::nullopt;
  Operation *stepOp = bodyRet.getOperand(argIdx).getDefiningOp();
  if (!stepOp)
    return std::nullopt;

  // Decode `arg + step` / `arg - step` into direction (`isDec`) and positive
  // magnitude `mag`.
  bool isDec = false;
  SplatElementsAttr stepAttr;
  if (auto addOp = dyn_cast<stablehlo::AddOp>(stepOp)) {
    if (addOp.getLhs() == arg)
      matchPattern(addOp.getRhs(), m_Constant(&stepAttr));
    else if (addOp.getRhs() == arg)
      matchPattern(addOp.getLhs(), m_Constant(&stepAttr));
  } else if (auto subOp = dyn_cast<stablehlo::SubtractOp>(stepOp)) {
    if (subOp.getLhs() == arg) {
      matchPattern(subOp.getRhs(), m_Constant(&stepAttr));
      isDec = true;
    }
  }
  if (!stepAttr)
    return std::nullopt;
  APInt mag = stepAttr.getSplatValue<APInt>();
  if (mag.isZero())
    return std::nullopt;
  if (!isUns && mag.isNegative()) {
    if (mag.isMinSignedValue())
      return std::nullopt;
    isDec = !isDec;
    mag = -mag;
  }

  Block &condBlock = whileOp.getCond().front();
  auto condRet =
      dyn_cast_or_null<stablehlo::ReturnOp>(condBlock.getTerminator());
  if (!condRet || condRet.getNumOperands() != 1)
    return std::nullopt;
  auto cmp = condRet.getOperand(0).getDefiningOp<stablehlo::CompareOp>();
  if (!cmp || !compareSignednessMatches(cmp.getCompareType(), isUns))
    return std::nullopt;

  Value condArg = condBlock.getArgument(argIdx);
  SplatElementsAttr limitAttr;
  auto dir = cmp.getComparisonDirection();
  if (cmp.getLhs() == condArg &&
      matchPattern(cmp.getRhs(), m_Constant(&limitAttr))) {
    // Keep `dir`.
  } else if (cmp.getRhs() == condArg &&
             matchPattern(cmp.getLhs(), m_Constant(&limitAttr))) {
    dir = mlir::stablehlo::reversedComparisonDirection(dir);
  } else {
    return std::nullopt;
  }

  llvm::APSInt limit(limitAttr.getSplatValue<APInt>(), isUns);
  llvm::APSInt tMin = llvm::APSInt::getMinValue(width, isUns);
  llvm::APSInt tMax = llvm::APSInt::getMaxValue(width, isUns);
  llvm::APSInt one(APInt(width, 1), isUns);

  if (!isDec) {
    if (dir != stablehlo::ComparisonDirection::LT &&
        dir != stablehlo::ComparisonDirection::LE)
      return std::nullopt;
    if (dir == stablehlo::ComparisonDirection::LT && limit == tMin)
      return std::nullopt;
    llvm::APSInt last =
        (dir == stablehlo::ComparisonDirection::LT) ? (limit - one) : limit;
    if (start > last)
      return std::nullopt;
    // Ensure stepping from any in-loop value `<= last` cannot wrap around.
    bool ov = false;
    if (isUns)
      (void)last.uadd_ov(mag, ov);
    else
      (void)last.sadd_ov(mag, ov);
    if (ov)
      return std::nullopt;
    return std::make_pair(start, last);
  }

  if (dir != stablehlo::ComparisonDirection::GT &&
      dir != stablehlo::ComparisonDirection::GE)
    return std::nullopt;
  if (dir == stablehlo::ComparisonDirection::GT && limit == tMax)
    return std::nullopt;
  llvm::APSInt first =
      (dir == stablehlo::ComparisonDirection::GT) ? (limit + one) : limit;
  if (start < first)
    return std::nullopt;
  bool ov = false;
  if (isUns)
    (void)first.usub_ov(mag, ov);
  else
    (void)first.ssub_ov(mag, ov);
  if (ov)
    return std::nullopt;
  return std::make_pair(first, start);
}

/// Intersects `[bLo, bHi]` with the half-space or point `x <dir> c` (for the
/// true branch) and its complement (for the false branch). Empty intervals are
/// returned as `std::nullopt`.
void splitRangeByCompare(
    stablehlo::ComparisonDirection dir, const llvm::APSInt &bLo,
    const llvm::APSInt &bHi, const llvm::APSInt &c,
    std::optional<std::pair<llvm::APSInt, llvm::APSInt>> &trueRange,
    std::optional<std::pair<llvm::APSInt, llvm::APSInt>> &falseRange) {
  unsigned width = bLo.getBitWidth();
  bool isUns = bLo.isUnsigned();
  llvm::APSInt tMin = llvm::APSInt::getMinValue(width, isUns);
  llvm::APSInt tMax = llvm::APSInt::getMaxValue(width, isUns);
  llvm::APSInt one(APInt(width, 1), isUns);

  auto clampUpper = [&](const llvm::APSInt &ub)
      -> std::optional<std::pair<llvm::APSInt, llvm::APSInt>> {
    if (bLo > ub)
      return std::nullopt;
    return std::make_pair(bLo, std::min(bHi, ub));
  };
  auto clampLower = [&](const llvm::APSInt &lb)
      -> std::optional<std::pair<llvm::APSInt, llvm::APSInt>> {
    if (bHi < lb)
      return std::nullopt;
    return std::make_pair(std::max(bLo, lb), bHi);
  };

  switch (dir) {
  case stablehlo::ComparisonDirection::LT:
    trueRange = (c == tMin) ? std::nullopt : clampUpper(c - one);
    falseRange = clampLower(c);
    break;
  case stablehlo::ComparisonDirection::LE:
    trueRange = clampUpper(c);
    falseRange = (c == tMax) ? std::nullopt : clampLower(c + one);
    break;
  case stablehlo::ComparisonDirection::GT:
    trueRange = (c == tMax) ? std::nullopt : clampLower(c + one);
    falseRange = clampUpper(c);
    break;
  case stablehlo::ComparisonDirection::GE:
    trueRange = clampLower(c);
    falseRange = (c == tMin) ? std::nullopt : clampUpper(c - one);
    break;
  case stablehlo::ComparisonDirection::EQ:
    if (c < bLo || c > bHi) {
      trueRange = std::nullopt;
      falseRange = std::make_pair(bLo, bHi);
    } else {
      trueRange = std::make_pair(c, c);
      if (bLo == bHi)
        falseRange = std::nullopt;
      else if (c == bLo)
        falseRange = std::make_pair(bLo + one, bHi);
      else if (c == bHi)
        falseRange = std::make_pair(bLo, bHi - one);
      else
        falseRange = std::make_pair(bLo, bHi);
    }
    break;
  case stablehlo::ComparisonDirection::NE:
    splitRangeByCompare(stablehlo::ComparisonDirection::EQ, bLo, bHi, c,
                        falseRange, trueRange);
    break;
  }
}

std::pair<llvm::APSInt, llvm::APSInt>
getProvableIntegerRangeImpl(Value v, int depth,
                            const IntegerRangeConstraint *constraint,
                            unsigned laneEpoch) {
  auto ty = cast<RankedTensorType>(v.getType());
  auto ety = cast<IntegerType>(ty.getElementType());
  unsigned width = ety.getWidth();
  // i1 is a boolean in StableHLO, holding 0 or 1 (convert zero-extends it),
  // not a signed integer holding -1 or 0.
  bool isUns = isUnsignedOrBool(ety);
  auto typeRange = [&]() -> std::pair<llvm::APSInt, llvm::APSInt> {
    return {llvm::APSInt::getMinValue(width, isUns),
            llvm::APSInt::getMaxValue(width, isUns)};
  };
  // Converts an arbitrary-width `[lo, hi]` range into `v`'s element type,
  // falling back to `typeRange()` if it does not fit.
  auto fit =
      [&](const llvm::APSInt &lo,
          const llvm::APSInt &hi) -> std::pair<llvm::APSInt, llvm::APSInt> {
    auto [tLo, tHi] = typeRange();
    if (llvm::APSInt::compareValues(lo, tLo) < 0 ||
        llvm::APSInt::compareValues(hi, tHi) > 0 ||
        llvm::APSInt::compareValues(lo, hi) > 0)
      return typeRange();
    return {llvm::APSInt(lo.extOrTrunc(width), isUns),
            llvm::APSInt(hi.extOrTrunc(width), isUns)};
  };

  auto [boundLo, boundHi] = typeRange();
  bool hasBound = false;
  auto narrow = [&](const llvm::APSInt &lo, const llvm::APSInt &hi) {
    if (lo > boundLo)
      boundLo = lo;
    if (hi < boundHi)
      boundHi = hi;
  };
  if (auto irBounds = getBoundsFromIR(v)) {
    auto [fLo, fHi] = fit(irBounds->first, irBounds->second);
    narrow(fLo, fHi);
    hasBound = true;
  }
  bool matchedSelf = false;
  bool hasNewerOtherConstraint = false;
  for (const IntegerRangeConstraint *c = constraint; c; c = c->prev) {
    if (c->var == v) {
      if (c->isScalar || c->laneEpoch == laneEpoch) {
        narrow(c->lo, c->hi);
        hasBound = true;
        matchedSelf = true;
      }
    } else if (!matchedSelf) {
      hasNewerOtherConstraint = true;
    }
  }
  if (boundLo > boundHi)
    return typeRange();
  // Fast paths:
  // - Without an active select constraint, `enzymexla.bounds` already
  //   summarizes `v`.
  // - When a constraint directly targets `v` and no newer constraint on another
  //   value has been pushed above it, `[boundLo, boundHi]` already incorporates
  //   `v`'s definition under all older constraints, avoiding exponential
  //   re-traversal on chained selects.
  if (hasBound && (!constraint || (matchedSelf && !hasNewerOtherConstraint)))
    return {boundLo, boundHi};

  auto recur = [&](Value u) {
    return getProvableIntegerRangeImpl(u, depth + 1, constraint, laneEpoch);
  };
  auto compute = [&]() -> std::pair<llvm::APSInt, llvm::APSInt> {
    DenseElementsAttr denseConstant;
    if (matchPattern(v, m_Constant(&denseConstant))) {
      if (denseConstant.isSplat()) {
        llvm::APSInt element(denseConstant.getSplatValue<APInt>(), isUns);
        return {element, element};
      }
      int64_t numElements = denseConstant.getNumElements();
      if (numElements > 0 && numElements <= kMaxNonSplatConstantElements) {
        auto values = denseConstant.getValues<APInt>();
        auto it = values.begin();
        llvm::APSInt lo(*it, isUns);
        llvm::APSInt hi = lo;
        for (++it; it != values.end(); ++it) {
          llvm::APSInt element(*it, isUns);
          lo = std::min(lo, element);
          hi = std::max(hi, element);
        }
        return {lo, hi};
      }
      return typeRange();
    }
    if (depth > 8)
      return typeRange();
    if (auto blockArg = dyn_cast<BlockArgument>(v)) {
      if (auto ivRange = getWhileInductionVarRange(blockArg, ety))
        return *ivRange;
      return typeRange();
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return typeRange();

    if (auto iota = dyn_cast<stablehlo::IotaOp>(def)) {
      int64_t extent = ty.getDimSize(iota.getIotaDimension());
      if (ty.hasStaticShape() && extent > 0) {
        uint64_t maxOff = static_cast<uint64_t>(extent - 1);
        unsigned valueBits = isUns ? width : width - 1;
        if (llvm::isUIntN(valueBits, maxOff))
          return {llvm::APSInt(APInt::getZero(width), isUns),
                  llvm::APSInt(APInt(width, maxOff), isUns)};
      }
      return typeRange();
    }
    if (isa<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp,
            stablehlo::SliceOp, stablehlo::DynamicSliceOp, stablehlo::ReverseOp,
            stablehlo::TransposeOp>(def))
      // Element subsets and rearrangements keep the operand's range, but
      // lane-dependent (non-scalar) select constraints do not hold across them.
      return getProvableIntegerRangeImpl(def->getOperand(0), depth + 1,
                                         constraint, laneEpoch + 1);
    if (auto cvt = dyn_cast<stablehlo::ConvertOp>(def)) {
      auto inEty = dyn_cast<IntegerType>(
          cast<RankedTensorType>(cvt.getOperand().getType()).getElementType());
      // An integer conversion preserves every value the result type can hold.
      if (inEty) {
        auto [lo, hi] = recur(cvt.getOperand());
        return fit(lo, hi);
      }
      return typeRange();
    }
    if (auto clamp = dyn_cast<stablehlo::ClampOp>(def)) {
      // clamp(min, x, max) is minimum(maximum(x, min), max), even when min >
      // max.
      auto x = recur(clamp.getOperand());
      auto lo = recur(clamp.getMin());
      auto hi = recur(clamp.getMax());
      return {std::min(std::max(x.first, lo.first), hi.first),
              std::min(std::max(x.second, lo.second), hi.second)};
    }
    if (auto mx = dyn_cast<stablehlo::MaxOp>(def)) {
      auto a = recur(mx.getLhs());
      auto b = recur(mx.getRhs());
      return {std::max(a.first, b.first), std::max(a.second, b.second)};
    }
    if (auto mn = dyn_cast<stablehlo::MinOp>(def)) {
      auto a = recur(mn.getLhs());
      auto b = recur(mn.getRhs());
      return {std::min(a.first, b.first), std::min(a.second, b.second)};
    }
    if (auto sel = dyn_cast<stablehlo::SelectOp>(def)) {
      Value pred = sel.getPred();
      if (auto bcast = pred.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
        auto bcastInTy =
            dyn_cast<RankedTensorType>(bcast.getOperand().getType());
        if (bcastInTy && bcastInTy.hasStaticShape() &&
            bcastInTy.getNumElements() == 1)
          pred = bcast.getOperand();
      }
      if (auto cmp = pred.getDefiningOp<stablehlo::CompareOp>()) {
        auto cmpInTy = dyn_cast<RankedTensorType>(cmp.getLhs().getType());
        if (auto cmpEty = cmpInTy
                              ? dyn_cast<IntegerType>(cmpInTy.getElementType())
                              : IntegerType()) {
          bool cmpUns = isUnsignedOrBool(cmpEty);
          bool isScalarConstraint =
              cmpInTy.hasStaticShape() && cmpInTy.getNumElements() == 1;
          bool shapeAligned =
              isScalarConstraint ||
              (cmpInTy.hasStaticShape() && ty.hasStaticShape() &&
               cmpInTy.getShape() == ty.getShape());
          if (shapeAligned &&
              compareSignednessMatches(cmp.getCompareType(), cmpUns)) {
            Value var;
            SplatElementsAttr cAttr;
            auto dir = cmp.getComparisonDirection();
            if (matchPattern(cmp.getRhs(), m_Constant(&cAttr))) {
              var = cmp.getLhs();
            } else if (matchPattern(cmp.getLhs(), m_Constant(&cAttr))) {
              var = cmp.getRhs();
              dir = mlir::stablehlo::reversedComparisonDirection(dir);
            }
            if (var) {
              auto [bLo, bHi] = recur(var);
              llvm::APSInt cVal(cAttr.getSplatValue<APInt>(), cmpUns);
              std::optional<std::pair<llvm::APSInt, llvm::APSInt>> tRange,
                  fRange;
              splitRangeByCompare(dir, bLo, bHi, cVal, tRange, fRange);
              std::optional<std::pair<llvm::APSInt, llvm::APSInt>> a, b;
              if (tRange) {
                IntegerRangeConstraint tc{var,
                                          tRange->first,
                                          tRange->second,
                                          isScalarConstraint,
                                          laneEpoch,
                                          constraint};
                a = getProvableIntegerRangeImpl(sel.getOnTrue(), depth + 1, &tc,
                                                laneEpoch);
              }
              if (fRange) {
                IntegerRangeConstraint fc{var,
                                          fRange->first,
                                          fRange->second,
                                          isScalarConstraint,
                                          laneEpoch,
                                          constraint};
                b = getProvableIntegerRangeImpl(sel.getOnFalse(), depth + 1,
                                                &fc, laneEpoch);
              }
              if (a && b)
                return {std::min(a->first, b->first),
                        std::max(a->second, b->second)};
              if (a)
                return *a;
              if (b)
                return *b;
            }
          }
        }
      }
      auto a = recur(sel.getOnTrue());
      auto b = recur(sel.getOnFalse());
      return {std::min(a.first, b.first), std::max(a.second, b.second)};
    }
    if (auto add = dyn_cast<stablehlo::AddOp>(def)) {
      auto a = recur(add.getLhs());
      auto b = recur(add.getRhs());
      bool ov1 = false, ov2 = false;
      APInt lo =
          isUns ? a.first.uadd_ov(b.first, ov1) : a.first.sadd_ov(b.first, ov1);
      APInt hi = isUns ? a.second.uadd_ov(b.second, ov2)
                       : a.second.sadd_ov(b.second, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto sub = dyn_cast<stablehlo::SubtractOp>(def)) {
      auto a = recur(sub.getLhs());
      auto b = recur(sub.getRhs());
      bool ov1 = false, ov2 = false;
      APInt lo = isUns ? a.first.usub_ov(b.second, ov1)
                       : a.first.ssub_ov(b.second, ov1);
      APInt hi = isUns ? a.second.usub_ov(b.first, ov2)
                       : a.second.ssub_ov(b.first, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto neg = dyn_cast<stablehlo::NegOp>(def)) {
      auto a = recur(neg.getOperand());
      if (isUns) {
        if (a.first.isZero() && a.second.isZero())
          return a;
        return typeRange();
      }
      bool ov1 = false, ov2 = false;
      APInt zero = APInt::getZero(width);
      APInt lo = zero.ssub_ov(a.second, ov1);
      APInt hi = zero.ssub_ov(a.first, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, /*isUnsigned=*/false),
              llvm::APSInt(hi, /*isUnsigned=*/false)};
    }
    if (auto mul = dyn_cast<stablehlo::MulOp>(def)) {
      for (int i = 0; i < 2; ++i) {
        SplatElementsAttr cs;
        if (matchPattern(def->getOperand(i), m_Constant(&cs))) {
          auto a = recur(def->getOperand(1 - i));
          APInt c = cs.getSplatValue<APInt>();
          bool ov1 = false, ov2 = false;
          APInt p1 = isUns ? a.first.umul_ov(c, ov1) : a.first.smul_ov(c, ov1);
          APInt p2 =
              isUns ? a.second.umul_ov(c, ov2) : a.second.smul_ov(c, ov2);
          if (ov1 || ov2)
            return typeRange();
          if (isUns || c.isNonNegative())
            return {llvm::APSInt(p1, isUns), llvm::APSInt(p2, isUns)};
          return {llvm::APSInt(p2, isUns), llvm::APSInt(p1, isUns)};
        }
      }
      return typeRange();
    }
    if (auto shlOp = dyn_cast<stablehlo::ShiftLeftOp>(def)) {
      SplatElementsAttr splat;
      if (!matchPattern(shlOp.getRhs(), m_Constant(&splat)))
        return typeRange();
      APInt shiftAmount = splat.getSplatValue<APInt>();
      if (!shiftAmount.ult(width))
        return typeRange();
      auto [lhsLo, lhsHi] = recur(shlOp.getLhs());
      bool loOverflow = false;
      bool hiOverflow = false;
      APInt lo = isUns ? lhsLo.ushl_ov(shiftAmount, loOverflow)
                       : lhsLo.sshl_ov(shiftAmount, loOverflow);
      APInt hi = isUns ? lhsHi.ushl_ov(shiftAmount, hiOverflow)
                       : lhsHi.sshl_ov(shiftAmount, hiOverflow);
      if (loOverflow || hiOverflow)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto concatOp = dyn_cast<stablehlo::ConcatenateOp>(def)) {
      std::optional<std::pair<llvm::APSInt, llvm::APSInt>> range;
      for (Value input : concatOp.getInputs()) {
        auto inputType = cast<RankedTensorType>(input.getType());
        if (inputType.hasStaticShape() && inputType.getNumElements() == 0)
          continue;
        auto [nextLo, nextHi] = getProvableIntegerRangeImpl(
            input, depth + 1, constraint, laneEpoch + 1);
        if (!range)
          range = {nextLo, nextHi};
        else
          range = {std::min(range->first, nextLo),
                   std::max(range->second, nextHi)};
      }
      return range ? *range : typeRange();
    }
    return typeRange();
  };

  auto res = compute();
  if (!hasBound)
    return res;
  llvm::APSInt lo = std::max(res.first, boundLo);
  llvm::APSInt hi = std::min(res.second, boundHi);
  return lo <= hi ? std::make_pair(lo, hi) : std::make_pair(boundLo, boundHi);
}

} // namespace

std::pair<llvm::APSInt, llvm::APSInt> getProvableIntegerRange(Value v) {
  return getProvableIntegerRangeImpl(v, /*depth=*/0, /*constraint=*/nullptr,
                                     /*laneEpoch=*/0);
}

} // namespace enzyme

namespace stablehlo {

// Templated helper (default returns nullptr).
template <typename OpTy>
Value getIdentityValueForOp(OpBuilder &builder, Location loc, Type elemType) {
  return nullptr;
}

// Specializations for identity values of specific binary ops.
template <>
Value getIdentityValueForOp<stablehlo::AddOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  TypedAttr zeroVal;
  if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    auto floatType = cast<FloatType>(complexType.getElementType());
    auto zero = APFloat::getZero(floatType.getFloatSemantics());
    auto complexZero = mlir::Complex<APFloat>(zero, zero);
    zeroVal = DenseElementsAttr::get(RankedTensorType::get({}, elemType),
                                     complexZero);
  } else {
    zeroVal = builder.getZeroAttr(elemType);
  }
  return stablehlo::ConstantOp::create(builder, loc, zeroVal);
}

template <>
Value getIdentityValueForOp<stablehlo::MulOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  TypedAttr identityVal;
  if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    auto floatType = cast<FloatType>(complexType.getElementType());
    auto one = APFloat(floatType.getFloatSemantics(), 1);
    auto zero = APFloat::getZero(floatType.getFloatSemantics());
    auto complexOne = mlir::Complex<APFloat>(one, zero);
    identityVal =
        DenseElementsAttr::get(RankedTensorType::get({}, elemType), complexOne);
  } else {
    identityVal = builder.getOneAttr(elemType);
  }
  return stablehlo::ConstantOp::create(builder, loc, identityVal);
}

template <>
Value getIdentityValueForOp<stablehlo::MinOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  if (auto floatType = dyn_cast<FloatType>(elemType)) {
    auto negInf =
        APFloat::getInf(floatType.getFloatSemantics(), /*negative=*/false);
    return stablehlo::ConstantOp::create(
        builder, loc, builder.getFloatAttr(elemType, negInf));
  } else if (auto intType = dyn_cast<IntegerType>(elemType)) {
    // i1 (bool) and unsigned integers compare as unsigned.
    bool isUnsigned = isUnsignedOrBool(intType);
    auto maxVal = isUnsigned ? APInt::getMaxValue(intType.getWidth())
                             : APInt::getSignedMaxValue(intType.getWidth());
    return stablehlo::ConstantOp::create(
        builder, loc, builder.getIntegerAttr(elemType, maxVal));
  }
  return nullptr;
}

template <>
Value getIdentityValueForOp<stablehlo::MaxOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  if (auto floatType = dyn_cast<FloatType>(elemType)) {
    auto inf =
        APFloat::getInf(floatType.getFloatSemantics(), /*negative=*/true);
    return stablehlo::ConstantOp::create(builder, loc,
                                         builder.getFloatAttr(elemType, inf));
  } else if (auto intType = dyn_cast<IntegerType>(elemType)) {
    // i1 (bool) and unsigned integers compare as unsigned.
    bool isUnsigned = isUnsignedOrBool(intType);
    auto minVal = isUnsigned ? APInt::getMinValue(intType.getWidth())
                             : APInt::getSignedMinValue(intType.getWidth());
    return stablehlo::ConstantOp::create(
        builder, loc, builder.getIntegerAttr(elemType, minVal));
  }
  return nullptr;
}

// Identity values for bitwise logical ops.
// OR/XOR: identity = 0
template <>
Value getIdentityValueForOp<stablehlo::OrOp>(OpBuilder &builder, Location loc,
                                             Type elemType) {
  // Zero is a valid identity for OR and XOR across integer and boolean types.
  return stablehlo::ConstantOp::create(builder, loc,
                                       builder.getZeroAttr(elemType));
}

template <>
Value getIdentityValueForOp<stablehlo::XorOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  // Zero is a valid identity for XOR as well.
  return stablehlo::ConstantOp::create(builder, loc,
                                       builder.getZeroAttr(elemType));
}

// AND: identity is all-ones bitpattern for integer types (applies to booleans
// too).
template <>
Value getIdentityValueForOp<stablehlo::AndOp>(OpBuilder &builder, Location loc,
                                              Type elemType) {
  if (auto intType = dyn_cast<IntegerType>(elemType)) {
    // All ones value for the integer width (e.g., 0xFFFF...); this yields
    // the 'all bits set' value which acts as identity for bitwise AND.
    auto ones = APInt::getAllOnes(intType.getWidth());
    return stablehlo::ConstantOp::create(
        builder, loc, builder.getIntegerAttr(elemType, ones));
  }
  return nullptr;
}

Value getIdentityValue(OpBuilder &builder, Location loc, Type elemType,
                       Operation *op) {
  return TypeSwitch<Operation *, Value>(op)
      .Case<stablehlo::AddOp, stablehlo::MulOp, stablehlo::MinOp,
            stablehlo::MaxOp, stablehlo::OrOp, stablehlo::XorOp,
            stablehlo::AndOp>([&](auto binOp) {
        return getIdentityValueForOp<decltype(binOp)>(builder, loc, elemType);
      })
      .Default([&](Operation *op) -> Value { return nullptr; });
}

bool canFuseIntoReduce(Operation *op) {
  return isa<stablehlo::AddOp, stablehlo::MulOp, stablehlo::MinOp,
             stablehlo::MaxOp, stablehlo::OrOp, stablehlo::XorOp,
             stablehlo::AndOp>(op);
}

stablehlo::GatherDimensionNumbersAttr
getGatherDims(mlir::MLIRContext *ctx,
              stablehlo::ScatterDimensionNumbersAttr scatterDimNumbers) {
  return stablehlo::GatherDimensionNumbersAttr::get(
      ctx, scatterDimNumbers.getUpdateWindowDims(),
      scatterDimNumbers.getInsertedWindowDims(),
      scatterDimNumbers.getInputBatchingDims(),
      scatterDimNumbers.getScatterIndicesBatchingDims(),
      scatterDimNumbers.getScatterDimsToOperandDims(),
      scatterDimNumbers.getIndexVectorDim());
}

bool isSetindexBlock(mlir::Block *block,
                     std::function<bool(stablehlo::ReturnOp retOp)> fn) {
  if (block->getNumArguments() != 2) {
    return false;
  }

  // The block should have exactly one operation (the return)
  if (block->getOperations().size() != 1) {
    return false;
  }

  auto &returnOp = block->front();
  auto stablehloReturnOp = dyn_cast<stablehlo::ReturnOp>(returnOp);
  if (!stablehloReturnOp) {
    return false;
  }

  if (stablehloReturnOp.getNumOperands() != 1) {
    return false;
  }

  return fn(stablehloReturnOp);
}

bool isSetindexBlock(mlir::Block *block) {
  return isSetindexBlock(block, [&](stablehlo::ReturnOp retOp) {
    return retOp.getOperand(0) == block->getArgument(1);
  });
}

bool isSetindexBlock(mlir::Block *block, mlir::Value &val) {
  return isSetindexBlock(block, [&val, block](stablehlo::ReturnOp retOp) {
    val = retOp.getOperand(0);
    // Check that val is defined outside the block
    if (auto *definingOp = val.getDefiningOp()) {
      if (definingOp->getBlock() == block) {
        return false;
      }
    } else if (auto blockArg = dyn_cast<BlockArgument>(val)) {
      if (blockArg.getOwner() == block) {
        return false;
      }
    }
    return true;
  });
}

bool isConstantSetindexBlock(mlir::Block *block,
                             mlir::SplatElementsAttr &constant) {
  return isSetindexBlock(block, [&constant](stablehlo::ReturnOp retOp) {
    return matchPattern(retOp.getOperand(0), m_Constant(&constant));
  });
}

SmallVector<int64_t> computeGatherSliceSizes(stablehlo::ScatterOp &scatterOp) {
  auto inputType = cast<RankedTensorType>(scatterOp.getInputs()[0].getType());
  auto updateType = cast<RankedTensorType>(scatterOp.getUpdates()[0].getType());
  auto scatterDimNumbers = scatterOp.getScatterDimensionNumbers();

  auto updateShape = updateType.getShape();

  SmallVector<int64_t> sliceSizes;
  sliceSizes.reserve(inputType.getRank());

  auto updateWindowDims = scatterDimNumbers.getUpdateWindowDims();
  auto insertedWindowDims = scatterDimNumbers.getInsertedWindowDims();
  auto operandBatchingDims = scatterDimNumbers.getInputBatchingDims();

  // https://github.com/jax-ml/jax/blob/6d41fa0c5a9400f40a4c8fb53c32b45e460903cd/jax/_src/lax/slicing.py#L2799
  int64_t pos = 0;
  for (size_t i = 0; i < inputType.getRank(); ++i) {
    if (llvm::is_contained(insertedWindowDims, i) ||
        llvm::is_contained(operandBatchingDims, i)) {
      sliceSizes.push_back(1);
    } else {
      sliceSizes.push_back(updateShape[updateWindowDims[pos]]);
      pos++;
    }
  }

  return sliceSizes;
}

stablehlo::ComparisonDirection
reversedComparisonDirection(stablehlo::ComparisonDirection direction) {
  switch (direction) {
  case stablehlo::ComparisonDirection::EQ:
    return stablehlo::ComparisonDirection::EQ;
  case stablehlo::ComparisonDirection::NE:
    return stablehlo::ComparisonDirection::NE;
  case stablehlo::ComparisonDirection::GE:
    return stablehlo::ComparisonDirection::LE;
  case stablehlo::ComparisonDirection::GT:
    return stablehlo::ComparisonDirection::LT;
  case stablehlo::ComparisonDirection::LE:
    return stablehlo::ComparisonDirection::GE;
  case stablehlo::ComparisonDirection::LT:
    return stablehlo::ComparisonDirection::GT;
  default:
    llvm_unreachable("Cannot perform reverse comparison");
  }
}

stablehlo::ComparisonDirection
negatedComparisonDirection(stablehlo::ComparisonDirection direction) {
  switch (direction) {
  case stablehlo::ComparisonDirection::EQ:
    return stablehlo::ComparisonDirection::NE;
  case stablehlo::ComparisonDirection::NE:
    return stablehlo::ComparisonDirection::EQ;
  case stablehlo::ComparisonDirection::GE:
    return stablehlo::ComparisonDirection::LT;
  case stablehlo::ComparisonDirection::GT:
    return stablehlo::ComparisonDirection::LE;
  case stablehlo::ComparisonDirection::LE:
    return stablehlo::ComparisonDirection::GT;
  case stablehlo::ComparisonDirection::LT:
    return stablehlo::ComparisonDirection::GE;
  default:
    llvm_unreachable("Cannot negate comparison");
  }
}

bool reshapeIsTranspose(stablehlo::ReshapeOp reshapeOp) {
  auto input = reshapeOp.getOperand();
  auto output = reshapeOp.getResult();

  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto outputType = dyn_cast<RankedTensorType>(output.getType());

  if (!inputType || !outputType)
    return false;

  auto inputShape = inputType.getShape();
  auto outputShape = outputType.getShape();

  // If the number of dimensions is different, it cannot be a simple transpose
  if (inputShape.size() != outputShape.size())
    return false;

  // for each input dim find the next output dim that is of same size.
  // if there are any non-1 dims, it cannot be a simple transpose
  size_t j = 0, i = 0;
  for (; i < inputShape.size(); ++i) {
    auto insz = inputShape[i];
    if (insz == 1)
      continue;

    bool found = false;
    while (j < outputShape.size()) {
      auto outsz = outputShape[j];
      ++j;
      if (outsz == 1)
        continue;
      if (insz == outsz) {
        found = true;
        break;
      }
      if (insz != outsz)
        return false;
    }

    if (!found)
      return false;
  }

  for (; j < outputShape.size(); ++j) {
    if (outputShape[j] != 1) {
      return false;
    }
  }

  return true;
}

Value reshapeAxisInto(OpBuilder &builder, Value input,
                      ArrayRef<int64_t> &batchSizes, int64_t dim) {
  auto inputType = cast<ShapedType>(input.getType());
  auto inputShape = inputType.getShape();

  SmallVector<int64_t> permutation(inputShape.size());
  for (size_t i = 0; i < dim; i++)
    permutation[i] = i + batchSizes.size(); // left shift
  for (size_t i = 0; i < batchSizes.size(); i++)
    permutation[dim + i] = i; // move the batch dims
  for (size_t i = batchSizes.size() + dim; i < permutation.size(); i++)
    permutation[i] = i; // keep the rest

  auto transposedInput =
      stablehlo::TransposeOp::create(builder, input.getLoc(), input,
                                     builder.getDenseI64ArrayAttr(permutation));

  SmallVector<int64_t> newShape(inputShape.begin() + batchSizes.size(),
                                inputShape.end());
  newShape[dim] =
      newShape[dim] * std::accumulate(batchSizes.begin(), batchSizes.end(), 1,
                                      std::multiplies<int64_t>());
  return stablehlo::ReshapeOp::create(
      builder, input.getLoc(),
      RankedTensorType::get(newShape, inputType.getElementType()),
      transposedInput);
}

Value reshapeAxisOutOf(OpBuilder &builder, Value input,
                       ArrayRef<int64_t> &batchSizes, int64_t dim) {
  auto inputType = cast<ShapedType>(input.getType());
  auto inputShape = llvm::to_vector(inputType.getShape());
  auto batchSize = std::accumulate(batchSizes.begin(), batchSizes.end(), 1,
                                   std::multiplies<int64_t>());
  inputShape[dim] = inputShape[dim] / batchSize;
  for (size_t i = 0; i < batchSizes.size(); i++)
    inputShape.insert(inputShape.begin() + dim + i, batchSizes[i]);

  auto reshapedInput = stablehlo::ReshapeOp::create(
      builder, input.getLoc(),
      RankedTensorType::get(inputShape, inputType.getElementType()), input);

  SmallVector<int64_t> permutation(inputShape.size());
  for (size_t i = 0; i < batchSizes.size(); i++)
    permutation[i] = dim + i;
  for (size_t i = 0; i < dim; i++)
    permutation[batchSizes.size() + i] = i;
  for (size_t i = batchSizes.size() + dim; i < permutation.size(); i++)
    permutation[i] = i;

  return stablehlo::TransposeOp::create(
      builder, input.getLoc(), reshapedInput,
      builder.getDenseI64ArrayAttr(permutation));
}

bool hasTraitElementwise(Operation *op) {
  if (op->hasTrait<OpTrait::Elementwise>())
    return true;

  if (op->hasTrait<hlo::OpTrait::BroadcastingElementwise>()) {
    // Check sizes (shapes) match across operands, not the exact types.
    auto refShapedTy = dyn_cast<ShapedType>(op->getOperand(0).getType());
    if (!refShapedTy)
      return false;

    for (auto operand : op->getOperands()) {
      auto curShapedTy = dyn_cast<ShapedType>(operand.getType());
      if (!curShapedTy)
        return false;

      if (curShapedTy.getRank() != refShapedTy.getRank())
        return false;

      for (int64_t i = 0; i < curShapedTy.getRank(); ++i) {
        int64_t a = curShapedTy.getDimSize(i);
        int64_t b = refShapedTy.getDimSize(i);
        // If both are static and different, sizes don't match.
        if (a != ShapedType::kDynamic && b != ShapedType::kDynamic && a != b)
          return false;
      }
    }
    return true;
  }

  return false;
}

bool isAssociativeOp(Operation *op) {
  return isa<stablehlo::AddOp, stablehlo::MulOp, stablehlo::MinOp,
             stablehlo::MaxOp, stablehlo::AndOp, stablehlo::OrOp,
             stablehlo::XorOp>(op);
}

bool extractMultiplicationFactor(Value v, Value &other, Operation *op,
                                 OpBuilder &builder) {
  auto mulOp = v.getDefiningOp<stablehlo::MulOp>();
  if (!mulOp) {
    other = v;
    return true;
  }

  if (!isOnlyUsedInOperation(mulOp, op))
    return false;

  Value mLhs = mulOp.getLhs(), mRhs = mulOp.getRhs();

  if (isScalarValue(mLhs)) {
    other = mRhs;
  } else if (isScalarValue(mRhs)) {
    other = mLhs;
  } else {
    return false;
  }
  return true;
}

void extractMultiplicationFactor(Value v, Value &scalar, Value &other,
                                 Operation *op, OpBuilder &builder) {
  auto mulOp = v.getDefiningOp<stablehlo::MulOp>();
  if (!mulOp) {
    scalar = nullptr;
    other = v;
    return;
  }

  Value mLhs = mulOp.getLhs(), mRhs = mulOp.getRhs();

  auto lhsScalarValue = stablehlo::getScalarValue(mLhs, builder);
  if (lhsScalarValue) {
    scalar = lhsScalarValue;
    other = mRhs;
  } else {
    auto rhsScalarValue = stablehlo::getScalarValue(mRhs, builder);
    if (rhsScalarValue) {
      scalar = rhsScalarValue;
      other = mLhs;
    } else {
      scalar = nullptr;
      other = v;
    }
  }
}

Value getScalarValue(Value val, OpBuilder &builder) {
  return getScalarValue(val.getDefiningOp(), builder);
}

Value getScalarValue(Operation *op, OpBuilder &builder) {
  if (!op)
    return nullptr;

  // Splatted Constant
  SplatElementsAttr elems;
  if (matchPattern(op, m_Constant(&elems))) {
    auto scalarElemType = RankedTensorType::get(
        {}, cast<TensorType>(op->getResult(0).getType()).getElementType());
    auto constInit = ConstantOp::create(builder, op->getLoc(), scalarElemType,
                                        elems.resizeSplat(scalarElemType));
    return constInit;
  }

  // BroadcastInDim / Reshape
  if (isa<stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp>(op)) {
    if (cast<RankedTensorType>(op->getOperand(0).getType()).getRank() == 0) {
      return op->getOperand(0);
    }
  }

  // Convert
  if (auto convertOp = dyn_cast<stablehlo::ConvertOp>(op)) {
    auto scalar =
        getScalarValue(convertOp.getOperand().getDefiningOp(), builder);
    if (scalar) {
      auto convertOutElemType =
          cast<RankedTensorType>(convertOp.getResult().getType())
              .getElementType();
      return stablehlo::ConvertOp::create(
          builder, op->getLoc(), RankedTensorType::get({}, convertOutElemType),
          scalar);
    }
  }

  return nullptr;
}

bool isScalarValue(Value val) { return isScalarValue(val.getDefiningOp()); }

bool isScalarValue(Operation *op) {
  if (!op)
    return false;

  SplatElementsAttr splatAttr;
  if (matchPattern(op, m_Constant(&splatAttr)))
    return true;

  if (isa<stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp>(op) &&
      cast<RankedTensorType>(op->getOperand(0).getType()).getRank() == 0)
    return true;

  if (isa<stablehlo::ConvertOp>(op))
    return isScalarValue(op->getOperand(0));

  return false;
}

Value copyTriangularPart(OpBuilder &builder, Value input,
                         enzymexla::LapackUplo uplo) {
  if (uplo == enzymexla::LapackUplo::F)
    return input;

  // TODO: run a backward propagation to check if input potentially originates
  // from a Op that create a partially filled output

  auto inputType = cast<RankedTensorType>(input.getType());
  assert(inputType.getRank() == 2 && "only 2D matrices supported");
  assert(inputType.getDimSize(0) != ShapedType::kDynamic &&
         inputType.getDimSize(1) != ShapedType::kDynamic &&
         "only statically sized matrices supported");
  auto inputShape = inputType.getShape();

  Value rowIdxs = stablehlo::IotaOp::create(
      builder, input.getLoc(),
      RankedTensorType::get(inputShape, builder.getI32Type()), 0);
  Value colIdxs = stablehlo::IotaOp::create(
      builder, input.getLoc(),
      RankedTensorType::get(inputShape, builder.getI32Type()), 1);

  Value indicator = stablehlo::CompareOp::create(
      builder, input.getLoc(), rowIdxs, colIdxs,
      uplo == enzymexla::LapackUplo::U ? ComparisonDirection::LT
                                       : ComparisonDirection::GT);

  Value transposedInput = stablehlo::TransposeOp::create(
      builder, input.getLoc(), input, builder.getDenseI64ArrayAttr({1, 0}));

  return stablehlo::SelectOp::create(builder, input.getLoc(), indicator, input,
                                     transposedInput);
}

bool OpIsReshapeLike(BroadcastInDimOp op) {
  auto input = op.getOperand();
  auto outputType = op.getType();
  auto inputType = input.getType();
  auto broadcastDims = op.getBroadcastDimensions();

  // reshape cannot expand number of elements
  if (inputType.getNumElements() != outputType.getNumElements()) {
    return false;
  }

  // singleton dims can be freely moved around
  SmallVector<int64_t> nonSingletonDims;
  for (auto [dim, inputSize] : llvm::zip(broadcastDims, inputType.getShape())) {
    if (inputSize != 1) {
      nonSingletonDims.push_back(dim);
    }
  }

  // transposed input is not reshape
  if (!llvm::is_sorted(nonSingletonDims)) {
    return false;
  }

  return true;
}

bool OpIsReshapeLike(stablehlo::TransposeOp op) {
  return OpIsReshapeLike(
      op, cast<RankedTensorType>(op.getOperand().getType()).getShape());
}

bool OpIsReshapeLike(stablehlo::TransposeOp op, ArrayRef<int64_t> inShape) {
  SmallVector<int64_t> nonZeroPerms;
  llvm::copy_if(op.getPermutation(), std::back_inserter(nonZeroPerms),
                [&](int64_t i) { return inShape[i] != 1; });
  return llvm::is_sorted(nonZeroPerms);
}

bool canMergeSlicesAlongAxis(int dimension, ArrayRef<int64_t> sliceStarts,
                             ArrayRef<int64_t> otherSliceStarts,
                             ArrayRef<int64_t> sliceLimits,
                             ArrayRef<int64_t> otherSliceLimits,
                             ArrayRef<int64_t> sliceStrides,
                             ArrayRef<int64_t> otherSliceStrides) {
  bool canMerge = true;

  for (int d = 0, ndims = sliceStarts.size(); d < ndims; ++d) {
    if (d == dimension) {
      // The merged slice keeps the first slice's stride, so the second slice
      // must begin at the index the first would take next: one stride past
      // its last element, not merely at its limit.
      int64_t stride = sliceStrides[d];
      int64_t taken = (sliceLimits[d] - sliceStarts[d] + stride - 1) / stride;
      canMerge &= stride == otherSliceStrides[d] &&
                  otherSliceStarts[d] == sliceStarts[d] + taken * stride;
    } else {
      canMerge &= sliceStarts[d] == otherSliceStarts[d] &&
                  sliceLimits[d] == otherSliceLimits[d] &&
                  sliceStrides[d] == otherSliceStrides[d];
    }
  }
  return canMerge;
}

bool canMergeSlicesAlongAxis(int dimension, stablehlo::SliceOp slice,
                             stablehlo::SliceOp otherSlice) {
  if (otherSlice.getOperand() != slice.getOperand()) {
    return false;
  }

  // Check that both slices are contiguous only in dim
  ArrayRef<int64_t> sliceStarts = slice.getStartIndices(),
                    otherSliceStarts = otherSlice.getStartIndices(),
                    sliceLimits = slice.getLimitIndices(),
                    otherSliceLimits = otherSlice.getLimitIndices(),
                    sliceStrides = slice.getStrides(),
                    otherSliceStrides = otherSlice.getStrides();

  return canMergeSlicesAlongAxis(dimension, sliceStarts, otherSliceStarts,
                                 sliceLimits, otherSliceLimits, sliceStrides,
                                 otherSliceStrides);
}

stablehlo::ConcatenateOp lowerWrap(enzymexla::WrapOp wrap,
                                   PatternRewriter &rewriter, bool replace) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(wrap);

  // sl0[end-lhs:end], mid, sl1[0:rhs]
  auto wrapOpT = cast<RankedTensorType>(wrap.getOperand().getType());
  SmallVector<int64_t> strides(wrapOpT.getShape().size(), 1);

  SmallVector<Value> args;

  auto shard = sdy::getShardingPerValue(wrap);

  if (wrap.getLhs() != 0) {
    SmallVector<int64_t> sl0_starts(wrapOpT.getShape().size(), 0);
    SmallVector<int64_t> sl0_ends(wrapOpT.getShape());

    sl0_starts[wrap.getDimension()] =
        wrapOpT.getShape()[wrap.getDimension()] - wrap.getLhs();

    auto sl0 =
        stablehlo::SliceOp::create(rewriter, wrap.getLoc(), wrap.getOperand(),
                                   sl0_starts, sl0_ends, strides);
    if (shard)
      sdy::setShardings(sl0, shard);

    args.push_back(sl0);
  }

  args.push_back(wrap.getOperand());

  if (wrap.getRhs() != 0) {
    SmallVector<int64_t> sl1_starts(wrapOpT.getShape().size(), 0);
    SmallVector<int64_t> sl1_ends(wrapOpT.getShape());

    sl1_ends[wrap.getDimension()] = wrap.getRhs();
    auto sl1 =
        stablehlo::SliceOp::create(rewriter, wrap.getLoc(), wrap.getOperand(),
                                   sl1_starts, sl1_ends, strides);
    if (shard)
      sdy::setShardings(sl1, shard);

    args.push_back(sl1);
  }

  auto newConcat = stablehlo::ConcatenateOp::create(rewriter, wrap.getLoc(),
                                                    args, wrap.getDimension());
  if (replace)
    rewriter.replaceOp(wrap, newConcat);
  if (shard)
    sdy::setShardings(newConcat, shard);
  return newConcat;
}

bool reshapeIsUnsqueeze(stablehlo::ReshapeOp reshape) {
  auto inputTy = cast<ShapedType>(reshape.getOperand().getType());
  auto outputTy = cast<ShapedType>(reshape.getResult().getType());

  if (outputTy.getRank() < inputTy.getRank())
    return false;

  for (size_t i = 0, j = 0, ei = inputTy.getRank(), eo = outputTy.getRank();
       i < ei; ++i) {
    auto Ni = inputTy.getDimSize(i);
    auto Nj = outputTy.getDimSize(j);
    while (j + 1 < eo && (Ni != Nj || Nj == 1)) {
      j++;
      Nj = outputTy.getDimSize(j);
    }
    if (Ni != Nj)
      return false;
    ++j;

    if (i != ei - 1 && j == eo)
      return false; // dropping dims
  }

  return true;
}

static int64_t getSliceDim(SliceOp slice) {
  auto sliceInTy = cast<ShapedType>(slice.getOperand().getType());
  int64_t sliceDim = -1;
  for (size_t idx = 0; idx < slice.getStartIndices().size(); ++idx) {
    if (!(slice.getStartIndices()[idx] == 0 &&
          slice.getLimitIndices()[idx] == sliceInTy.getDimSize(idx) &&
          slice.getStrides()[idx] == 1)) {
      if (sliceDim != -1) {
        sliceDim = -1; // TODO: support multiple dims here
        break;
      }
      sliceDim = idx;
    }
  }
  return sliceDim;
}

// canonical concat slice operand with potential reshape / broadcast applied
struct ConcatSlicedElem {
  Value src;
  SmallVector<int64_t> perm;
  Value orig;
  int64_t dim;
  int64_t start, limit, stride;
};

std::optional<ConcatSlicedElem> findConcatSlicedElem(Value concatOperand,
                                                     int64_t concatDim) {
  Value operand = concatOperand;

  auto operandTy = cast<ShapedType>(concatOperand.getType());
  SmallVector<int64_t> iperm;
  for (int64_t i = 0, e = operandTy.getRank(); i < e; ++i)
    iperm.push_back(i);

  bool foundFirst = false;
  int64_t sliceDim = -1;
  int64_t start = 0, limit = 0, stride = 1;

  while (true) {
    // Peel broadcasts and unsqueeze reshapes, updating iperm and sliceDim.
    // When a slice has already been found, sliceDim is also propagated
    // through each op via the inverse dimension mapping; if it cannot be
    // mapped (broadcast-only or added size-1 dim), peeling stops.
    stablehlo::SliceOp slice;
    while (!(slice = operand.getDefiningOp<SliceOp>())) {
      if (auto broadcast =
              operand.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
        if (foundFirst) {
          // Inverse of broadcast: find input dim i where
          // broadcast_dims[i]==sliceDim.
          int64_t newSliceDim = -1;
          for (auto [i, bdim] :
               llvm::enumerate(broadcast.getBroadcastDimensions()))
            if ((int64_t)bdim == sliceDim) {
              newSliceDim = (int64_t)i;
              break;
            }
          if (newSliceDim == -1)
            break; // sliceDim is broadcast-only; cannot go deeper
          sliceDim = newSliceDim;
        }
        SmallVector<int64_t> newPerm;
        for (auto bdim : broadcast.getBroadcastDimensions())
          newPerm.push_back(iperm[bdim]);
        iperm = std::move(newPerm);
        operand = broadcast.getOperand();
        continue;
      }

      if (auto reshape = operand.getDefiningOp<stablehlo::ReshapeOp>()) {
        if (!reshapeIsUnsqueeze(reshape))
          break;

        auto inputTy = cast<ShapedType>(reshape.getOperand().getType());
        auto outputTy = cast<ShapedType>(reshape.getResult().getType());
        SmallVector<int64_t> newPerm;
        int64_t newSliceDim = -1;
        for (size_t i = 0, j = 0, ei = inputTy.getRank(),
                    eo = outputTy.getRank();
             i < ei && j < eo; ++i) {
          auto Ni = inputTy.getDimSize(i);
          auto Nj = outputTy.getDimSize(j);
          while (j + 1 < eo && (Ni != Nj || Nj == 1)) {
            j++;
            Nj = outputTy.getDimSize(j);
          }
          newPerm.push_back(iperm[j]);
          if (foundFirst && (int64_t)j == sliceDim)
            newSliceDim = (int64_t)i;
          ++j;
        }
        if (foundFirst) {
          if (newSliceDim == -1)
            break; // sliceDim is an added size-1 dim; cannot go deeper
          sliceDim = newSliceDim;
        }
        iperm = std::move(newPerm);
        operand = reshape.getOperand();
        continue;
      }

      break;
    }

    if (!slice)
      break;

    int64_t newSliceDim = getSliceDim(slice);
    if (newSliceDim == -1)
      break;

    if (!foundFirst) {
      // First slice found.
      sliceDim = newSliceDim;
      start = slice.getStartIndices()[sliceDim];
      limit = slice.getLimitIndices()[sliceDim];
      stride = slice.getStrides()[sliceDim];
      foundFirst = true;
    } else {
      // Deeper slice: must be on the same dimension as tracked sliceDim.
      if (newSliceDim != sliceDim)
        break;

      // Compose: accumulated [start:limit:stride] on top of [s2:l2:str2].
      // Index j → raw s2 + (start + j*stride)*str2.
      int64_t s2 = slice.getStartIndices()[sliceDim];
      int64_t str2 = slice.getStrides()[sliceDim];
      start = s2 + start * str2;
      limit = s2 + limit * str2;
      stride = stride * str2;
    }

    // Slice preserves rank/dim indices so iperm and sliceDim remain valid.
    operand = slice.getOperand();
  }

  if (!foundFirst)
    return std::nullopt;

  if (iperm[sliceDim] != concatDim) {
    if ((limit - start) / stride != 1 || operandTy.getDimSize(concatDim) != 1)
      return std::nullopt;
  }

  return {ConcatSlicedElem{operand, iperm, concatOperand, sliceDim, start,
                           limit, stride}};
}

static Value mergeConcatSlicedElems(PatternRewriter &rewriter,
                                    ConcatSlicedElem a, ConcatSlicedElem b) {
  Value newConcatOperand = nullptr;

  if (a.src != b.src) {
    // a.slice->getParentOp()->dump();

    // llvm::errs() << "cannot merge " << a.slice.getOperand() << "\n and \n"
    //              << b.slice.getOperand();
    //
    return nullptr;
  }

  if (a.limit != b.start || a.stride != b.stride || a.stride != 1)
    return nullptr;

  int64_t sliceSizeA = (a.limit - a.start) / a.stride;
  int64_t sliceSizeB = (b.limit - b.start) / b.stride;

  // TODO: if both indices are one since reshape becomes broadcast
  if (sliceSizeA == 1 && sliceSizeB == 1)
    return nullptr;

  // Both elements must slice the same dimension of the source, and agree on
  // where every other source dimension lands in the operand: the merged value
  // only keeps one of the two permutations.
  if (a.dim != b.dim || a.perm.size() != b.perm.size())
    return nullptr;
  for (auto [d, p] : llvm::enumerate(a.perm))
    if ((int64_t)d != a.dim && p != b.perm[d])
      return nullptr;

  auto operandTy = cast<ShapedType>(a.src.getType());
  int64_t sliceDim = a.dim;
  SmallVector<int64_t> startIndices(operandTy.getRank(), 0),
      limitIndices(operandTy.getShape()),
      strides(operandTy.getRank(), a.stride);

  startIndices[sliceDim] = a.start;
  limitIndices[sliceDim] = b.limit;

  auto newSlice =
      stablehlo::SliceOp::create(rewriter, a.src.getLoc(), a.src,
                                 rewriter.getDenseI64ArrayAttr(startIndices),
                                 rewriter.getDenseI64ArrayAttr(limitIndices),
                                 rewriter.getDenseI64ArrayAttr(strides));
  newConcatOperand = newSlice.getResult();

  // a.orig.dump();
  // llvm::errs() << "\n";
  // newSlice.dump();
  // llvm::errs() << "perm A = ";
  // for (auto p : a.perm) {
  //   llvm::errs() << p << ", ";
  // }
  // llvm::errs() << "\n";
  // b.orig.dump();
  // llvm::errs() << "\nperm B = ";
  // for (auto p : b.perm) {
  //   llvm::errs() << p << ", ";
  // }

  SmallVector<int64_t> &perm = sliceSizeA < sliceSizeB ? b.perm : a.perm;
  Value origOperand = sliceSizeA < sliceSizeB ? b.orig : a.orig;
  auto origTy = cast<ShapedType>(origOperand.getType());

  SmallVector<int64_t> outputShape(origTy.getShape());
  for (auto [p, d] : llvm::enumerate(perm))
    outputShape[d] = cast<ShapedType>(newConcatOperand.getType()).getDimSize(p);

  if (outputShape.size() != 1)
    newConcatOperand = BroadcastInDimOp::create(
        rewriter, b.src.getLoc(), origTy.clone(outputShape), newConcatOperand,
        rewriter.getDenseI64ArrayAttr(perm));

  return newConcatOperand;
}

LogicalResult
concatBroadcastSliceSimplify(PatternRewriter &rewriter,
                             SmallVectorImpl<Value> &operands, int64_t dim,
                             SmallVectorImpl<Value> &newOperands) {
  bool changed = false;

  for (size_t i = 0, e = operands.size(); i < e; ++i) {
    auto operand = operands[i];

    std::optional<ConcatSlicedElem> curElemOpt =
        findConcatSlicedElem(operand, dim);
    if (!curElemOpt) {
      newOperands.push_back(operand);
      continue;
    }
    ConcatSlicedElem curElem = *curElemOpt;

    while (i + 1 < e) {
      auto otherElemOpt = findConcatSlicedElem(operands[i + 1], dim);
      if (!otherElemOpt) {
        break;
      }

      Value newSlice = mergeConcatSlicedElems(rewriter, curElem, *otherElemOpt);
      if (!newSlice) {
        break;
      }

      changed = true;
      curElemOpt = findConcatSlicedElem(newSlice, dim);
      if (!curElemOpt) {
        // the slice is full
        curElem.orig = newSlice;
        i++;
        break;
      }
      curElem = *curElemOpt;
      i++;
    }

    newOperands.push_back(curElem.orig);
  }

  return success(changed);
}

LogicalResult concatReshapeSliceSimplify(PatternRewriter &rewriter,
                                         SmallVectorImpl<Value> &operands,
                                         int64_t dim,
                                         SmallVectorImpl<Value> &newOperands) {
  bool changed = false;

  for (size_t i = 0, e = operands.size(); i < e; ++i) {
    auto operand = operands[i];
    if (i + 1 >= e) {
      newOperands.push_back(operand);
      continue;
    }

    auto reshape = operand.getDefiningOp<stablehlo::ReshapeOp>();
    if (!reshape) {
      newOperands.push_back(operand);
      continue;
    }

    auto slice = reshape.getOperand().getDefiningOp<stablehlo::SliceOp>();
    if (!slice) {
      newOperands.push_back(operand);
      continue;
    }

    auto otherReshape = operands[i + 1].getDefiningOp<stablehlo::ReshapeOp>();
    if (!otherReshape) {
      newOperands.push_back(operand);
      continue;
    }

    auto otherSlice =
        otherReshape.getOperand().getDefiningOp<stablehlo::SliceOp>();
    if (!otherSlice) {
      newOperands.push_back(operand);
      continue;
    }

    auto sliceTy = dyn_cast<RankedTensorType>(slice.getType());
    auto reshapeTy = dyn_cast<RankedTensorType>(reshape.getType());
    if (!sliceTy || !reshapeTy || !sliceTy.hasStaticShape() ||
        !reshapeTy.hasStaticShape() || sliceTy.getNumElements() == 0 ||
        dim >= reshapeTy.getRank()) {
      newOperands.push_back(operand);
      continue;
    }

    int64_t sliceRank = sliceTy.getRank();
    int64_t sliceDim = -1;
    for (int64_t d = 0; d < sliceRank; ++d) {
      if (canMergeSlicesAlongAxis(d, slice, otherSlice)) {
        sliceDim = d;
        break;
      }
    }

    if (sliceDim == -1) {
      newOperands.push_back(operand);
      continue;
    }

    int64_t pSlice = 1;
    for (int64_t d = 0; d < sliceDim; ++d)
      pSlice *= sliceTy.getDimSize(d);

    int64_t pConcat = 1;
    for (int64_t d = 0; d < dim; ++d)
      pConcat *= reshapeTy.getDimSize(d);

    bool needsTranspose = (pSlice != pConcat);
    int64_t targetDim = -1;

    if (needsTranspose) {
      if (sliceTy.getDimSize(sliceDim) != 1) {
        newOperands.push_back(operand);
        continue;
      }

      SmallVector<int64_t> srcWithoutSliceDim;
      srcWithoutSliceDim.reserve(sliceRank - 1);
      for (int64_t d = 0; d < sliceRank; ++d) {
        if (d != sliceDim)
          srcWithoutSliceDim.push_back(sliceTy.getDimSize(d));
      }

      int64_t prefixProd = 1;
      for (int64_t t = 0, te = srcWithoutSliceDim.size(); t <= te; ++t) {
        if (prefixProd == pConcat) {
          if (targetDim == -1 || t == dim)
            targetDim = t;
        }
        if (t < te)
          prefixProd *= srcWithoutSliceDim[t];
      }

      if (targetDim == -1) {
        newOperands.push_back(operand);
        continue;
      }
    }

    int64_t totalMergeSize = reshapeTy.getDimSize(dim);
    Value newOperand = operand;
    bool mergedAny = false;

    while (i + 1 < e) {
      auto nextReshape = operands[i + 1].getDefiningOp<stablehlo::ReshapeOp>();
      if (!nextReshape)
        break;
      auto nextSlice =
          nextReshape.getOperand().getDefiningOp<stablehlo::SliceOp>();
      if (!nextSlice)
        break;

      if (needsTranspose && nextReshape.getType() != reshape.getType())
        break;

      if (!canMergeSlicesAlongAxis(sliceDim, slice, nextSlice))
        break;

      totalMergeSize +=
          cast<RankedTensorType>(nextReshape.getType()).getDimSize(dim);

      slice = stablehlo::SliceOp::create(
          rewriter, slice->getLoc(), slice.getOperand(),
          slice.getStartIndices(), nextSlice.getLimitIndices(),
          slice.getStrides());
      newOperand = slice.getResult();
      changed = true;
      mergedAny = true;
      i++;
    }

    if (mergedAny) {
      if (needsTranspose) {
        SmallVector<int64_t> permutation;
        permutation.reserve(sliceRank);
        for (int64_t d = 0; d < sliceRank; ++d) {
          if (d != sliceDim)
            permutation.push_back(d);
        }
        permutation.insert(permutation.begin() + targetDim, sliceDim);

        newOperand = stablehlo::TransposeOp::create(rewriter, reshape.getLoc(),
                                                    newOperand, permutation);
      }

      SmallVector<int64_t> newShape = llvm::to_vector(reshapeTy.getShape());
      newShape[dim] = totalMergeSize;
      auto newType =
          RankedTensorType::get(newShape, reshapeTy.getElementType());
      if (newOperand.getType() != newType) {
        newOperand = stablehlo::ReshapeOp::create(rewriter, reshape.getLoc(),
                                                  newType, newOperand);
      }
    }

    newOperands.push_back(newOperand);
  }
  return success(changed);
}

LogicalResult concatSliceSimplify(PatternRewriter &rewriter,
                                  SmallVectorImpl<Value> &operands, int64_t dim,
                                  SmallVectorImpl<Value> &newOperands) {
  bool changed = false;
  for (size_t i = 0, e = operands.size(); i < e; ++i) {
    auto operand = operands[i];
    auto slice = operand.getDefiningOp<stablehlo::SliceOp>();

    if (!slice) {
      newOperands.push_back(operand);
      continue;
    }

    while (i + 1 < e) {
      if (auto otherSlice =
              operands[i + 1].getDefiningOp<stablehlo::SliceOp>()) {
        if (canMergeSlicesAlongAxis(dim, slice, otherSlice)) {
          slice = stablehlo::SliceOp::create(
              rewriter, slice->getLoc(), slice.getOperand(),
              slice.getStartIndices(), otherSlice.getLimitIndices(),
              slice.getStrides());
          changed = true;
          i++;
          continue;
        } else {
          break;
        }
      }

      if (auto otherWrap = operands[i + 1].getDefiningOp<enzymexla::WrapOp>()) {
        auto wrapSlice =
            otherWrap.getOperand().getDefiningOp<stablehlo::SliceOp>();
        if (wrapSlice && wrapSlice.getOperand() == slice.getOperand() &&
            otherWrap.getLhs() != 0) {
          SmallVector<int64_t> wrapStarts =
              llvm::to_vector(wrapSlice.getStartIndices());
          SmallVector<int64_t> wrapLimits =
              llvm::to_vector(wrapSlice.getLimitIndices());
          if (wrapSlice.getStrides()[dim] == 1) {
            wrapStarts[dim] = wrapLimits[dim] - otherWrap.getLhs();
          }
          if (canMergeSlicesAlongAxis(dim, slice.getStartIndices(), wrapStarts,
                                      slice.getLimitIndices(), wrapLimits,
                                      slice.getStrides(),
                                      wrapSlice.getStrides())) {

            changed = true;
            auto c2 = lowerWrap(otherWrap, rewriter, /*replace*/ false);
            auto newSlice = stablehlo::SliceOp::create(
                rewriter, slice->getLoc(), slice.getOperand(),
                slice.getStartIndices(), wrapLimits, slice.getStrides());
            newOperands.push_back(newSlice);
            for (int i = 1; i < c2.getOperands().size(); i++) {
              newOperands.push_back(c2.getOperands()[i]);
            }
            i++;
            slice = nullptr;
            break;
          } else {
            break;
          }
        }
      }
      break;
    }

    if (slice) {
      newOperands.push_back(slice.getResult());
    }
  }

  return success(changed);
}

// A splat constant, also through slices of it.
static std::optional<Attribute> splatOf(Value v) {
  while (auto slice = v.getDefiningOp<stablehlo::SliceOp>())
    v = slice.getOperand();
  SplatElementsAttr splat;
  if (matchPattern(v, m_Constant(&splat)))
    return splat.getSplatValue<Attribute>();
  if (auto cst = v.getDefiningOp<sdy::ConstantOp>())
    if (auto splat = dyn_cast<SplatElementsAttr>(cst.getValue()))
      return splat.getSplatValue<Attribute>();
  return std::nullopt;
}

// The scalar a broadcast of a scalar broadcasts, also through slices of it.
static Value broadcastScalarOf(Value v) {
  while (auto slice = v.getDefiningOp<stablehlo::SliceOp>())
    v = slice.getOperand();
  auto bcast = v.getDefiningOp<stablehlo::BroadcastInDimOp>();
  if (bcast &&
      cast<RankedTensorType>(bcast.getOperand().getType()).getRank() == 0)
    return bcast.getOperand();
  return nullptr;
}

// The window of `v` as a piece: that of `window` when given, of `v` itself
// when it is a slice, else all of it.
static void pieceWindow(Value v, stablehlo::SliceOp window, Value &source,
                        SmallVectorImpl<int64_t> &starts,
                        SmallVectorImpl<int64_t> &limits,
                        SmallVectorImpl<int64_t> &strides) {
  auto slice = window ? window : v.getDefiningOp<stablehlo::SliceOp>();
  if (slice) {
    source = window ? v : slice.getOperand();
    starts.assign(slice.getStartIndices().begin(),
                  slice.getStartIndices().end());
    limits.assign(slice.getLimitIndices().begin(),
                  slice.getLimitIndices().end());
    strides.assign(slice.getStrides().begin(), slice.getStrides().end());
    return;
  }
  auto ty = cast<RankedTensorType>(v.getType());
  source = v;
  starts.assign(ty.getRank(), 0);
  limits.assign(ty.getShape().begin(), ty.getShape().end());
  strides.assign(ty.getRank(), 1);
}

// The classification and, for the one-value kinds, what the one value is
// made of: the splat, the scalar, or the window (starts and strides of the
// first piece, limits of the last).
struct ConcatPiecesInfo {
  ConcatPieces kind;
  Attribute splat;
  Value scalar;
  Value source;
  SmallVector<int64_t> starts, limits, strides;
};

static ConcatPiecesInfo
analyzeConcatPieces(ArrayRef<Value> values,
                    ArrayRef<stablehlo::SliceOp> windows, int64_t dim) {
  assert(values.size() == windows.size() &&
         "one window (or null) per value expected");
  assert(!values.empty() && "no pieces to concatenate");
  ConcatPiecesInfo info;
  if (auto splat = splatOf(values[0]))
    if (llvm::all_of(values, [&](Value v) { return splatOf(v) == splat; })) {
      info.kind = ConcatPieces::OneSplat;
      info.splat = *splat;
      return info;
    }
  if (Value scalar = broadcastScalarOf(values[0]))
    if (llvm::all_of(values,
                     [&](Value v) { return broadcastScalarOf(v) == scalar; })) {
      info.kind = ConcatPieces::OneBroadcast;
      info.scalar = scalar;
      return info;
    }
  pieceWindow(values[0], windows[0], info.source, info.starts, info.limits,
              info.strides);
  for (size_t i = 1; i < values.size(); i++) {
    Value nextSource;
    SmallVector<int64_t> nextStarts, nextLimits, nextStrides;
    pieceWindow(values[i], windows[i], nextSource, nextStarts, nextLimits,
                nextStrides);
    if (nextSource != info.source ||
        !canMergeSlicesAlongAxis(dim, info.starts, nextStarts, info.limits,
                                 nextLimits, info.strides, nextStrides)) {
      info.kind = ConcatPieces::Concatenate;
      return info;
    }
    info.limits = nextLimits;
  }
  info.kind = ConcatPieces::OneWindow;
  return info;
}

// See Utils.h: whether the concatenate of the windows of the values is one
// value already, and of which kind.
ConcatPieces classifyConcatPieces(ArrayRef<Value> values,
                                  ArrayRef<stablehlo::SliceOp> windows,
                                  int64_t dim) {
  return analyzeConcatPieces(values, windows, dim).kind;
}

Value ConcatenatePiecesCreate(PatternRewriter &rewriter, Location loc,
                              ArrayRef<Value> values,
                              ArrayRef<stablehlo::SliceOp> windows,
                              int64_t dim) {
  ConcatPiecesInfo info = analyzeConcatPieces(values, windows, dim);
  if (info.kind == ConcatPieces::OneSplat ||
      info.kind == ConcatPieces::OneBroadcast) {
    SmallVector<int64_t> shape;
    for (auto [i, v] : llvm::enumerate(values)) {
      stablehlo::SliceOp window = windows[i];
      auto ty =
          cast<RankedTensorType>((window ? window.getResult() : v).getType());
      if (i == 0)
        shape.assign(ty.getShape().begin(), ty.getShape().end());
      else
        shape[dim] += ty.getDimSize(dim);
    }
    auto elemTy = cast<RankedTensorType>(values[0].getType()).getElementType();
    if (info.kind == ConcatPieces::OneSplat) {
      auto ty = RankedTensorType::get(shape, elemTy);
      return stablehlo::ConstantOp::create(
          rewriter, loc, ty,
          cast<ElementsAttr>(SplatElementsAttr::get(ty, info.splat)));
    }
    return stablehlo::BroadcastInDimOpCreate(rewriter, loc, info.scalar, shape,
                                             ArrayRef<int64_t>());
  }
  if (info.kind == ConcatPieces::OneWindow)
    return stablehlo::SliceOpCreate(rewriter, loc, info.source, info.starts,
                                    info.limits, info.strides);
  SmallVector<Value> operands;
  operands.reserve(values.size());
  for (auto [i, v] : llvm::enumerate(values)) {
    stablehlo::SliceOp window = windows[i];
    if (window)
      operands.push_back(stablehlo::SliceOpCreate(
          rewriter, loc, v, window.getStartIndices(), window.getLimitIndices(),
          window.getStrides()));
    else
      operands.push_back(v);
  }
  SmallVector<Value> merged;
  (void)concatSliceSimplify(rewriter, operands, dim, merged);
  return ConcatenateOpCreate(rewriter, loc, merged, dim);
}

Value ConcatenateOpCreate(
    OpBuilder &builder, Location loc, ArrayRef<Value> inputs, int64_t dimension,
    std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  assert(inputs.size() >= 1);

  if (inputs.size() == 1) {
    if (auto defSliceOp = inputs[0].getDefiningOp<stablehlo::SliceOp>()) {
      // special case if we are using full slices
      if (defSliceOp.getOperand().getType() == defSliceOp.getType()) {
        return defSliceOp.getOperand();
      }
    }
    return inputs[0];
  }

  auto concatOp =
      stablehlo::ConcatenateOp::create(builder, loc, inputs, dimension);
  if (sharding.has_value()) {
    sdy::setShardings(concatOp, *sharding);
  }
  return concatOp.getResult();
}

Value BroadcastInDimOpCreate(OpBuilder &builder, Location loc, Value input,
                             ArrayRef<int64_t> shape,
                             ArrayRef<int64_t> broadcastDimensions) {
  auto inputTy = cast<RankedTensorType>(input.getType());
  if (inputTy.getShape() == shape &&
      llvm::equal(broadcastDimensions,
                  llvm::seq<int64_t>(0, inputTy.getRank())))
    return input;
  return stablehlo::BroadcastInDimOp::create(
      builder, loc, RankedTensorType::get(shape, inputTy.getElementType()),
      input, broadcastDimensions);
}

Value ReshapeOpCreate(OpBuilder &builder, Location loc, Value input,
                      ArrayRef<int64_t> shape,
                      std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  auto inputTy = cast<RankedTensorType>(input.getType());
  if (inputTy.getShape() == shape) {
    return input;
  }

  for (auto reshape = input.getDefiningOp<stablehlo::ReshapeOp>(); reshape;
       reshape = reshape.getOperand().getDefiningOp<stablehlo::ReshapeOp>())
    if (reshape.getOperand().getType().getShape() == shape)
      return reshape.getOperand();

  RankedTensorType resultTy =
      RankedTensorType::get(shape, inputTy.getElementType());

  if (!resultTy.hasStaticShape()) {
    assert(!inputTy.hasStaticShape());

    int64_t inputDynDim = -1, numStaticInputElements = 1;
    for (auto [i, sz] : llvm::enumerate(inputTy.getShape())) {
      if (sz == ShapedType::kDynamic) {
        if (inputDynDim != -1)
          llvm_unreachable("unsupported: multiple dynamic input dimensions");
        inputDynDim = i;
      } else {
        numStaticInputElements *= sz;
      }
    }

    int64_t outputDynDim = -1, numStaticOutputElements = 1;
    for (auto [i, sz] : llvm::enumerate(shape)) {
      if (sz == ShapedType::kDynamic) {
        if (outputDynDim != -1)
          llvm_unreachable("unsupported: multiple dynamic output dimensions");
        outputDynDim = i;
      } else {
        numStaticOutputElements *= sz;
      }
    }

    // GetDimensionSizeOp returns tensor<index_type> (typically tensor<i32>)
    Value dimSize = stablehlo::GetDimensionSizeOp::create(
        builder, loc, input, builder.getI64IntegerAttr(inputDynDim));
    auto shapeElemType =
        cast<RankedTensorType>(dimSize.getType()).getElementType();

    // outputDynDimSize = inputDynDimSize * numStaticInputElements /
    // numStaticOutputElements
    Value outputDynSize = dimSize;
    if (numStaticInputElements > numStaticOutputElements) {
      int64_t ratio = numStaticInputElements / numStaticOutputElements;
      Value ratioConst = stablehlo::ConstantOp::create(
          builder, loc, makeAttr(dimSize.getType(), ratio));
      outputDynSize =
          stablehlo::MulOp::create(builder, loc, dimSize, ratioConst);
    } else if (numStaticOutputElements > numStaticInputElements) {
      int64_t ratio = numStaticOutputElements / numStaticInputElements;
      Value ratioConst = stablehlo::ConstantOp::create(
          builder, loc, makeAttr(dimSize.getType(), ratio));
      outputDynSize =
          stablehlo::DivOp::create(builder, loc, dimSize, ratioConst);
    }

    // Build constant shape tensor with 0 as placeholder for the dynamic dim.
    // Element type matches GetDimensionSizeOp output (e.g. i32).
    auto shapeTensorTy =
        RankedTensorType::get({(int64_t)shape.size()}, shapeElemType);
    SmallVector<int32_t> staticShapeVals;
    for (auto sz : shape)
      staticShapeVals.push_back(sz == ShapedType::kDynamic ? 0 : sz);
    Value shapeVal = stablehlo::ConstantOp::create(
        builder, loc,
        DenseIntElementsAttr::get(shapeTensorTy, staticShapeVals));

    Value outputDynSizeSlice = stablehlo::ReshapeOp::create(
        builder, loc, RankedTensorType::get({1}, shapeElemType), outputDynSize);

    Value startIndex = stablehlo::ConstantOp::create(
        builder, loc,
        makeAttr(RankedTensorType::get({}, shapeElemType), outputDynDim));

    shapeVal = stablehlo::DynamicUpdateSliceOp::create(
        builder, loc, shapeVal, outputDynSizeSlice, ValueRange{startIndex});

    auto dynReshape = stablehlo::DynamicReshapeOp::create(
        builder, loc, resultTy, input, shapeVal);
    if (sharding.has_value()) {
      sdy::setShardings(dynReshape, *sharding);
    }
    return dynReshape.getResult();
  }

  auto reshapeOp = stablehlo::ReshapeOp::create(builder, loc, resultTy, input);
  if (sharding.has_value()) {
    sdy::setShardings(reshapeOp, *sharding);
  }
  return reshapeOp.getResult();
}

Value TransposeOpCreate(
    OpBuilder &builder, Location loc, Value input,
    ArrayRef<int64_t> permutation,
    std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  if (llvm::is_sorted(permutation)) {
    return input;
  }

  auto transposeOp = stablehlo::TransposeOp::create(
      builder, loc, input, builder.getDenseI64ArrayAttr(permutation));
  if (sharding.has_value()) {
    sdy::setShardings(transposeOp, *sharding);
  }
  return transposeOp.getResult();
}

Value SliceOpCreate(OpBuilder &builder, Location loc, Value input,
                    ArrayRef<int64_t> sliceStarts,
                    ArrayRef<int64_t> sliceLimits,
                    ArrayRef<int64_t> sliceStrides,
                    std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  auto inputShape = cast<RankedTensorType>(input.getType()).getShape();
  bool sliceNeeded = false;
  for (auto [start, limit, stride, shape] :
       llvm::zip_equal(sliceStarts, sliceLimits, sliceStrides, inputShape)) {
    if (start != 0 || limit != shape || stride != 1) {
      sliceNeeded = true;
      break;
    }
  }

  if (sliceNeeded) {
    auto sliceOp = stablehlo::SliceOp::create(builder, loc, input, sliceStarts,
                                              sliceLimits, sliceStrides);
    if (sharding.has_value()) {
      sdy::setShardings(sliceOp, *sharding);
    }
    return sliceOp.getResult();
  }
  return input;
}

Value DynamicSliceOpCreate(
    OpBuilder &builder, Location loc, Value input, ArrayRef<Value> sliceStarts,
    ArrayRef<int64_t> sliceSizes,
    std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  auto inputShape = cast<RankedTensorType>(input.getType()).getShape();
  SmallVector<int64_t> constStarts, constLimits, constStrides;
  bool emitSliceOp = true, warnOutOfBoundsAccess = false;
  for (auto [start, size, shape] :
       llvm::zip_equal(sliceStarts, sliceSizes, inputShape)) {
    APInt constStart;
    if (matchPattern(start, m_ConstantInt(&constStart))) {
      auto constStartInt = constStart.getSExtValue();
      auto limit = constStartInt + size;
      if (limit > shape) {
        emitSliceOp = false;
        warnOutOfBoundsAccess = true;
        break;
      }
      constStarts.push_back(constStartInt);
      constLimits.push_back(limit);
      constStrides.push_back(1);
    } else {
      emitSliceOp = false;
      break;
    }
  }

  if (emitSliceOp) {
    return SliceOpCreate(builder, loc, input, constStarts, constLimits,
                         constStrides);
  }

  auto dsOp = stablehlo::DynamicSliceOp::create(builder, loc, input,
                                                sliceStarts, sliceSizes);
  if (warnOutOfBoundsAccess) {
    dsOp.emitWarning("potential out of bounds indexing detected");
  }
  if (sharding.has_value()) {
    sdy::setShardings(dsOp, *sharding);
  }
  return dsOp.getResult();
}

Type GetDotGeneralResultType(Value lhs, Value rhs, Type resElemType,
                             stablehlo::DotDimensionNumbersAttr dotDims) {
  auto lhsType = cast<RankedTensorType>(lhs.getType());
  auto rhsType = cast<RankedTensorType>(rhs.getType());

  SmallVector<int64_t> resultShape;
  for (auto dim : dotDims.getLhsBatchingDimensions()) {
    resultShape.push_back(lhsType.getDimSize(dim));
  }
  for (size_t i = 0; i < lhsType.getRank(); ++i) {
    if (llvm::is_contained(dotDims.getLhsBatchingDimensions(), i) ||
        llvm::is_contained(dotDims.getLhsContractingDimensions(), i)) {
      continue;
    }
    resultShape.push_back(lhsType.getDimSize(i));
  }
  for (size_t i = 0; i < rhsType.getRank(); ++i) {
    if (llvm::is_contained(dotDims.getRhsBatchingDimensions(), i) ||
        llvm::is_contained(dotDims.getRhsContractingDimensions(), i)) {
      continue;
    }
    resultShape.push_back(rhsType.getDimSize(i));
  }

  return RankedTensorType::get(resultShape, resElemType);
}

SmallVector<int64_t> getInversePermutation(ArrayRef<int64_t> perm) {
  SmallVector<int64_t> res(perm.size(), 0);
  for (auto en : llvm::enumerate(perm)) {
    res[en.value()] = en.index();
  }
  return res;
}

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, stablehlo::SliceOp op) {
  return transposeSliceHelper(transpose, rewriter, op.getStartIndices(),
                              op.getLimitIndices(), op.getStrides());
}

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicSliceOp op) {
  return transposeSliceHelper(transpose, rewriter,
                              llvm::to_vector(op.getStartIndices()),
                              op.getSliceSizes());
}

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               stablehlo::SliceOp op) {
  return transposeLikeSliceHelper(transpose, rewriter, op.getStartIndices(),
                                  op.getLimitIndices(), op.getStrides());
}

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               stablehlo::DynamicSliceOp op) {
  return transposeLikeSliceHelper(transpose, rewriter,
                                  llvm::to_vector(op.getStartIndices()),
                                  op.getSliceSizes());
}

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               ArrayRef<int64_t> starts,
                               ArrayRef<int64_t> limits,
                               ArrayRef<int64_t> strides) {
  SmallVector<int64_t> permutedLimit(transpose.getType().getShape().size(), 1);
  SmallVector<int64_t> permutedStrides(transpose.getType().getShape().size(),
                                       1);
  SmallVector<int64_t> permutedStart(transpose.getType().getShape().size(), 0);
  for (auto [permIndex, i] :
       llvm::enumerate(transpose.getBroadcastDimensions())) {
    permutedStart[i] = starts[permIndex];
    permutedLimit[i] = limits[permIndex];
    permutedStrides[i] = strides[permIndex];
  }
  return SliceOpCreate(rewriter, transpose.getLoc(), transpose.getResult(),
                       permutedStart, permutedLimit, permutedStrides);
}

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               ArrayRef<Value> sliceStarts,
                               ArrayRef<int64_t> sliceSizes) {
  SmallVector<int64_t> sizes(transpose.getType().getShape().size(), 1);
  Type eT = RankedTensorType::get({}, rewriter.getI32Type());
  if (sliceStarts.size())
    eT = sliceStarts[0].getType();
  Value zero = stablehlo::ConstantOp::create(
      rewriter, transpose.getLoc(), eT, cast<ElementsAttr>(makeAttr(eT, 0)));
  SmallVector<Value> starts(transpose.getType().getShape().size(), zero);
  for (auto [i, permIndex] :
       llvm::enumerate(transpose.getBroadcastDimensions())) {
    sizes[permIndex] = sliceSizes[i];
    starts[permIndex] = sliceStarts[i];
  }
  return DynamicSliceOpCreate(rewriter, transpose.getLoc(),
                              transpose.getResult(), starts, sizes);
}

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, ArrayRef<int64_t> starts,
                           ArrayRef<int64_t> limits,
                           ArrayRef<int64_t> strides) {
  auto permutation = transpose.getPermutation();
  SmallVector<int64_t> permutedStart(permutation.size()),
      permutedLimit(permutation.size()), permutedStrides(permutation.size());
  for (auto [i, permIndex] : llvm::enumerate(permutation)) {
    permutedStart[i] = starts[permIndex];
    permutedLimit[i] = limits[permIndex];
    permutedStrides[i] = strides[permIndex];
  }
  return SliceOpCreate(rewriter, transpose.getLoc(), transpose.getResult(),
                       permutedStart, permutedLimit, permutedStrides);
}

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           ArrayRef<Value> sliceStarts,
                           ArrayRef<int64_t> sliceSizes) {
  auto permutation = transpose.getPermutation();
  SmallVector<int64_t> sizes(permutation.size());
  SmallVector<Value> starts(permutation.size());
  for (auto [i, permIndex] : llvm::enumerate(permutation)) {
    sizes[i] = sliceSizes[permIndex];
    starts[i] = sliceStarts[permIndex];
  }
  return DynamicSliceOpCreate(rewriter, transpose.getLoc(),
                              transpose.getResult(), starts, sizes);
}

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, stablehlo::SliceOp op) {
  return sliceTransposeHelper(transpose, rewriter, op.getStartIndices(),
                              op.getLimitIndices(), op.getStrides());
}

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicSliceOp op) {
  return sliceTransposeHelper(transpose, rewriter,
                              llvm::to_vector(op.getStartIndices()),
                              op.getSliceSizes());
}

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicUpdateSliceOp op) {
  auto inversePermutation = getInversePermutation(transpose.getPermutation());
  auto newUpdate = TransposeOpCreate(rewriter, transpose->getLoc(),
                                     op.getUpdate(), inversePermutation);
  SmallVector<Value> starts;
  for (auto ind : inversePermutation) {
    starts.push_back(op.getStartIndices()[ind]);
  }
  return stablehlo::DynamicUpdateSliceOp::create(
      rewriter, transpose->getLoc(), transpose.getOperand(), newUpdate, starts);
}

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, ArrayRef<int64_t> starts,
                           ArrayRef<int64_t> limits,
                           ArrayRef<int64_t> strides) {
  SmallVector<int64_t> start, end, step;
  for (auto ind : getInversePermutation(transpose.getPermutation())) {
    start.push_back(starts[ind]);
    end.push_back(limits[ind]);
    step.push_back(strides[ind]);
  }
  return SliceOpCreate(rewriter, transpose.getLoc(), transpose.getOperand(),
                       start, end, step);
}

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           ArrayRef<Value> sliceStarts,
                           ArrayRef<int64_t> sliceSizes) {
  SmallVector<int64_t> sizes;
  SmallVector<Value> starts;
  for (auto ind : getInversePermutation(transpose.getPermutation())) {
    sizes.push_back(sliceSizes[ind]);
    starts.push_back(sliceStarts[ind]);
  }
  return DynamicSliceOpCreate(rewriter, transpose.getLoc(),
                              transpose.getOperand(), starts, sizes);
}

bool isFusible(stablehlo::TransposeOp transpose, Operation *op) {
  if (isa<stablehlo::TransposeOp, stablehlo::BroadcastInDimOp,
          stablehlo::DotGeneralOp>(op)) {
    return true;
  }

  SplatElementsAttr splat;
  if (matchPattern(op, m_Constant(&splat))) {
    return true;
  }

  if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(op)) {
    auto inputType = cast<RankedTensorType>(reshapeOp.getOperand().getType());
    auto outputType = cast<RankedTensorType>(reshapeOp.getResult().getType());

    auto insertionDims = findReshapeInsertionDims(inputType, outputType);
    if (!insertionDims.empty()) { // fused to a broadcast_in_dim
      return true;
    }

    if (reshapeIsTranspose(reshapeOp)) { // transpose_tranpose elimination
      return true;
    }
  }

  return false;
}

bool isFusible(stablehlo::BroadcastInDimOp transpose, Operation *op) {
  if (isa<stablehlo::TransposeOp, stablehlo::BroadcastInDimOp,
          stablehlo::DotGeneralOp>(op)) {
    return true;
  }

  SplatElementsAttr splat;
  if (matchPattern(op, m_Constant(&splat))) {
    return true;
  }

  if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(op)) {
    auto inputType = cast<RankedTensorType>(reshapeOp.getOperand().getType());
    auto outputType = cast<RankedTensorType>(reshapeOp.getResult().getType());

    auto insertionDims = findReshapeInsertionDims(inputType, outputType);
    if (!insertionDims.empty()) { // fused to a broadcast_in_dim
      return true;
    }

    if (reshapeIsTranspose(reshapeOp)) { // transpose_tranpose elimination
      return true;
    }
  }

  return false;
}

bool isFusible(Operation *op, stablehlo::ReshapeOp reshape) {
  return TypeSwitch<Operation *, bool>(op)
      .Case<stablehlo::ReshapeOp>([](auto prevOp) { return true; })
      .Case<stablehlo::BroadcastInDimOp>([&](auto prevOp) {
        if (isInsertDimOp(reshape)) {
          return true;
        }
        auto deletionDims = findReshapeInsertionDims(
            reshape.getType(), reshape.getOperand().getType());
        if (!deletionDims.empty()) {
          SmallVector<int64_t> bcastInsertionDims;
          getSingletonInsertionDims(prevOp, bcastInsertionDims);
          // if all of the dims deleted we part of the insertion dims, we can
          // do the fusion
          if (!bcastInsertionDims.empty()) {
            return llvm::all_of(deletionDims, [&](auto delDim) {
              return llvm::is_contained(bcastInsertionDims, delDim);
            });
          }
        }
        return false;
      })
      .Case<stablehlo::ReduceOp>(
          [&](auto redOp) { return isDeleteDimOp(reshape); })
      .Default([](auto other) { return matchPattern(other, m_Constant()); });
}

bool isFusible(Operation *op, stablehlo::BroadcastInDimOp bcast) {
  return TypeSwitch<Operation *, bool>(op)
      .Case<stablehlo::TransposeOp, stablehlo::BroadcastInDimOp>(
          [](auto prevOp) { return true; })
      .Case<stablehlo::ReshapeOp>(
          [](auto reshape) { return isInsertDimOp(reshape); })
      .Default([](auto other) { return matchPattern(other, m_Constant()); });
}

bool IsTensorFilled(Value input) {
  // Use a worklist-based approach to traverse the SSA def-use chain
  // and determine if the value is known to be a dense (fully-populated)
  // matrix.
  //
  // A value is considered dense if it comes from:
  // - stablehlo ops (except custom_call) - they produce dense outputs if
  // inputs are dense
  // - Block arguments (conservatively assume not dense)
  // - CallOpInterface - check the function body's return values
  SymbolTableCollection symbolTable;

  std::deque<Value> worklist;
  llvm::DenseSet<Value> visited;

  worklist.push_back(input);

  while (!worklist.empty()) {
    Value current = worklist.front();
    worklist.pop_front();

    if (visited.contains(current)) {
      continue;
    }
    visited.insert(current);

    if (matchPattern(current, m_Constant())) { // constants are always filled
      continue;
    }

    // TODO: If this is not a call op, instead it is a region of ops like
    // scatter / while, we can analyze the inputs to infer this.
    // Block arguments are considered dense (inputs to functions)
    if (auto blockArg = dyn_cast<BlockArgument>(current)) {
      return false;
    }

    Operation *op = current.getDefiningOp();
    if (!op) {
      return false;
    }

    // Handle enzymexla dialect ops with special triangular semantics
    if (auto syrkOp = dyn_cast<enzymexla::SyrkOp>(op)) {
      // syrk produces a dense output only if output_uplo is F (full)
      if (syrkOp.getOutputUplo() != enzymexla::LapackUplo::F) {
        return false;
      }
      continue;
    }

    // Handle CallOpInterface - check the function body
    if (auto callOp = dyn_cast<CallOpInterface>(op)) {
      mlir::ModuleOp modOp = op->getParentOfType<ModuleOp>();
      if (!modOp) {
        return false;
      }
      symbolTable.getSymbolTable(modOp);

      auto callable = callOp.resolveCallableInTable(&symbolTable);
      if (auto funcOp = dyn_cast_or_null<FunctionOpInterface>(callable)) {
        // Find which result index corresponds to our value
        size_t resultIdx = cast<OpResult>(current).getResultNumber();

        // Check function body for return values
        if (!funcOp.isExternal() && !funcOp.getBlocks().empty()) {
          for (Block &block : funcOp.getBlocks()) {
            auto term = block.getTerminator();
            if (!term || resultIdx >= term->getNumResults()) {
              return false;
            }
            worklist.push_back(term->getOperand(resultIdx));
          }
          continue;
        }
      }

      // If we can't resolve the call, conservatively assume not dense
      return false;
    }

    // Handle stablehlo custom_call - conservatively not dense
    if (isa<stablehlo::CustomCallOp>(op)) {
      return false;
    }

    // All other stablehlo ops produce dense outputs
    if (op->getDialect()->getNamespace() == "stablehlo") {
      // Add operands to worklist to continue the traversal
      // Most stablehlo ops preserve density, so we just need to check
      // that all inputs are also dense
      for (auto operand : op->getOperands()) {
        worklist.push_back(operand);
      }
      continue;
    }

    // For other dialects/ops, conservatively not dense
    return false;
  }

  return true;
}

void ExtractBlockIntoFunction(Block *block, ModuleOp modOp, func::FuncOp &func,
                              llvm::SetVector<Value> &capturedValues,
                              llvm::SmallVectorImpl<Type> &resultTypes,
                              OpBuilder &builder) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(modOp.getBody());

  auto retOp = block->getTerminator();
  assert(retOp && "expected block to have a terminator");

  mlir::SymbolTable symbolTable(modOp);

  // traverse the block. we fail if the value is defined outside the block and
  // is not a constant
  llvm::MapVector<Value, DenseElementsAttr> constValMap;
  int64_t argNumCounter = block->getNumArguments();
  SmallVector<int64_t> additionalInputNum;
  for (auto &innerOp : block->getOperations()) {
    for (auto operand : innerOp.getOperands()) {
      if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
        if (blockArg.getOwner() == block) {
          continue;
        }
      } else if (auto defOp = operand.getDefiningOp()) {
        if (defOp->getBlock() == block) {
          continue;
        }
      } else {
        llvm_unreachable("unknown operand kind");
      }

      // Operand is a constant - that's fine, we'll clone it
      DenseElementsAttr attr;
      if (matchPattern(operand, m_Constant(&attr))) {
        constValMap[operand] = attr;
        continue;
      }

      if (!capturedValues.contains(operand)) {
        capturedValues.insert(operand);
        additionalInputNum.push_back(argNumCounter++);
      }
    }
  }

  auto funcArgTypes = llvm::to_vector(block->getArgumentTypes());
  for (auto addInput : capturedValues) {
    funcArgTypes.push_back(addInput.getType());
  }

  FunctionType calleeType =
      builder.getFunctionType(funcArgTypes, retOp->getOperandTypes());

  func = func::FuncOp::create(builder, retOp->getLoc(),
                              "extract_block_to_function", calleeType);
  func.setPrivate();
  symbolTable.insert(func);

  // Create the function body by cloning the block
  Block *entryBlock = func.addEntryBlock();
  IRMapping mapping;
  for (int64_t i = 0; i < block->getNumArguments(); i++) {
    mapping.map(block->getArgument(i), entryBlock->getArgument(i));
  }

  for (auto [idx, operand] :
       llvm::zip_equal(additionalInputNum, capturedValues)) {
    mapping.map(operand, entryBlock->getArgument(idx));
  }

  builder.setInsertionPointToEnd(entryBlock);
  for (auto &&[operand, attr] : constValMap) {
    auto newConstOp = stablehlo::ConstantOp::create(builder, retOp->getLoc(),
                                                    cast<ElementsAttr>(attr));
    mapping.map(operand, newConstOp);
  }

  for (auto &innerOp : block->without_terminator()) {
    builder.clone(innerOp, mapping);
  }

  // Clone the return op as func.return
  SmallVector<Value> returnValues;
  for (auto op : retOp->getOperands()) {
    returnValues.push_back(mapping.lookup(op));
    resultTypes.push_back(op.getType());
  }
  func::ReturnOp::create(builder, retOp->getLoc(), returnValues);
}

} // namespace stablehlo

} // namespace mlir

// The scalar an LLVM aggregate is made of, and the path to each of its
// leaves in memory order, when every leaf is that one scalar and the layout
// holds no padding; nullopt otherwise.
std::optional<Type>
mlir::enzyme::homogeneousLeaves(Type type, const DataLayout &dataLayout,
                                SmallVectorImpl<SmallVector<int64_t>> &paths) {
  Type leaf;
  SmallVector<int64_t> path;
  std::function<bool(Type)> walk = [&](Type t) -> bool {
    if (auto at = dyn_cast<LLVM::LLVMArrayType>(t)) {
      for (int64_t i = 0; i < at.getNumElements(); ++i) {
        path.push_back(i);
        if (!walk(at.getElementType()))
          return false;
        path.pop_back();
      }
      return true;
    }
    if (auto st = dyn_cast<LLVM::LLVMStructType>(t)) {
      if (st.isOpaque())
        return false;
      for (auto [i, field] : llvm::enumerate(st.getBody())) {
        path.push_back(i);
        if (!walk(field))
          return false;
        path.pop_back();
      }
      return true;
    }
    if (!t.isIntOrFloat())
      return false;
    if (!leaf)
      leaf = t;
    if (leaf != t)
      return false;
    paths.push_back(path);
    return true;
  };
  if (!isa<LLVM::LLVMArrayType, LLVM::LLVMStructType>(type) || !walk(type) ||
      paths.empty() ||
      dataLayout.getTypeSize(type) !=
          (int64_t)paths.size() * dataLayout.getTypeSize(leaf))
    return std::nullopt;
  return leaf;
}

/// Bit width used for overflow-free intermediate integer arithmetic.
static constexpr unsigned kWideIntBits = 128;

/// Sign-extends `value` to a 128-bit `APInt` for overflow-free arithmetic.
static APInt toWideAPInt(int64_t value) {
  return APInt(kWideIntBits, static_cast<uint64_t>(value), /*isSigned=*/true);
}

/// Clamps `value` to `[lowerBound, upperBound]` and narrows it to `int64_t`.
static int64_t clampAPIntToRange(const APInt &value, int64_t lowerBound,
                                 int64_t upperBound) {
  if (value.sle(toWideAPInt(lowerBound)))
    return lowerBound;
  if (value.sge(toWideAPInt(upperBound)))
    return upperBound;
  return value.getSExtValue();
}

/// Evaluates `lhs <direction> rhs` using signed 64-bit integer ordering.
static bool evalSignedComparison(int64_t lhs, int64_t rhs,
                                 stablehlo::ComparisonDirection direction) {
  switch (direction) {
  case stablehlo::ComparisonDirection::EQ:
    return lhs == rhs;
  case stablehlo::ComparisonDirection::NE:
    return lhs != rhs;
  case stablehlo::ComparisonDirection::LT:
    return lhs < rhs;
  case stablehlo::ComparisonDirection::LE:
    return lhs <= rhs;
  case stablehlo::ComparisonDirection::GT:
    return lhs > rhs;
  case stablehlo::ComparisonDirection::GE:
    return lhs >= rhs;
  }
  llvm_unreachable("unhandled ComparisonDirection");
}

LogicalResult mlir::enzyme::ClampedAffineAxis::normalize() {
  if (numIters < 1)
    return failure();
  if (minBound && maxBound && *minBound > *maxBound)
    return failure();
  if (minBound && maxBound && *minBound == *maxBound) {
    *this = constant(*minBound, numIters);
    return success();
  }
  if (stride == 0 || numIters == 1) {
    int64_t clampedValue = offset;
    if (minBound && clampedValue < *minBound)
      clampedValue = *minBound;
    if (maxBound && clampedValue > *maxBound)
      clampedValue = *maxBound;
    *this = constant(clampedValue, numIters);
    return success();
  }
  APInt wideEnd =
      toWideAPInt(offset) + toWideAPInt(stride) * toWideAPInt(numIters - 1);
  std::optional<int64_t> endVal = wideEnd.trySExtValue();
  if (!endVal)
    return failure();
  int64_t rawMin = std::min(offset, *endVal);
  int64_t rawMax = std::max(offset, *endVal);

  if (minBound && *minBound <= rawMin)
    minBound = std::nullopt;
  if (maxBound && *maxBound >= rawMax)
    maxBound = std::nullopt;

  if (minBound && *minBound >= rawMax) {
    *this = constant(*minBound, numIters);
    return success();
  }
  if (maxBound && *maxBound <= rawMin) {
    *this = constant(*maxBound, numIters);
    return success();
  }
  return success();
}

int64_t mlir::enzyme::ClampedAffineAxis::evalAt(int64_t iterIdx) const {
  assert(iterIdx >= 0 && iterIdx < numIters && "iteration index out of range");
  APInt value =
      toWideAPInt(offset) + toWideAPInt(stride) * toWideAPInt(iterIdx);
  if (minBound) {
    APInt lower = toWideAPInt(*minBound);
    if (value.slt(lower))
      value = lower;
  }
  if (maxBound) {
    APInt upper = toWideAPInt(*maxBound);
    if (value.sgt(upper))
      value = upper;
  }
  return value.getSExtValue();
}

std::optional<std::pair<int64_t, int64_t>>
mlir::enzyme::ClampedAffineAxis::getRange() const {
  if (numIters < 1)
    return std::nullopt;
  if (minBound && maxBound && *minBound > *maxBound)
    return std::nullopt;
  int64_t rangeMin = offset;
  int64_t rangeMax = offset;
  if (stride != 0 && numIters > 1) {
    APInt wideEnd =
        toWideAPInt(offset) + toWideAPInt(stride) * toWideAPInt(numIters - 1);
    std::optional<int64_t> endVal = wideEnd.trySExtValue();
    if (!endVal)
      return std::nullopt;
    rangeMin = std::min(offset, *endVal);
    rangeMax = std::max(offset, *endVal);
  }
  if (minBound) {
    rangeMin = std::max(rangeMin, *minBound);
    rangeMax = std::max(rangeMax, *minBound);
  }
  if (maxBound) {
    rangeMin = std::min(rangeMin, *maxBound);
    rangeMax = std::min(rangeMax, *maxBound);
  }
  return std::make_pair(rangeMin, rangeMax);
}

LogicalResult mlir::enzyme::ClampedAffineAxis::addConst(int64_t delta) {
  APInt wideDelta = toWideAPInt(delta);
  std::optional<int64_t> newOffset =
      (toWideAPInt(offset) + wideDelta).trySExtValue();
  if (!newOffset)
    return failure();
  std::optional<int64_t> newMin;
  std::optional<int64_t> newMax;
  if (minBound) {
    newMin = (toWideAPInt(*minBound) + wideDelta).trySExtValue();
    if (!newMin)
      return failure();
  }
  if (maxBound) {
    newMax = (toWideAPInt(*maxBound) + wideDelta).trySExtValue();
    if (!newMax)
      return failure();
  }
  ClampedAffineAxis updated{numIters, stride, *newOffset, newMin, newMax};
  if (failed(updated.normalize()))
    return failure();
  *this = updated;
  return success();
}

LogicalResult mlir::enzyme::ClampedAffineAxis::mulConst(int64_t factor) {
  if (numIters < 1)
    return failure();
  if (factor == 0) {
    *this = constant(0, numIters);
    return success();
  }
  APInt wideFactor = toWideAPInt(factor);
  std::optional<int64_t> newStride =
      (toWideAPInt(stride) * wideFactor).trySExtValue();
  std::optional<int64_t> newOffset =
      (toWideAPInt(offset) * wideFactor).trySExtValue();
  if (!newStride || !newOffset)
    return failure();
  std::optional<int64_t> newMin;
  std::optional<int64_t> newMax;
  if (factor > 0) {
    if (minBound) {
      newMin = (toWideAPInt(*minBound) * wideFactor).trySExtValue();
      if (!newMin)
        return failure();
    }
    if (maxBound) {
      newMax = (toWideAPInt(*maxBound) * wideFactor).trySExtValue();
      if (!newMax)
        return failure();
    }
  } else {
    // Negating swaps lower and upper clamp bounds.
    if (maxBound) {
      newMin = (toWideAPInt(*maxBound) * wideFactor).trySExtValue();
      if (!newMin)
        return failure();
    }
    if (minBound) {
      newMax = (toWideAPInt(*minBound) * wideFactor).trySExtValue();
      if (!newMax)
        return failure();
    }
  }
  ClampedAffineAxis updated{numIters, *newStride, *newOffset, newMin, newMax};
  if (failed(updated.normalize()))
    return failure();
  *this = updated;
  return success();
}

LogicalResult
mlir::enzyme::ClampedAffineAxis::applyLowerClamp(int64_t lowerBound) {
  if (numIters < 1)
    return failure();
  // max(min(x, upper), lower) collapses to `lower` when `lower >= upper`.
  if (maxBound && lowerBound >= *maxBound) {
    *this = constant(lowerBound, numIters);
    return success();
  }
  if (isConstant()) {
    offset = std::max(offset, lowerBound);
    return success();
  }
  minBound = minBound ? std::max(*minBound, lowerBound) : lowerBound;
  return normalize();
}

LogicalResult
mlir::enzyme::ClampedAffineAxis::applyUpperClamp(int64_t upperBound) {
  if (numIters < 1)
    return failure();
  // min(max(x, lower), upper) collapses to `upper` when `upper <= lower`.
  if (minBound && upperBound <= *minBound) {
    *this = constant(upperBound, numIters);
    return success();
  }
  if (isConstant()) {
    offset = std::min(offset, upperBound);
    return success();
  }
  maxBound = maxBound ? std::min(*maxBound, upperBound) : upperBound;
  return normalize();
}

std::optional<mlir::enzyme::ClampedAffineAxis>
mlir::enzyme::ClampedAffineAxis::divExact(int64_t divisor) const {
  if (divisor <= 0)
    return std::nullopt;
  if (stride % divisor != 0 || offset % divisor != 0)
    return std::nullopt;
  if (minBound && *minBound % divisor != 0)
    return std::nullopt;
  if (maxBound && *maxBound % divisor != 0)
    return std::nullopt;
  ClampedAffineAxis quotient;
  quotient.numIters = numIters;
  quotient.stride = stride / divisor;
  quotient.offset = offset / divisor;
  if (minBound)
    quotient.minBound = *minBound / divisor;
  if (maxBound)
    quotient.maxBound = *maxBound / divisor;
  if (failed(quotient.normalize()))
    return std::nullopt;
  return quotient;
}

std::optional<mlir::enzyme::ClampedAffineAxis>
mlir::enzyme::matchClampedAffineSelect(int64_t numIters,
                                       const ClampedAffineAxis &lhs,
                                       const ClampedAffineAxis &rhs,
                                       stablehlo::ComparisonDirection direction,
                                       const ClampedAffineAxis &onTrue,
                                       const ClampedAffineAxis &onFalse) {
  if (numIters < 1)
    return std::nullopt;
  using stablehlo::ComparisonDirection;

  if (lhs.isConstant() && rhs.isConstant()) {
    ClampedAffineAxis folded =
        evalSignedComparison(lhs.offset, rhs.offset, direction) ? onTrue
                                                                : onFalse;
    folded.numIters = numIters;
    if (failed(folded.normalize()))
      return std::nullopt;
    return folded;
  }

  // Direct clamp select: `select(expr <dir> bound, bound, expr)` or swapped.
  {
    ClampedAffineAxis cmpExpr = lhs;
    ClampedAffineAxis cmpConst = rhs;
    ComparisonDirection cmpDir = direction;
    bool hasDirectShape = false;
    if (!lhs.isConstant() && rhs.isConstant()) {
      hasDirectShape = true;
    } else if (lhs.isConstant() && !rhs.isConstant()) {
      cmpExpr = rhs;
      cmpConst = lhs;
      cmpDir = stablehlo::reversedComparisonDirection(direction);
      hasDirectShape = true;
    }
    if (hasDirectShape) {
      int64_t clampBound = cmpConst.offset;
      if (onTrue.isConstant() && onTrue.offset == clampBound &&
          onFalse == cmpExpr) {
        if (cmpDir == ComparisonDirection::LT ||
            cmpDir == ComparisonDirection::LE) {
          ClampedAffineAxis clamped = cmpExpr;
          if (failed(clamped.applyLowerClamp(clampBound)))
            return std::nullopt;
          return clamped;
        }
        if (cmpDir == ComparisonDirection::GT ||
            cmpDir == ComparisonDirection::GE) {
          ClampedAffineAxis clamped = cmpExpr;
          if (failed(clamped.applyUpperClamp(clampBound)))
            return std::nullopt;
          return clamped;
        }
      }
      if (onFalse.isConstant() && onFalse.offset == clampBound &&
          onTrue == cmpExpr) {
        if (cmpDir == ComparisonDirection::GT ||
            cmpDir == ComparisonDirection::GE) {
          ClampedAffineAxis clamped = cmpExpr;
          if (failed(clamped.applyLowerClamp(clampBound)))
            return std::nullopt;
          return clamped;
        }
        if (cmpDir == ComparisonDirection::LT ||
            cmpDir == ComparisonDirection::LE) {
          ClampedAffineAxis clamped = cmpExpr;
          if (failed(clamped.applyUpperClamp(clampBound)))
            return std::nullopt;
          return clamped;
        }
      }
    }
  }

  // Boundary-comparison select: require unclamped comparison operands so the
  // predicate `slope * iterIdx + constantTerm <dir> 0` holds on one interval.
  if (lhs.isClamped() || rhs.isClamped())
    return std::nullopt;

  std::optional<int64_t> slopeOpt =
      (toWideAPInt(lhs.stride) - toWideAPInt(rhs.stride)).trySExtValue();
  std::optional<int64_t> constantTermOpt =
      (toWideAPInt(lhs.offset) - toWideAPInt(rhs.offset)).trySExtValue();
  if (!slopeOpt || !constantTermOpt)
    return std::nullopt;
  int64_t slope = *slopeOpt;
  int64_t constantTerm = *constantTermOpt;
  ComparisonDirection cmpDir = direction;
  ClampedAffineAxis trueBranch = onTrue;
  ClampedAffineAxis falseBranch = onFalse;

  if (slope == 0) {
    ClampedAffineAxis folded = evalSignedComparison(constantTerm, 0, cmpDir)
                                   ? trueBranch
                                   : falseBranch;
    folded.numIters = numIters;
    if (failed(folded.normalize()))
      return std::nullopt;
    return folded;
  }

  if (cmpDir == ComparisonDirection::NE) {
    cmpDir = ComparisonDirection::EQ;
    std::swap(trueBranch, falseBranch);
  }
  if (slope < 0) {
    std::optional<int64_t> negatedSlope = (-toWideAPInt(slope)).trySExtValue();
    std::optional<int64_t> negatedConstant =
        (-toWideAPInt(constantTerm)).trySExtValue();
    if (!negatedSlope || !negatedConstant)
      return std::nullopt;
    slope = *negatedSlope;
    constantTerm = *negatedConstant;
    cmpDir = stablehlo::reversedComparisonDirection(cmpDir);
  }

  int64_t matchStart = 0;
  int64_t matchEnd = numIters;
  APInt negatedOffset = -toWideAPInt(constantTerm);
  APInt wideSlope = toWideAPInt(slope);
  switch (cmpDir) {
  case ComparisonDirection::EQ: {
    APInt quotient;
    APInt remainder;
    APInt::sdivrem(negatedOffset, wideSlope, quotient, remainder);
    if (!remainder.isZero() || quotient.isNegative() ||
        quotient.sge(toWideAPInt(numIters))) {
      matchStart = 0;
      matchEnd = 0;
    } else {
      matchStart = quotient.getSExtValue();
      matchEnd = matchStart + 1;
    }
    break;
  }
  case ComparisonDirection::LT: {
    APInt ceilRoot = llvm::APIntOps::RoundingSDiv(negatedOffset, wideSlope,
                                                  APInt::Rounding::UP);
    matchStart = 0;
    matchEnd = clampAPIntToRange(ceilRoot, 0, numIters);
    break;
  }
  case ComparisonDirection::LE: {
    APInt floorRoot = llvm::APIntOps::RoundingSDiv(negatedOffset, wideSlope,
                                                   APInt::Rounding::DOWN);
    matchStart = 0;
    matchEnd = clampAPIntToRange(floorRoot + 1, 0, numIters);
    break;
  }
  case ComparisonDirection::GT: {
    APInt floorRoot = llvm::APIntOps::RoundingSDiv(negatedOffset, wideSlope,
                                                   APInt::Rounding::DOWN);
    matchStart = clampAPIntToRange(floorRoot + 1, 0, numIters);
    matchEnd = numIters;
    break;
  }
  case ComparisonDirection::GE: {
    APInt ceilRoot = llvm::APIntOps::RoundingSDiv(negatedOffset, wideSlope,
                                                  APInt::Rounding::UP);
    matchStart = clampAPIntToRange(ceilRoot, 0, numIters);
    matchEnd = numIters;
    break;
  }
  case ComparisonDirection::NE:
    llvm_unreachable("NE normalized above");
  }

  if (matchStart >= matchEnd) {
    falseBranch.numIters = numIters;
    if (failed(falseBranch.normalize()))
      return std::nullopt;
    return falseBranch;
  }
  if (matchStart == 0 && matchEnd == numIters) {
    trueBranch.numIters = numIters;
    if (failed(trueBranch.normalize()))
      return std::nullopt;
    return trueBranch;
  }

  // Only a prefix/suffix split can match a monotonic clamped-affine axis.
  bool isPrefix = (matchStart == 0);
  bool isSuffix = (matchEnd == numIters);
  if (!isPrefix && !isSuffix)
    return std::nullopt;

  int64_t constStart = 0;
  int64_t constEnd = 0;
  int64_t exprStart = 0;
  int64_t exprEnd = 0;
  int64_t constValue = 0;
  ClampedAffineAxis varyingExpr;
  if (trueBranch.isConstant() && !falseBranch.isConstant()) {
    constValue = trueBranch.offset;
    varyingExpr = falseBranch;
    constStart = matchStart;
    constEnd = matchEnd;
    if (isPrefix) {
      exprStart = matchEnd;
      exprEnd = numIters;
    } else {
      exprStart = 0;
      exprEnd = matchStart;
    }
  } else if (falseBranch.isConstant() && !trueBranch.isConstant()) {
    constValue = falseBranch.offset;
    varyingExpr = trueBranch;
    exprStart = matchStart;
    exprEnd = matchEnd;
    if (isPrefix) {
      constStart = matchEnd;
      constEnd = numIters;
    } else {
      constStart = 0;
      constEnd = matchStart;
    }
  } else {
    return std::nullopt;
  }

  // Monotonicity lets us verify exact equivalence on both intervals from their
  // endpoints alone.
  auto checkCandidate =
      [&](bool isLowerClamp) -> std::optional<ClampedAffineAxis> {
    ClampedAffineAxis candidate = varyingExpr;
    LogicalResult clampStatus = isLowerClamp
                                    ? candidate.applyLowerClamp(constValue)
                                    : candidate.applyUpperClamp(constValue);
    if (failed(clampStatus))
      return std::nullopt;
    if (candidate.evalAt(constStart) != constValue ||
        candidate.evalAt(constEnd - 1) != constValue)
      return std::nullopt;
    int64_t exprFirst = varyingExpr.evalAt(exprStart);
    int64_t exprLast = varyingExpr.evalAt(exprEnd - 1);
    if (isLowerClamp ? std::min(exprFirst, exprLast) < constValue
                     : std::max(exprFirst, exprLast) > constValue)
      return std::nullopt;
    return candidate;
  };

  if (auto candidate = checkCandidate(/*isLowerClamp=*/true))
    return candidate;
  if (auto candidate = checkCandidate(/*isLowerClamp=*/false))
    return candidate;
  return std::nullopt;
}

std::optional<mlir::enzyme::ClampedAffineAxis>
mlir::enzyme::detectClampedAffineRamp(ArrayRef<int64_t> values) {
  int64_t numValues = static_cast<int64_t>(values.size());
  if (numValues < 1)
    return std::nullopt;
  if (numValues == 1)
    return ClampedAffineAxis::constant(values[0], 1);

  int64_t prefixEnd = 0;
  while (prefixEnd + 1 < numValues && values[prefixEnd + 1] == values[0])
    ++prefixEnd;
  if (prefixEnd == numValues - 1)
    return ClampedAffineAxis::constant(values[0], numValues);

  int64_t suffixStart = numValues - 1;
  while (suffixStart > 0 && values[suffixStart - 1] == values[numValues - 1])
    --suffixStart;
  if (prefixEnd >= suffixStart)
    return std::nullopt;

  auto tryAnchor = [&](int64_t candStride,
                       int64_t anchorIdx) -> std::optional<ClampedAffineAxis> {
    if (candStride == 0)
      return std::nullopt;
    std::optional<int64_t> offsetOpt =
        (toWideAPInt(values[anchorIdx]) -
         toWideAPInt(candStride) * toWideAPInt(anchorIdx))
            .trySExtValue();
    if (!offsetOpt)
      return std::nullopt;
    // A clamped end need not repeat (`[0, 2, 5, 8]` is `max(3 * i - 1, 0)`),
    // so seed both bounds from the endpoints; `normalize` drops whichever
    // bound the ramp never reaches.
    auto [lowerBound, upperBound] = std::minmax(values.front(), values.back());
    ClampedAffineAxis candidate{numValues, candStride, *offsetOpt, lowerBound,
                                upperBound};
    if (failed(candidate.normalize()))
      return std::nullopt;
    for (int64_t iterIdx = 0; iterIdx < numValues; ++iterIdx) {
      if (candidate.evalAt(iterIdx) != values[iterIdx])
        return std::nullopt;
    }
    return candidate;
  };

  /// Candidate ramp step paired with an interior anchor index in `values`.
  struct RampCandidate {
    /// Hypothesized constant stride between adjacent unclamped elements.
    int64_t stride;
    /// Index in `values` used to derive the candidate offset.
    int64_t anchorIdx;
  };
  SmallVector<RampCandidate, 3> candidates;
  if (suffixStart - prefixEnd >= 3) {
    // Both `prefixEnd + 1` and `prefixEnd + 2` are strictly interior.
    if (std::optional<int64_t> strideOpt = (toWideAPInt(values[prefixEnd + 2]) -
                                            toWideAPInt(values[prefixEnd + 1]))
                                               .trySExtValue())
      candidates.push_back({*strideOpt, prefixEnd + 1});
  } else if (suffixStart - prefixEnd == 2) {
    if (std::optional<int64_t> leftStride =
            (toWideAPInt(values[prefixEnd + 1]) -
             toWideAPInt(values[prefixEnd]))
                .trySExtValue())
      candidates.push_back({*leftStride, prefixEnd + 1});
    if (std::optional<int64_t> rightStride =
            (toWideAPInt(values[suffixStart]) -
             toWideAPInt(values[prefixEnd + 1]))
                .trySExtValue())
      candidates.push_back({*rightStride, prefixEnd + 1});
  } else {
    if (std::optional<int64_t> stepStride =
            (toWideAPInt(values[suffixStart]) - toWideAPInt(values[prefixEnd]))
                .trySExtValue())
      candidates.push_back({*stepStride, prefixEnd});
  }

  for (const RampCandidate &cand : candidates) {
    if (auto matched = tryAnchor(cand.stride, cand.anchorIdx))
      return matched;
  }
  return std::nullopt;
}

Value mlir::enzyme::emitClampedAxesView(OpBuilder &builder, Location loc,
                                        Value operand,
                                        ArrayRef<ClampedAffineAxis> axes) {
  auto operandTy = dyn_cast<RankedTensorType>(operand.getType());
  if (!operandTy || !operandTy.hasStaticShape())
    return nullptr;
  int64_t rank = operandTy.getRank();
  if (static_cast<int64_t>(axes.size()) != rank)
    return nullptr;

  /// Per-axis slice, edge-repeat, and reversal plan for `emitClampedAxesView`.
  struct AxisPlan {
    /// True if this axis collapses to a single constant index.
    bool isConst = false;
    /// True if the original stride was negative and must be reversed last.
    bool needsReverse = false;
    /// True if at least one clamped prefix or suffix repeat is needed.
    bool activeClamp = false;
    /// Positive step magnitude after factoring out any axis reversal.
    int64_t posStride = 1;
    /// Operand index repeated for the lower-clamped prefix.
    int64_t lowerClampVal = 0;
    /// Operand index repeated for the upper-clamped suffix.
    int64_t upperClampVal = 0;
    /// Number of leading elements clamped to `lowerClampVal`.
    int64_t lowRepeatCount = 0;
    /// Number of unclamped interior elements sliced linearly.
    int64_t midCount = 0;
    /// Number of trailing elements clamped to `upperClampVal`.
    int64_t highRepeatCount = 0;
    /// First operand index of the unclamped interior segment.
    int64_t midStart = 0;
    /// Last operand index of the unclamped interior segment.
    int64_t midLast = 0;
    /// Inclusive lower bound of the axis bounding box in `operand`.
    int64_t minIdx = 0;
    /// Inclusive upper bound of the axis bounding box in `operand`.
    int64_t maxIdx = 0;
  };

  SmallVector<AxisPlan> plans(rank);
  SmallVector<int64_t> boxStarts(rank);
  SmallVector<int64_t> boxLimits(rank);
  SmallVector<int64_t> boxStrides(rank);
  SmallVector<int64_t> reverseDims;

  for (int64_t dim = 0; dim < rank; ++dim) {
    int64_t dimSize = operandTy.getDimSize(dim);
    if (dimSize <= 0)
      return nullptr;

    ClampedAffineAxis axis = axes[dim];
    if (failed(axis.normalize()))
      return nullptr;
    auto range = axis.getRange();
    if (!range || range->first < 0 || range->second >= dimSize)
      return nullptr;

    AxisPlan &plan = plans[dim];
    if (axis.isConstant()) {
      plan.isConst = true;
      plan.minIdx = axis.offset;
      plan.maxIdx = axis.offset;
      boxStarts[dim] = axis.offset;
      boxLimits[dim] = axis.offset + 1;
      boxStrides[dim] = 1;
      continue;
    }

    int64_t numIters = axis.numIters;
    int64_t stride = axis.stride;
    int64_t offset = axis.offset;
    if (stride < 0) {
      plan.needsReverse = true;
      reverseDims.push_back(dim);
      std::optional<int64_t> revOffset =
          (toWideAPInt(offset) +
           toWideAPInt(stride) * toWideAPInt(numIters - 1))
              .trySExtValue();
      std::optional<int64_t> posStride = (-toWideAPInt(stride)).trySExtValue();
      if (!revOffset || !posStride)
        return nullptr;
      stride = *posStride;
      offset = *revOffset;
    }
    plan.posStride = stride;

    int64_t lowerClampCount = 0;
    if (axis.minBound) {
      plan.lowerClampVal = *axis.minBound;
      APInt diff = toWideAPInt(plan.lowerClampVal) - toWideAPInt(offset);
      if (diff.isStrictlyPositive()) {
        APInt ceilCount = llvm::APIntOps::RoundingSDiv(
            diff, toWideAPInt(stride), APInt::Rounding::UP);
        lowerClampCount = clampAPIntToRange(ceilCount, 0, numIters);
      }
    }
    int64_t upperClampStart = numIters;
    if (axis.maxBound) {
      plan.upperClampVal = *axis.maxBound;
      APInt diff = toWideAPInt(plan.upperClampVal) - toWideAPInt(offset);
      if (diff.isNegative()) {
        upperClampStart = 0;
      } else {
        APInt floorIdx = llvm::APIntOps::RoundingSDiv(diff, toWideAPInt(stride),
                                                      APInt::Rounding::DOWN);
        upperClampStart = clampAPIntToRange(floorIdx + 1, 0, numIters);
      }
    }

    if (lowerClampCount > upperClampStart)
      return nullptr;

    plan.lowRepeatCount = lowerClampCount;
    plan.midCount = upperClampStart - lowerClampCount;
    plan.highRepeatCount = numIters - upperClampStart;
    plan.activeClamp = (plan.lowRepeatCount > 0 || plan.highRepeatCount > 0);

    int64_t minIdx = std::numeric_limits<int64_t>::max();
    int64_t maxIdx = std::numeric_limits<int64_t>::min();
    if (plan.lowRepeatCount > 0) {
      minIdx = std::min(minIdx, plan.lowerClampVal);
      maxIdx = std::max(maxIdx, plan.lowerClampVal);
    }
    if (plan.midCount > 0) {
      std::optional<int64_t> midStartOpt =
          (toWideAPInt(offset) +
           toWideAPInt(stride) * toWideAPInt(lowerClampCount))
              .trySExtValue();
      std::optional<int64_t> midLastOpt =
          (toWideAPInt(offset) +
           toWideAPInt(stride) * toWideAPInt(upperClampStart - 1))
              .trySExtValue();
      if (!midStartOpt || !midLastOpt)
        return nullptr;
      plan.midStart = *midStartOpt;
      plan.midLast = *midLastOpt;
      minIdx = std::min(minIdx, plan.midStart);
      maxIdx = std::max(maxIdx, plan.midLast);
    }
    if (plan.highRepeatCount > 0) {
      minIdx = std::min(minIdx, plan.upperClampVal);
      maxIdx = std::max(maxIdx, plan.upperClampVal);
    }
    if (minIdx < 0 || maxIdx >= dimSize)
      return nullptr;

    plan.minIdx = minIdx;
    plan.maxIdx = maxIdx;
    if (!plan.activeClamp) {
      boxStarts[dim] = plan.midStart;
      boxLimits[dim] = plan.midLast + 1;
      boxStrides[dim] = plan.posStride;
    } else {
      boxStarts[dim] = minIdx;
      boxLimits[dim] = maxIdx + 1;
      boxStrides[dim] = 1;
    }
  }

  Value current = stablehlo::SliceOpCreate(builder, loc, operand, boxStarts,
                                           boxLimits, boxStrides);

  SmallVector<int64_t> identityDims(rank);
  std::iota(identityDims.begin(), identityDims.end(), 0);
  SmallVector<int64_t> unitStrides(rank, 1);

  for (int64_t dim = 0; dim < rank; ++dim) {
    const AxisPlan &plan = plans[dim];
    if (!plan.activeClamp)
      continue;

    auto currentTy = cast<RankedTensorType>(current.getType());
    SmallVector<int64_t> currentShape(currentTy.getShape());
    SmallVector<Value, 3> pieces;

    auto makeRepeatedEdge = [&](int64_t idxInOperand, int64_t count) -> Value {
      SmallVector<int64_t> starts(rank, 0);
      SmallVector<int64_t> limits(currentShape);
      starts[dim] = idxInOperand - plan.minIdx;
      limits[dim] = starts[dim] + 1;
      Value edge = stablehlo::SliceOpCreate(builder, loc, current, starts,
                                            limits, unitStrides);
      if (count > 1) {
        SmallVector<int64_t> bcastShape(currentShape);
        bcastShape[dim] = count;
        edge = stablehlo::BroadcastInDimOpCreate(builder, loc, edge, bcastShape,
                                                 identityDims);
      }
      return edge;
    };

    if (plan.lowRepeatCount > 0)
      pieces.push_back(
          makeRepeatedEdge(plan.lowerClampVal, plan.lowRepeatCount));

    if (plan.midCount > 0) {
      if (plan.posStride == 1 && plan.midStart == plan.minIdx &&
          plan.midLast == plan.maxIdx) {
        pieces.push_back(current);
      } else {
        SmallVector<int64_t> starts(rank, 0);
        SmallVector<int64_t> limits(currentShape);
        SmallVector<int64_t> strides(rank, 1);
        starts[dim] = plan.midStart - plan.minIdx;
        limits[dim] = plan.midLast - plan.minIdx + 1;
        strides[dim] = plan.posStride;
        pieces.push_back(stablehlo::SliceOpCreate(builder, loc, current, starts,
                                                  limits, strides));
      }
    }

    if (plan.highRepeatCount > 0)
      pieces.push_back(
          makeRepeatedEdge(plan.upperClampVal, plan.highRepeatCount));

    current = stablehlo::ConcatenateOpCreate(builder, loc, pieces, dim);
  }

  if (!reverseDims.empty()) {
    current = stablehlo::ReverseOp::create(
        builder, loc, current, builder.getDenseI64ArrayAttr(reverseDims));
  }

  return current;
}
