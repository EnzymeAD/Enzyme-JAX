//===- WhileLoopInfo.h - While Op range analysis --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {

namespace enzyme {

// Whether `v` is defined outside `op` or is a carried argument passed straight
// through. On success `outerValue` is the value outside the loop it equals.
bool isDirectlyInvariant(stablehlo::WhileOp op, Value v, Value &outerValue);
bool isDirectlyInvariant(stablehlo::WhileOp op, Value v);

// Memoized loop-invariance analysis of a while body. Call `invalidate` after
// rewriting the body.
struct WhileLoopInvariance {
  explicit WhileLoopInvariance(stablehlo::WhileOp op_) : op(op_) {}

  // On success `outerValue` is the equal value outside the loop if there is
  // one; otherwise it is null and `canBeHoisted` lists the ops to recompute
  // `v` outside the loop.
  bool isConstantAcrossIterations(Value v);
  bool isConstantAcrossIterations(Value v, Value &outerValue,
                                  SmallVector<Operation *> &canBeHoisted);

  void invalidate() { invarianceCache.clear(); }

private:
  bool computeInvariance(Value v);
  void collectHoistableChain(Value v, SmallVectorImpl<Operation *> &chain);

  stablehlo::WhileOp op;
  DenseMap<Value, bool> invarianceCache;
};

struct WhileLoopInfo {
  struct AffineIndexInfo {
    llvm::APInt scale;
    llvm::APInt offset;
  };

  struct Bounds {
    llvm::APInt min;
    llvm::APInt max;
  };

  WhileLoopInfo(stablehlo::WhileOp op_) : op(op_), invariance(op_) {}

  LogicalResult computeInfo();

  stablehlo::WhileOp getOp() { return op; }

  bool isValid() { return start && limit && foundStep; }
  bool isConstantStart() { return constStart.has_value(); }
  bool isConstantLimit() { return constLimit.has_value(); }
  bool isConstantStep() { return constStep.has_value(); }
  bool isConstant() {
    return isConstantStart() && isConstantLimit() && isConstantStep();
  }

  std::optional<int64_t> getConstantStep() { return constStep; }
  std::optional<int64_t> getConstantStart() { return constStart; }
  std::optional<int64_t> getConstantLimit() { return constLimit; }

  bool isStepOne();

  mlir::Value getStart() { return start; }

  mlir::Value getLimit() { return limit; }

  mlir::Value getStep(OpBuilder &builder, const IRMapping &mapping = {});

  // returns the arg number of the iv. assumes computeInfo() has been called and
  // was successful
  size_t getArgNumber() {
    auto &condBlk = op.getCond().front();
    auto condTerm = cast<stablehlo::ReturnOp>(condBlk.getTerminator());
    auto condV = condTerm->getOperand(0);
    auto cond = condV.getDefiningOp<stablehlo::CompareOp>();
    if (!cond ||
        cond.getComparisonDirection() != stablehlo::ComparisonDirection::LT) {
      return -1;
    }
    auto induct = dyn_cast<BlockArgument>(cond.getOperand(0));
    size_t blockArgNum = induct.getArgNumber();
    return blockArgNum;
  }

  // assumes computeInfo() has been called and was successful
  // returns the induction variable in the body of the while op
  Value getInductionVariable() {
    auto blockArgNum = getArgNumber();
    return blockArgNum == -1 ? nullptr
                             : op.getBody().front().getArgument(blockArgNum);
  }

  int64_t getConstantNumIters();
  Value getNumIters(OpBuilder &builder, const IRMapping &mapping = {});

  // Fills the map of getAffineIndexInfo(). Walks the whole body, so it runs
  // once, on demand; computeInfo() does not need it.
  void propagateAffineIndexInfo();
  // Records `v` as `curInfo` and propagates it to its users, without looking
  // through slices of iotas.
  void propagateAffineIndexInfo(Value v, AffineIndexInfo curInfo,
                                SmallVectorImpl<Value> &newPropagated);

  void propagateBounds();
  void propagateBounds(Value v, Bounds curBounds,
                       SmallVectorImpl<Value> &newPropagated);

  std::optional<Bounds> getBounds(Value v);

  // The map has an entry per value that is affine in the induction variable;
  // in a long loop body that is many entries, so it is handed out by
  // reference. Bind it with `auto &`. Computed on first use.
  const llvm::MapVector<Value, AffineIndexInfo> &getAffineIndexInfo() {
    propagateAffineIndexInfo();
    return affineIndexInfo;
  }

  // The affine form of `v` in the induction variable, or nullopt if it has
  // none. Unlike getAffineIndexInfo(), does not walk the body. Results are
  // memoized, so do not query again after erasing an op that `v`, or the `v` of
  // an earlier query, is computed from.
  std::optional<AffineIndexInfo> getAffineIndexInfo(Value v);

  llvm::MapVector<Value, Bounds> &getBoundsMap() { return boundsMap; }

  unsigned getBoundsBitWidth() const { return boundsBitWidth; }

  // The invariance analysis of the body, shared by every query on this loop.
  // A caller that erases ops of the body invalidates it.
  WhileLoopInvariance &getInvariance() { return invariance; }

  bool canHoistOperationFromLoop(mlir::stablehlo::DynamicSliceOp sliceOp,
                                 SmallVectorImpl<int64_t> &dimensions);
  // Whether hoisting `sliceOp` over `dimensions` out of the loop can succeed,
  // including that the region it sweeps fits `operand`. Pure: callers decide
  // with it before creating any op, so a refused hoist leaves nothing behind.
  bool canHoistOperationFromLoop(Value operand,
                                 mlir::stablehlo::DynamicSliceOp sliceOp,
                                 SmallVectorImpl<int64_t> &dimensions);
  bool slicedRegionFitsOperand(Value operand,
                               mlir::stablehlo::DynamicSliceOp sliceOp,
                               int64_t sliceIndex);
  bool hoistOperationFromLoop(OpBuilder &builder, Value operand,
                              mlir::stablehlo::DynamicSliceOp sliceOp,
                              int64_t sliceIndex, Value &result);
  bool hoistOperationFromLoop(OpBuilder &builder, Value operand,
                              mlir::stablehlo::DynamicSliceOp sliceOp,
                              SmallVectorImpl<int64_t> &dimensions,
                              Value &result);

  bool canHoistOperationFromLoop(mlir::stablehlo::DynamicUpdateSliceOp dusOp,
                                 SmallVectorImpl<int64_t> &dimensions);
  bool hoistOperationFromLoop(OpBuilder &builder, Value operand, Value update,
                              mlir::stablehlo::DynamicUpdateSliceOp dusOp,
                              int64_t dusIndex, Value &result);
  bool hoistOperationFromLoop(OpBuilder &builder, Value operand, Value update,
                              mlir::stablehlo::DynamicUpdateSliceOp dusOp,
                              SmallVectorImpl<int64_t> &dimensions,
                              Value &result);

private:
  stablehlo::WhileOp op;

  mlir::Value start; // guaranteed to dominate the while op
  std::optional<int64_t> constStart;

  mlir::Value limit; // not guaranteed to dominate the while op
  std::optional<int64_t> constLimit;

  mlir::Value step; // not guaranteed to dominate the while op
  APInt stepInt;
  bool foundStep;
  std::optional<int64_t> constStep;

  llvm::MapVector<Value, AffineIndexInfo> affineIndexInfo;
  DenseSet<Value> affineIndexPropagationVisited;
  bool affineIndexInfoPropagated = false;
  // Memo of traceAffineIndexInfo(); nullopt for a value that is not affine.
  DenseMap<Value, std::optional<AffineIndexInfo>> tracedAffineIndexInfo;

  WhileLoopInvariance invariance;

  llvm::MapVector<Value, Bounds> boundsMap;
  unsigned int boundsBitWidth;

  std::optional<Bounds> computeBounds(Operation *op);

  void computeConstantValues();

  bool isConstantValue(Value v, llvm::APInt &constVal);

  std::optional<int64_t> getConstantStepCalculate();
  std::optional<int64_t> getConstantStartCalculate();
  std::optional<int64_t> getConstantLimitCalculate();

  AffineIndexInfo updateAffineIndexInfo(AffineIndexInfo curInfo,
                                        llvm::APInt scale, llvm::APInt offset);

  AffineIndexInfo getInductionVariableInfo();
  std::optional<AffineIndexInfo>
  getUserAffineIndexInfo(Operation *user, AffineIndexInfo curInfo);
  std::optional<AffineIndexInfo> traceAffineIndexInfo(Value v);
};

template <typename OpTy>
void hoistStartIndicesOutsideLoop(OpTy op, OpBuilder &builder,
                                  SmallVectorImpl<Value> &newStartIndices,
                                  SmallVectorImpl<int64_t> &dimensions,
                                  WhileLoopInfo &whileLoopInfo);

void hoistChainOfOps(llvm::MapVector<Value, SmallVector<Operation *>> &hoistMap,
                     OpBuilder &builder, stablehlo::WhileOp whileOp,
                     WhileLoopInfo &info,
                     DenseMap<Value, Value> &hoistedValues);

} // end namespace enzyme

} // namespace mlir
