//===- OnlineCheckpointing.h - Online_r2 for stablehlo::WhileOp -*- C++ -*-===//
//
// Pure-StableHLO Online_r2 (Stumm-Walther 2010) checkpointing for
// stablehlo::WhileOp.  All helpers, the inlined SM, forward augmentation
// use only stablehlo ops — no arith, scf, or memref.
//
// The reverse pass is in StableHLOAutoDiffOpInterfaceImpl.cpp because it
// needs access to AutoDiffWhileRev's SegmentCacheCreatorGuard.
//
// Included from StableHLOAutoDiffOpInterfaceImpl.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEJAX_ONLINE_CHECKPOINTING_H_
#define ENZYMEJAX_ONLINE_CHECKPOINTING_H_

#include "Dialect/Ops.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "stablehlo/dialect/StablehloOps.h"
#include <cstdint>

namespace mlir {
namespace enzyme {
namespace online {

// ─── Attribute helpers ──────────────────────────────────────────────────────

inline bool whileNeedsOnlineCheckpointing(Operation *op) {
  auto enabled = op->getAttrOfType<BoolAttr>("enzyme.enable_checkpointing");
  return enabled && enabled.getValue() &&
         op->hasAttr("enzyme.online_checkpointing");
}

inline std::optional<int64_t> whileGetCheckpointBudget(Operation *op) {
  if (auto a = op->getAttrOfType<IntegerAttr>("enzyme.checkpoint_period"))
    return a.getInt();
  return std::nullopt;
}

// ─── Pure StableHLO scalar helpers ──────────────────────────────────────────

static inline Value shC(OpBuilder &b, Location loc, int64_t v) {
  auto ty = RankedTensorType::get({}, b.getI64Type());
  return stablehlo::ConstantOp::create(
      b, loc, ty, DenseElementsAttr::get(ty, b.getI64IntegerAttr(v)));
}
static inline Value shBool(OpBuilder &b, Location loc, bool v) {
  auto ty = RankedTensorType::get({}, b.getI1Type());
  return stablehlo::ConstantOp::create(
      b, loc, ty,
      DenseElementsAttr::get(ty, b.getIntegerAttr(b.getI1Type(), (int64_t)v)));
}
static inline Value shAdd(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::AddOp::create(b, loc, l, r);
}
static inline Value shSub(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::SubtractOp::create(b, loc, l, r);
}
static inline Value shCmpEQ(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::CompareOp::create(b, loc, (mlir::Value)l, (mlir::Value)r,
                                      stablehlo::ComparisonDirection::EQ);
}
static inline Value shCmpNE(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::CompareOp::create(b, loc, (mlir::Value)l, (mlir::Value)r,
                                      stablehlo::ComparisonDirection::NE);
}
static inline Value shCmpLT(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::CompareOp::create(b, loc, (mlir::Value)l, (mlir::Value)r,
                                      stablehlo::ComparisonDirection::LT);
}
static inline Value shCmpLE(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::CompareOp::create(b, loc, (mlir::Value)l, (mlir::Value)r,
                                      stablehlo::ComparisonDirection::LE);
}
static inline Value shCmpGE(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::CompareOp::create(b, loc, (mlir::Value)l, (mlir::Value)r,
                                      stablehlo::ComparisonDirection::GE);
}
static inline Value shSel(OpBuilder &b, Location loc, Value cond, Value t,
                          Value f) {
  return stablehlo::SelectOp::create(b, loc, cond, t, f);
}
static inline Value shAnd(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::AndOp::create(b, loc, l, r);
}
static inline Value shOr(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::OrOp::create(b, loc, l, r);
}
static inline Value shNot(OpBuilder &b, Location loc, Value v) {
  return stablehlo::NotOp::create(b, loc, v);
}
static inline Value shRem(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::RemOp::create(b, loc, l, r);
}
static inline Value shDiv(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::DivOp::create(b, loc, l, r);
}
static inline Value shMax(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::MaxOp::create(b, loc, l, r);
}
static inline Value shMin(OpBuilder &b, Location loc, Value l, Value r) {
  return stablehlo::MinOp::create(b, loc, l, r);
}

// ─── Tensor scalar load/store ───────────────────────────────────────────────

static inline Value shLoad(OpBuilder &b, Location loc, Value arr, Value slot) {
  auto sliceTy = RankedTensorType::get({1}, b.getI64Type());
  Value slice = stablehlo::DynamicSliceOp::create(
      b, loc, sliceTy, arr, ValueRange{slot}, b.getDenseI64ArrayAttr({1}));
  return stablehlo::ReshapeOp::create(
      b, loc, RankedTensorType::get({}, b.getI64Type()), slice);
}

static inline Value shStore(OpBuilder &b, Location loc, Value arr, Value slot,
                            Value val) {
  auto sliceTy = RankedTensorType::get({1}, b.getI64Type());
  Value reshaped = stablehlo::ReshapeOp::create(b, loc, sliceTy, val);
  return stablehlo::DynamicUpdateSliceOp::create(b, loc, arr.getType(), arr,
                                                 reshaped, ValueRange{slot});
}

// ─── Stacked checkpoint buffer helpers ──────────────────────────────────────

static inline RankedTensorType stackedCkptType(int64_t nSlots,
                                               RankedTensorType origTy) {
  SmallVector<int64_t> shape;
  shape.push_back(nSlots);
  shape.append(origTy.getShape().begin(), origTy.getShape().end());
  return RankedTensorType::get(shape, origTy.getElementType());
}

static inline Value stackedLoad(OpBuilder &b, Location loc, Value arr,
                                Value slot, RankedTensorType origTy) {
  auto arrTy = cast<RankedTensorType>(arr.getType());
  int64_t rank = arrTy.getRank();
  SmallVector<Value> startIndices;
  startIndices.push_back(slot);
  Value zero64 = shC(b, loc, 0);
  for (int64_t i = 1; i < rank; ++i)
    startIndices.push_back(zero64);
  SmallVector<int64_t> sliceSizes;
  sliceSizes.push_back(1);
  sliceSizes.append(origTy.getShape().begin(), origTy.getShape().end());
  SmallVector<int64_t> sliceShape(sliceSizes);
  auto sliceTy = RankedTensorType::get(sliceShape, arrTy.getElementType());
  Value slice = stablehlo::DynamicSliceOp::create(
      b, loc, sliceTy, arr, startIndices, b.getDenseI64ArrayAttr(sliceSizes));
  return stablehlo::ReshapeOp::create(b, loc, origTy, slice);
}

static inline Value stackedStore(OpBuilder &b, Location loc, Value arr,
                                 Value slot, Value val) {
  auto arrTy = cast<RankedTensorType>(arr.getType());
  int64_t rank = arrTy.getRank();
  auto valTy = cast<RankedTensorType>(val.getType());
  SmallVector<int64_t> expandedShape;
  expandedShape.push_back(1);
  expandedShape.append(valTy.getShape().begin(), valTy.getShape().end());
  auto expandedTy =
      RankedTensorType::get(expandedShape, valTy.getElementType());
  Value reshaped = stablehlo::ReshapeOp::create(b, loc, expandedTy, val);
  SmallVector<Value> startIndices;
  startIndices.push_back(slot);
  Value zero64 = shC(b, loc, 0);
  for (int64_t i = 1; i < rank; ++i)
    startIndices.push_back(zero64);
  return stablehlo::DynamicUpdateSliceOp::create(b, loc, arr.getType(), arr,
                                                 reshaped, startIndices);
}

// ─── stablehlo.while / stablehlo.if builders ────────────────────────────────

static inline Operation *shWhile(
    OpBuilder &b, Location loc, ValueRange initArgs,
    llvm::function_ref<Value(OpBuilder &, Location, ValueRange)> condFn,
    llvm::function_ref<SmallVector<Value>(OpBuilder &, Location, ValueRange)>
        bodyFn) {
  SmallVector<Type> types;
  for (auto v : initArgs)
    types.push_back(v.getType());
  auto w = stablehlo::WhileOp::create(b, loc, types, initArgs);
  {
    OpBuilder::InsertionGuard g(b);
    Block *condBlk = b.createBlock(&w.getCond());
    for (auto ty : types)
      condBlk->addArgument(ty, loc);
    b.setInsertionPointToEnd(condBlk);
    Value c = condFn(b, loc, condBlk->getArguments());
    stablehlo::ReturnOp::create(b, loc, ValueRange{c});
  }
  {
    OpBuilder::InsertionGuard g(b);
    Block *bodyBlk = b.createBlock(&w.getBody());
    for (auto ty : types)
      bodyBlk->addArgument(ty, loc);
    b.setInsertionPointToEnd(bodyBlk);
    SmallVector<Value> newArgs = bodyFn(b, loc, bodyBlk->getArguments());
    stablehlo::ReturnOp::create(b, loc, newArgs);
  }
  return w;
}

static inline stablehlo::IfOp
shIf(OpBuilder &b, Location loc, Value cond, TypeRange types,
     llvm::function_ref<SmallVector<Value>(OpBuilder &, Location)> thenFn,
     llvm::function_ref<SmallVector<Value>(OpBuilder &, Location)> elseFn) {
  auto ifOp = stablehlo::IfOp::create(b, loc, types, cond);
  {
    OpBuilder::InsertionGuard g(b);
    b.createBlock(&ifOp.getTrueBranch());
    SmallVector<Value> thenVals = thenFn(b, loc);
    stablehlo::ReturnOp::create(b, loc, thenVals);
  }
  {
    OpBuilder::InsertionGuard g(b);
    b.createBlock(&ifOp.getFalseBranch());
    SmallVector<Value> elseVals = elseFn(b, loc);
    stablehlo::ReturnOp::create(b, loc, elseVals);
  }
  return ifOp;
}

// ─── Block copy helpers ─────────────────────────────────────────────────────

static inline void copyStablehloBlockClean(OpBuilder &builder, Block *b,
                                           IRMapping &mapping) {
  for (auto &op : b->without_terminator()) {
    if (!builder.getInsertionBlock())
      break;
    builder.clone(op, mapping);
  }
}

static inline void copyStablehloBlock(OpBuilder &builder, Block *b,
                                      MGradientUtilsReverse *gutils,
                                      IRMapping &mapping) {
  for (auto &op : b->without_terminator()) {
    for (Value operand : op.getOperands()) {
      if (!mapping.contains(operand) && gutils) {
        if (Value nv = gutils->originalToNewFn.lookupOrNull(operand))
          if (nv)
            mapping.map(operand, nv);
      }
    }
    if (builder.getInsertionBlock())
      builder.clone(op, mapping);
  }
  if (gutils) {
    for (auto [oldVal, newVal] : mapping.getValueMap())
      if (newVal)
        gutils->originalToNewFn.map(oldVal, newVal);
    for (auto [oldOp, newOp] : mapping.getOperationMap())
      if (newOp)
        gutils->originalToNewFn.map(oldOp, newOp);
  }
}

static inline Value evalCondRegion(OpBuilder &builder, Location loc,
                                   stablehlo::WhileOp whileOp,
                                   MGradientUtilsReverse *gutils,
                                   ValueRange iterArgs, IRMapping &outMapping) {
  Block *condBlock = &whileOp.getCond().front();
  for (auto &&[old, nw] : llvm::zip_equal(condBlock->getArguments(), iterArgs))
    outMapping.map(old, nw);
  for (auto &op : condBlock->without_terminator()) {
    for (Value operand : op.getOperands()) {
      if (outMapping.contains(operand))
        continue;
      if (gutils) {
        if (Value nv = gutils->originalToNewFn.lookupOrNull(operand))
          if (nv) {
            outMapping.map(operand, nv);
            continue;
          }
      }
      if (Operation *defOp = operand.getDefiningOp()) {
        if (defOp->getNumOperands() == 0 &&
            defOp->getParentRegion() !=
                builder.getInsertionBlock()->getParent()) {
          auto *localClone = builder.clone(*defOp);
          auto opRes = llvm::cast<mlir::OpResult>(operand);
          outMapping.map(operand,
                         localClone->getResult(opRes.getResultNumber()));
        }
      }
    }
    if (!builder.getInsertionBlock())
      break;
    builder.clone(op, outMapping);
  }
  auto retOp = cast<stablehlo::ReturnOp>(condBlock->getTerminator());
  return outMapping.lookupOrDefault(retOp.getOperand(0));
}

static inline SmallVector<Value> runBodyStep(OpBuilder &builder, Location loc,
                                             stablehlo::WhileOp whileOp,
                                             MGradientUtilsReverse *gutils,
                                             ValueRange iterArgs,
                                             IRMapping &outMapping) {
  Block *bodyBlock = &whileOp.getBody().front();
  if (bodyBlock->getNumArguments() != iterArgs.size())
    return {};
  for (auto &&[old, nw] : llvm::zip_equal(bodyBlock->getArguments(), iterArgs))
    outMapping.map(old, nw);
  if (!builder.getInsertionBlock())
    return {};
  for (auto &op : bodyBlock->without_terminator()) {
    for (Value operand : op.getOperands()) {
      if (outMapping.contains(operand))
        continue;
      if (gutils) {
        if (Value nv = gutils->originalToNewFn.lookupOrNull(operand))
          if (nv) {
            outMapping.map(operand, nv);
            continue;
          }
      }
      if (Operation *defOp = operand.getDefiningOp()) {
        if (defOp->getNumOperands() == 0 &&
            defOp->getParentRegion() !=
                builder.getInsertionBlock()->getParent()) {
          auto *localClone = builder.clone(*defOp);
          auto opRes = llvm::cast<mlir::OpResult>(operand);
          outMapping.map(operand,
                         localClone->getResult(opRes.getResultNumber()));
        }
      }
    }
    if (!builder.getInsertionBlock())
      break;
    builder.clone(op, outMapping);
  }
  auto retOp = cast<stablehlo::ReturnOp>(bodyBlock->getTerminator());
  SmallVector<Value> newArgs;
  for (auto v : retOp.getOperands())
    newArgs.push_back(outMapping.lookupOrDefault(v));
  return newArgs;
}

// ─── ord_ch shift helper ────────────────────────────────────────────────────

static inline Value shOrdChShiftRight(OpBuilder &b, Location loc, Value snaps,
                                      Value kLow, Value ord_ch,
                                      int64_t smSize) {
  Value zero = shC(b, loc, 0);
  Value one = shC(b, loc, 1);
  Value snapsM1 = shSub(b, loc, snaps, one);
  Value loopUB = shSub(b, loc, snapsM1, kLow);
  SmallVector<Value> initArgs = {zero, ord_ch};
  auto w = shWhile(
      b, loc, initArgs,
      [&](OpBuilder &b2, Location l2, ValueRange args) -> Value {
        return shCmpLT(b2, l2, args[0], loopUB);
      },
      [&](OpBuilder &b2, Location l2, ValueRange args) -> SmallVector<Value> {
        Value i = args[0], ch = args[1];
        Value snapsM1b = shSub(b2, l2, snaps, shC(b2, l2, 1));
        Value snapsM2b = shSub(b2, l2, snaps, shC(b2, l2, 2));
        Value k = shSub(b2, l2, snapsM1b, i);
        Value km1 = shSub(b2, l2, snapsM2b, i);
        Value val = shLoad(b2, l2, ch, km1);
        Value newCh = shStore(b2, l2, ch, k, val);
        return {shAdd(b2, l2, i, shC(b2, l2, 1)), newCh};
      });
  return w->getResult(1);
}

// ─── SM result struct ───────────────────────────────────────────────────────

struct SMResult {
  Value action;
  Value check, capo, oldcapoO, t, incr, iter, oldind, ind, old_f, offset;
  Value ch, ord_ch, num_rep;
};

// ─── Inlined Online_r2 state machine ────────────────────────────────────────

static inline SMResult shInlineSM(OpBuilder &b, Location loc, Value check,
                                  Value capo, Value oldcapoO, Value t,
                                  Value incr, Value iter, Value oldind,
                                  Value ind, Value old_f, Value offset,
                                  Value snaps, Value ch, Value ord_ch,
                                  Value num_rep, int64_t smSize) {

  Value zero = shC(b, loc, 0);
  Value one = shC(b, loc, 1);
  Value two = shC(b, loc, 2);
  Value three = shC(b, loc, 3);

  Value actTerminate = zero;
  Value actTakeshot = one;
  Value actAdvance = two;

  Value snapsM1 = shSub(b, loc, snaps, one);
  Value snapsP1 = shAdd(b, loc, snaps, one);
  Value snapsP2 = shAdd(b, loc, snaps, two);

  // Top-level condition: takeshot r=1?
  Value checkLtZero = shCmpLT(b, loc, check, zero);
  Value safeCheck = shSel(b, loc, checkLtZero, zero, check);
  Value chAtCheck = shLoad(b, loc, ch, safeCheck);
  Value chNeqCapo = shCmpNE(b, loc, chAtCheck, capo);
  Value capoLeSnapsM1 = shCmpLE(b, loc, capo, snapsM1);
  Value isTakeshotR1 =
      shOr(b, loc, checkLtZero, shAnd(b, loc, chNeqCapo, capoLeSnapsM1));

  // --- Branch 2: advance r=1 ---
  Value capoLtSnapsM1 = shCmpLT(b, loc, capo, snapsM1);
  Value b2Capo = shAdd(b, loc, oldcapoO, one);

  // --- Branch 3: r=2 ---
  Value chCheck = shLoad(b, loc, ch, check);
  Value r2AdvCond = shCmpEQ(b, loc, chCheck, capo);

  // Branch 3a: advance r=2 (ch[check] == capo)
  Value infCapo = shC(b, loc, 4611686018427387903LL);
  Value ch1 = shLoad(b, loc, ch, one);
  Value case2Capo = shAdd(b, loc, ch1, incr);

  Value iterIsZero = shCmpEQ(b, loc, iter, zero);
  Value chOldind = shLoad(b, loc, ch, oldind);
  Value tP1Div2 = shDiv(b, loc, shAdd(b, loc, t, one), two);
  Value loopUBc3 = shAdd(b, loc, tP1Div2, one);

  auto c3Loop = shWhile(
      b, loc, SmallVector<Value>{zero, chOldind, incr, iter},
      [&](OpBuilder &b2, Location l2, ValueRange a) -> Value {
        return shCmpLT(b2, l2, a[0], loopUBc3);
      },
      [&](OpBuilder &b2, Location l2, ValueRange a) -> SmallVector<Value> {
        return {shAdd(b2, l2, a[0], shC(b2, l2, 1)), shAdd(b2, l2, a[1], a[2]),
                shAdd(b2, l2, a[2], shC(b2, l2, 1)),
                shAdd(b2, l2, a[3], shC(b2, l2, 1))};
      });
  Value c3LoopCapo = c3Loop->getResult(1);
  Value c3LoopIncr = c3Loop->getResult(2);
  Value c3LoopIter = c3Loop->getResult(3);

  Value chInd = shLoad(b, loc, ch, ind);
  Value c3ne0Capo = shAdd(b, loc, chInd, incr);
  Value c3ne0Incr = shAdd(b, loc, incr, one);
  Value c3ne0Iter = shAdd(b, loc, iter, one);

  Value case3Capo = shSel(b, loc, iterIsZero, c3LoopCapo, c3ne0Capo);
  Value case3Incr = shSel(b, loc, iterIsZero, c3LoopIncr, c3ne0Incr);
  Value case3Iter = shSel(b, loc, iterIsZero, c3LoopIter, c3ne0Iter);

  Value capoEqSnapsM1_d = shCmpEQ(b, loc, capo, snapsM1);
  Value tIsZero_d = shCmpEQ(b, loc, t, zero);
  Value iterLtOffset_d = shCmpLT(b, loc, iter, offset);
  Value offsetIs1_d = shCmpEQ(b, loc, offset, one);
  Value defCapoSnapsM1 = shAdd(b, loc, capo, two);
  Value defCapoT0 = shSel(b, loc, iterLtOffset_d, shAdd(b, loc, capo, one),
                          shAdd(b, loc, capo, two));
  Value defTNew = shSel(b, loc, offsetIs1_d, shAdd(b, loc, t, one), t);
  Value defActD = shSel(b, loc, capoEqSnapsM1_d, actAdvance,
                        shSel(b, loc, tIsZero_d, actAdvance, actTerminate));
  Value defCapoD = shSel(b, loc, capoEqSnapsM1_d, defCapoSnapsM1,
                         shSel(b, loc, tIsZero_d, defCapoT0, capo));
  Value defIndD = shSel(b, loc, capoEqSnapsM1_d, snapsM1, ind);
  Value defTD =
      shSel(b, loc, capoEqSnapsM1_d, t, shSel(b, loc, tIsZero_d, defTNew, t));

  Value is1 = shCmpEQ(b, loc, snaps, one);
  Value is2 = shCmpEQ(b, loc, snaps, two);
  Value is3 = shCmpEQ(b, loc, snaps, three);
  Value notIs123 = shAnd(
      b, loc,
      shAnd(b, loc, shCmpNE(b, loc, snaps, one), shCmpNE(b, loc, snaps, two)),
      shCmpNE(b, loc, snaps, three));

  Value a3aFinalCapo = shSel(
      b, loc, is1, infCapo,
      shSel(b, loc, is2, case2Capo, shSel(b, loc, is3, case3Capo, defCapoD)));
  Value a3aFinalIncr = shSel(b, loc, is3, case3Incr, incr);
  Value a3aFinalIter = shSel(b, loc, is3, case3Iter, iter);
  Value a3aFinalInd = shSel(b, loc, notIs123, defIndD, ind);
  Value a3aFinalT = shSel(b, loc, notIs123, defTD, t);
  Value a3aFinalAct = shSel(b, loc, notIs123, defActD, actAdvance);

  // Branch 3b: takeshot r=2
  Value b3b_is2_ch = shStore(b, loc, ch, one, capo);
  Value b3b_is2_incr = shAdd(b, loc, incr, one);

  Value b3b_is3_ch = shStore(b, loc, ch, ind, capo);
  Value numRep1 = shLoad(b, loc, num_rep, one);
  Value iterEqNR1 = shCmpEQ(b, loc, iter, numRep1);
  Value newNR1 = shAdd(b, loc, numRep1, one);
  Value newNr_upd = shStore(b, loc, num_rep, one, newNR1);
  Value remVal = shRem(b, loc, newNR1, two);
  Value newIndNR1 = shSub(b, loc, two, remVal);
  Value nr1_iter = shSel(b, loc, iterEqNR1, zero, iter);
  Value nr1_t = shSel(b, loc, iterEqNR1, shAdd(b, loc, t, one), t);
  Value nr1_oldind = shSel(b, loc, iterEqNR1, ind, oldind);
  Value nr1_ind = shSel(b, loc, iterEqNR1, newIndNR1, ind);
  Value nr1_incr = shSel(b, loc, iterEqNR1, one, incr);
  Value nr1_num_rep = shSel(b, loc, iterEqNR1, newNr_upd, num_rep);
  Value b3b_is3_check = ind;

  Value isDefault_b =
      shAnd(b, loc, shCmpNE(b, loc, snaps, two), shCmpNE(b, loc, snaps, three));
  Value capoLtSnapsP2 = shCmpLT(b, loc, capo, snapsP2);
  Value capoEqSnapsP1 = shCmpEQ(b, loc, capo, snapsP1);

  Value defA_ch = shStore(b, loc, ch, ind, capo);
  Value ordSnapsM1 = shLoad(b, loc, ord_ch, snapsM1);
  Value rot1OrdCh = shOrdChShiftRight(b, loc, snaps, one, ord_ch, smSize);
  Value rot1OrdCh2 = shStore(b, loc, rot1OrdCh, one, ordSnapsM1);
  Value rot1Check = ind;
  Value rot1Incr = two;
  Value rot1Oldind = ordSnapsM1;
  Value rot1Ind = two;
  Value defA_check = shSel(b, loc, capoEqSnapsP1, rot1Check, ind);
  Value defA_incr = shSel(b, loc, capoEqSnapsP1, rot1Incr, incr);
  Value defA_oldind = shSel(b, loc, capoEqSnapsP1, rot1Oldind, oldind);
  Value defA_ind = shSel(b, loc, capoEqSnapsP1, rot1Ind, ind);
  Value defA_ordCh = shSel(b, loc, capoEqSnapsP1, rot1OrdCh2, ord_ch);

  Value tIsZero_b = shCmpEQ(b, loc, t, zero);
  Value iterEqOff_b = shCmpEQ(b, loc, iter, offset);
  Value rot2Ch = shStore(b, loc, ch, ordSnapsM1, capo);
  Value rot2OrdCh = shOrdChShiftRight(b, loc, snaps, incr, ord_ch, smSize);
  Value rot2OrdCh2 = shStore(b, loc, rot2OrdCh, incr, ordSnapsM1);
  Value rot2Incr = shAdd(b, loc, incr, one);
  Value rot2Ind = rot2Incr;

  Value ordChInd_b = shLoad(b, loc, ord_ch, ind);
  Value simCh = shStore(b, loc, ch, ordChInd_b, capo);
  Value simIter = shAdd(b, loc, iter, one);
  Value simInd = shAdd(b, loc, ind, one);

  Value tIsZeroAndIterEqOff = shAnd(b, loc, tIsZero_b, iterEqOff_b);
  Value tIsZeroAndNotOff = shAnd(b, loc, tIsZero_b, shNot(b, loc, iterEqOff_b));
  Value defB_act = shSel(b, loc, tIsZero_b, actTakeshot, actTerminate);
  Value defB_check = shSel(b, loc, tIsZeroAndIterEqOff, ordSnapsM1,
                           shSel(b, loc, tIsZeroAndNotOff, ordChInd_b, check));
  Value defB_incr = shSel(b, loc, tIsZeroAndIterEqOff, rot2Incr, incr);
  Value defB_iter = shSel(b, loc, tIsZeroAndIterEqOff, one,
                          shSel(b, loc, tIsZeroAndNotOff, simIter, iter));
  Value defB_oldind = shSel(b, loc, tIsZeroAndIterEqOff, ordSnapsM1, oldind);
  Value defB_ind = shSel(b, loc, tIsZeroAndIterEqOff, rot2Ind,
                         shSel(b, loc, tIsZeroAndNotOff, simInd, ind));
  Value defB_t = t;
  Value defB_ch = shSel(b, loc, tIsZeroAndIterEqOff, rot2Ch,
                        shSel(b, loc, tIsZeroAndNotOff, simCh, ch));
  Value defB_ordCh = shSel(b, loc, tIsZeroAndIterEqOff, rot2OrdCh2, ord_ch);

  Value def_act = shSel(b, loc, capoLtSnapsP2, actTakeshot, defB_act);
  Value def_check = shSel(b, loc, capoLtSnapsP2, defA_check, defB_check);
  Value def_incr = shSel(b, loc, capoLtSnapsP2, defA_incr, defB_incr);
  Value def_iter = shSel(b, loc, capoLtSnapsP2, iter, defB_iter);
  Value def_oldind = shSel(b, loc, capoLtSnapsP2, defA_oldind, defB_oldind);
  Value def_ind = shSel(b, loc, capoLtSnapsP2, defA_ind, defB_ind);
  Value def_t = shSel(b, loc, capoLtSnapsP2, t, defB_t);
  Value def_ch = shSel(b, loc, capoLtSnapsP2, defA_ch, defB_ch);
  Value def_ordCh = shSel(b, loc, capoLtSnapsP2, defA_ordCh, defB_ordCh);

  Value capoGeSnapsP2 = shCmpGE(b, loc, capo, snapsP2);
  Value rot2Cond = shAnd(b, loc, shAnd(b, loc, isDefault_b, capoGeSnapsP2),
                         shAnd(b, loc, tIsZero_b, iterEqOff_b));
  Value def_offset =
      shSel(b, loc, rot2Cond, shSub(b, loc, offset, one), offset);

  Value b3b_ch = shSel(
      b, loc, is2, b3b_is2_ch,
      shSel(b, loc, is3, b3b_is3_ch, shSel(b, loc, isDefault_b, def_ch, ch)));
  Value b3b_ordCh = shSel(b, loc, isDefault_b, def_ordCh, ord_ch);
  Value b3b_numRep = shSel(b, loc, is3, nr1_num_rep, num_rep);

  Value is1b = shCmpEQ(b, loc, snaps, one);
  Value b3b_act = shSel(b, loc, is1b, actAdvance,
                        shSel(b, loc, isDefault_b, def_act, actTakeshot));
  Value b3b_check = shSel(b, loc, is3, b3b_is3_check,
                          shSel(b, loc, isDefault_b, def_check, check));
  Value b3b_incr = shSel(
      b, loc, is2, b3b_is2_incr,
      shSel(b, loc, is3, nr1_incr, shSel(b, loc, isDefault_b, def_incr, incr)));
  Value b3b_iter =
      shSel(b, loc, is3, nr1_iter, shSel(b, loc, isDefault_b, def_iter, iter));
  Value b3b_oldind = shSel(b, loc, is3, nr1_oldind,
                           shSel(b, loc, isDefault_b, def_oldind, oldind));
  Value b3b_ind =
      shSel(b, loc, is3, nr1_ind, shSel(b, loc, isDefault_b, def_ind, ind));
  Value b3b_t = shSel(b, loc, is3, nr1_t, shSel(b, loc, isDefault_b, def_t, t));
  Value b3b_offset = shSel(b, loc, isDefault_b, def_offset, offset);

  // Branch 1: TAKESHOT r=1
  Value b1_newCheck = shAdd(b, loc, check, one);
  Value b1_ch = shStore(b, loc, ch, b1_newCheck, capo);

  auto fill2 = shWhile(
      b, loc, SmallVector<Value>{zero, num_rep, ord_ch},
      [&](OpBuilder &b2, Location l2, ValueRange a) -> Value {
        return shCmpLT(b2, l2, a[0], snaps);
      },
      [&](OpBuilder &b2, Location l2, ValueRange a) -> SmallVector<Value> {
        Value i = a[0], nr = a[1], oc = a[2];
        return {shAdd(b2, l2, i, shC(b2, l2, 1)),
                shStore(b2, l2, nr, i, shC(b2, l2, 2)),
                shStore(b2, l2, oc, i, i)};
      });
  Value fill2_nr = fill2->getResult(1);
  Value fill2_oc = fill2->getResult(2);

  auto fill1 = shWhile(
      b, loc, SmallVector<Value>{zero, num_rep, ord_ch},
      [&](OpBuilder &b2, Location l2, ValueRange a) -> Value {
        return shCmpLT(b2, l2, a[0], snaps);
      },
      [&](OpBuilder &b2, Location l2, ValueRange a) -> SmallVector<Value> {
        Value i = a[0], nr = a[1], oc = a[2];
        return {shAdd(b2, l2, i, shC(b2, l2, 1)),
                shStore(b2, l2, nr, i, shC(b2, l2, 1)),
                shStore(b2, l2, oc, i, i)};
      });
  Value fill1_nr = fill1->getResult(1);
  Value fill1_oc = fill1->getResult(2);

  Value snapsLt4 = shCmpLT(b, loc, snaps, shC(b, loc, 4));
  Value b1_numRep = shSel(b, loc, snapsLt4, fill2_nr, fill1_nr);
  Value b1_ordCh = shSel(b, loc, snapsLt4, fill2_oc, fill1_oc);
  Value b1_incr = shSel(b, loc, snapsLt4, two, one);
  Value b1_iter = one;
  Value b1_oldind = shSel(b, loc, snapsLt4, snapsM1, one);
  Value b1_offset = shSel(b, loc, snapsLt4, offset, snapsM1);
  Value capoEqSnapsM1_b1 = shCmpEQ(b, loc, capo, snapsM1);
  Value b1_ind = shSel(b, loc, capoEqSnapsM1_b1, two, ind);
  Value b1_oldF = shSel(b, loc, capoEqSnapsM1_b1, one, old_f);

  // Merge all branches
  Value brIsNotR1 = shNot(b, loc, isTakeshotR1);
  (void)brIsNotR1;
  Value r3_act = shSel(b, loc, r2AdvCond, a3aFinalAct, b3b_act);
  Value r3_check = shSel(b, loc, r2AdvCond, check, b3b_check);
  Value r3_capo = shSel(b, loc, r2AdvCond, a3aFinalCapo, capo);
  Value r3_t = shSel(b, loc, r2AdvCond, a3aFinalT, b3b_t);
  Value r3_incr = shSel(b, loc, r2AdvCond, a3aFinalIncr, b3b_incr);
  Value r3_iter = shSel(b, loc, r2AdvCond, a3aFinalIter, b3b_iter);
  Value r3_oldind = shSel(b, loc, r2AdvCond, oldind, b3b_oldind);
  Value r3_ind = shSel(b, loc, r2AdvCond, a3aFinalInd, b3b_ind);
  Value r3_offset = shSel(b, loc, r2AdvCond, offset, b3b_offset);
  Value r3_ch = shSel(b, loc, r2AdvCond, ch, b3b_ch);
  Value r3_ordCh = shSel(b, loc, r2AdvCond, ord_ch, b3b_ordCh);
  Value r3_numRep = shSel(b, loc, r2AdvCond, num_rep, b3b_numRep);

  Value notR1_act = shSel(b, loc, capoLtSnapsM1, actAdvance, r3_act);
  Value notR1_check = shSel(b, loc, capoLtSnapsM1, check, r3_check);
  Value notR1_capo = shSel(b, loc, capoLtSnapsM1, b2Capo, r3_capo);
  Value notR1_t = shSel(b, loc, capoLtSnapsM1, t, r3_t);
  Value notR1_incr = shSel(b, loc, capoLtSnapsM1, incr, r3_incr);
  Value notR1_iter = shSel(b, loc, capoLtSnapsM1, iter, r3_iter);
  Value notR1_oldind = shSel(b, loc, capoLtSnapsM1, oldind, r3_oldind);
  Value notR1_ind = shSel(b, loc, capoLtSnapsM1, ind, r3_ind);
  Value notR1_offset = shSel(b, loc, capoLtSnapsM1, offset, r3_offset);
  Value notR1_ch = shSel(b, loc, capoLtSnapsM1, ch, r3_ch);
  Value notR1_ordCh = shSel(b, loc, capoLtSnapsM1, ord_ch, r3_ordCh);
  Value notR1_numRep = shSel(b, loc, capoLtSnapsM1, num_rep, r3_numRep);

  SMResult res;
  res.action = shSel(b, loc, isTakeshotR1, actTakeshot, notR1_act);
  res.check = shSel(b, loc, isTakeshotR1, b1_newCheck, notR1_check);
  res.capo = shSel(b, loc, isTakeshotR1, capo, notR1_capo);
  res.oldcapoO = shSel(b, loc, isTakeshotR1, capo, oldcapoO);
  res.t = shSel(b, loc, isTakeshotR1, zero, notR1_t);
  res.incr = shSel(b, loc, isTakeshotR1, b1_incr, notR1_incr);
  res.iter = shSel(b, loc, isTakeshotR1, b1_iter, notR1_iter);
  res.oldind = shSel(b, loc, isTakeshotR1, b1_oldind, notR1_oldind);
  res.ind = shSel(b, loc, isTakeshotR1, b1_ind, notR1_ind);
  res.old_f = shSel(b, loc, isTakeshotR1, b1_oldF, old_f);
  res.offset = shSel(b, loc, isTakeshotR1, b1_offset, notR1_offset);
  res.ch = shSel(b, loc, isTakeshotR1, b1_ch, notR1_ch);
  res.ord_ch = shSel(b, loc, isTakeshotR1, b1_ordCh, notR1_ordCh);
  res.num_rep = shSel(b, loc, isTakeshotR1, b1_numRep, notR1_numRep);
  return res;
}

// ─── Cache layout ───────────────────────────────────────────────────────────

struct SHWhileOnlineCacheLayout {
  size_t numCarried = 0;
  size_t ckptBuf(size_t i) const { return i; }
  size_t idxBuf() const { return numCarried; }
  size_t numFwdBuf() const { return numCarried + 1; }
  size_t size() const { return numCarried + 2; }
};

// ─── Forward augmentation (cacheValues) ─────────────────────────────────────

static inline SmallVector<Value>
cacheWhileOnlineStablehloV2(stablehlo::WhileOp whileOp, int64_t budget,
                            MGradientUtilsReverse *gutils) {
  Location loc = whileOp.getLoc();
  auto newWhileOp =
      cast<stablehlo::WhileOp>(gutils->getNewFromOriginal(whileOp));
  OpBuilder builder(newWhileOp);

  auto i64ty0 = RankedTensorType::get({}, builder.getI64Type());
  int64_t smSize = std::max(budget, (int64_t)3);
  auto arrTy = RankedTensorType::get({smSize}, builder.getI64Type());

  ValueRange primalInits = newWhileOp.getOperands();
  size_t numCarried = primalInits.size();

  auto ckptTy = [&](Value init) -> RankedTensorType {
    return stackedCkptType(budget + 1, cast<RankedTensorType>(init.getType()));
  };
  auto ckptIdxTy = RankedTensorType::get({budget + 1}, builder.getI64Type());

  // Build initial values
  SmallVector<Value> initArgs;
  initArgs.push_back(shC(builder, loc, 0));  // numFwd
  initArgs.push_back(shC(builder, loc, -1)); // check
  for (int i = 0; i < 9; ++i)
    initArgs.push_back(shC(builder, loc, 0)); // SM scalars
  for (int i = 0; i < 3; ++i) {               // SM arrays
    initArgs.push_back(stablehlo::ConstantOp::create(
        builder, loc, arrTy,
        DenseElementsAttr::get(arrTy, builder.getI64IntegerAttr(0))));
  }
  initArgs.append(primalInits.begin(), primalInits.end()); // primal state
  // Checkpoint buffers start as copies of the initial state broadcast over the
  // slots. Their contents are never read before a store (the index buffer
  // starts at -1), and a broadcast works for every element type, unlike a
  // zero constant: getZeroAttr has no complex case (e.g. FFT-based pressure
  // solvers carry complex tensors), which crashed DenseElementsAttr::get.
  for (auto init : primalInits) { // ckpt buffers
    auto ct = ckptTy(init);
    auto initTy = cast<RankedTensorType>(init.getType());
    SmallVector<int64_t> dims;
    for (int64_t d = 0; d < initTy.getRank(); ++d)
      dims.push_back(d + 1);
    initArgs.push_back(
        stablehlo::BroadcastInDimOp::create(builder, loc, ct, init, dims));
  }
  initArgs.push_back(stablehlo::ConstantOp::create( // ckpt idx buf
      builder, loc, ckptIdxTy,
      DenseElementsAttr::get(ckptIdxTy, builder.getI64IntegerAttr(-1))));
  initArgs.push_back(shBool(builder, loc, false)); // done
  initArgs.push_back(shC(builder, loc, 0));        // stepsRemaining

  SmallVector<Type> scaffoldTypes;
  for (auto v : initArgs)
    scaffoldTypes.push_back(v.getType());

  const size_t IDX_NUM_FWD = 0;
  const size_t IDX_SM_START = 1;
  const size_t IDX_CH = 11;
  const size_t IDX_ORD_CH = 12;
  const size_t IDX_NUM_REP = 13;
  const size_t IDX_PRIMAL = 14;
  const size_t IDX_CKPT = 14 + numCarried;
  const size_t IDX_CKPT_IDX = 14 + numCarried + numCarried;
  const size_t IDX_DONE = 14 + numCarried + numCarried + 1;
  const size_t IDX_STEPS_REM = 14 + numCarried + numCarried + 2;

  auto scaffoldWhile =
      stablehlo::WhileOp::create(builder, loc, scaffoldTypes, initArgs);
  scaffoldWhile->setAttr("enzymexla.checkpoint_segment",
                         mlir::UnitAttr::get(builder.getContext()));

  // Cond region: !done
  {
    OpBuilder::InsertionGuard g(builder);
    Block *condBlk = builder.createBlock(&scaffoldWhile.getCond());
    for (auto ty : scaffoldTypes)
      condBlk->addArgument(ty, loc);
    builder.setInsertionPointToEnd(condBlk);
    Value doneTensor = condBlk->getArgument(IDX_DONE);
    Value notDoneT = shNot(builder, loc, doneTensor);
    stablehlo::ReturnOp::create(builder, loc, ValueRange{notDoneT});
  }

  // Body region
  {
    OpBuilder::InsertionGuard g(builder);
    Block *bodyBlk = builder.createBlock(&scaffoldWhile.getBody());
    for (auto ty : scaffoldTypes)
      bodyBlk->addArgument(ty, loc);
    builder.setInsertionPointToEnd(bodyBlk);

    auto ba = bodyBlk->getArguments();
    Value numFwd = ba[IDX_NUM_FWD];
    Value smCheck = ba[IDX_SM_START + 0];
    Value smCapo = ba[IDX_SM_START + 1];
    Value smOldcapoO = ba[IDX_SM_START + 2];
    Value smT = ba[IDX_SM_START + 3];
    Value smIncr = ba[IDX_SM_START + 4];
    Value smIter = ba[IDX_SM_START + 5];
    Value smOldind = ba[IDX_SM_START + 6];
    Value smInd = ba[IDX_SM_START + 7];
    Value smOldF = ba[IDX_SM_START + 8];
    Value smOffset = ba[IDX_SM_START + 9];
    Value smCh = ba[IDX_CH];
    Value smOrdCh = ba[IDX_ORD_CH];
    Value smNumRep = ba[IDX_NUM_REP];
    auto primalCarried = ba.slice(IDX_PRIMAL, numCarried);
    auto ckptBufs = ba.slice(IDX_CKPT, numCarried);
    Value ckptIdxBuf = ba[IDX_CKPT_IDX];

    Value stepsRem = ba[IDX_STEPS_REM];
    Value hasRemaining = shCmpLT(builder, loc, shC(builder, loc, 0), stepsRem);

    Value snaps = shC(builder, loc, budget);

    SMResult sm = shInlineSM(builder, loc, smCheck, smCapo, smOldcapoO, smT,
                             smIncr, smIter, smOldind, smInd, smOldF, smOffset,
                             snaps, smCh, smOrdCh, smNumRep, smSize);

    IRMapping condMap;
    Value primalCondT = evalCondRegion(builder, loc, newWhileOp, gutils,
                                       primalCarried, condMap);

    IRMapping bodyMap;
    SmallVector<Value> steppedState =
        runBodyStep(builder, loc, newWhileOp, gutils, primalCarried, bodyMap);

    Value isStore = shCmpEQ(builder, loc, sm.action, shC(builder, loc, 1));
    Value isTerminate = shCmpEQ(builder, loc, sm.action, shC(builder, loc, 0));

    Value notHasRem = shNot(builder, loc, hasRemaining);
    isStore = shAnd(builder, loc, isStore, notHasRem);
    isTerminate = shAnd(builder, loc, isTerminate, notHasRem);

    // TERMINATE means the Online_r2 schedule is exhausted (beyond
    // (budget+2)(budget+1)/2 steps for budget >= 4), not that the primal loop
    // is done.  Keep stepping the primal without storing further checkpoints
    // and freeze the state machine (it then returns TERMINATE every
    // iteration).  The reverse recomputes from the nearest stored checkpoint,
    // so the gradient stays exact; only the recomputation cost grows.
    // Stopping here instead truncated the primal loop and silently produced a
    // wrong primal and a wrong gradient.
    Value doStep = primalCondT;

    SmallVector<Value> selectedState;
    for (size_t i = 0; i < numCarried; ++i)
      selectedState.push_back(
          shSel(builder, loc, doStep, steppedState[i], primalCarried[i]));

    Value stepTaken =
        shSel(builder, loc, doStep, shC(builder, loc, 1), shC(builder, loc, 0));
    Value newNumFwdFwd = shAdd(builder, loc, numFwd, stepTaken);

    SmallVector<Type> dispTys = {i64ty0};
    for (auto v : primalCarried)
      dispTys.push_back(v.getType());
    for (auto v : ckptBufs)
      dispTys.push_back(v.getType());
    dispTys.push_back(ckptIdxTy);

    auto dispatchIf = shIf(
        builder, loc, isStore, dispTys,
        [&](OpBuilder &b2, Location l2) -> SmallVector<Value> {
          Value slot = sm.check;
          SmallVector<Value> res = {numFwd};
          res.append(primalCarried.begin(), primalCarried.end());
          SmallVector<Value> newCkpt(ckptBufs.begin(), ckptBufs.end());
          for (size_t i = 0; i < numCarried; ++i)
            newCkpt[i] =
                stackedStore(b2, l2, newCkpt[i], slot, primalCarried[i]);
          for (auto v : newCkpt)
            res.push_back(v);
          Value newIdxBuf = shStore(b2, l2, ckptIdxBuf, slot, numFwd);
          res.push_back(newIdxBuf);
          return res;
        },
        [&](OpBuilder &b2, Location l2) -> SmallVector<Value> {
          SmallVector<Value> res = {newNumFwdFwd};
          res.append(selectedState.begin(), selectedState.end());
          res.append(ckptBufs.begin(), ckptBufs.end());
          res.push_back(ckptIdxBuf);
          return res;
        });

    Value newNumFwd = dispatchIf.getResult(0);
    auto newPrimal = dispatchIf.getResults().slice(1, numCarried);
    auto newCkpts = dispatchIf.getResults().slice(1 + numCarried, numCarried);
    Value newIdxBuf = dispatchIf.getResult(1 + numCarried + numCarried);

    Value isFwd = shCmpEQ(builder, loc, sm.action, shC(builder, loc, 2));
    Value stepsNeeded = shSub(builder, loc, sm.capo, numFwd);
    Value stepsMinusOne =
        shSub(builder, loc, stepsNeeded, shC(builder, loc, 1));
    Value stepsPositive =
        shCmpLT(builder, loc, shC(builder, loc, 0), stepsMinusOne);
    Value newStepsFromSM =
        shSel(builder, loc, stepsPositive, stepsMinusOne, shC(builder, loc, 0));
    Value stepsFromDecr = shSub(builder, loc, stepsRem, shC(builder, loc, 1));
    Value smBasedSteps =
        shSel(builder, loc, isFwd, newStepsFromSM, shC(builder, loc, 0));
    Value newStepsRem =
        shSel(builder, loc, hasRemaining, stepsFromDecr, smBasedSteps);

    Value newDone = shNot(builder, loc, primalCondT);

    // Keep the SM state while replaying an ADVANCE or once it has terminated.
    Value keepSM = shOr(builder, loc, hasRemaining, isTerminate);

    SmallVector<Value> yields;
    yields.push_back(newNumFwd);
    yields.push_back(shSel(builder, loc, keepSM, smCheck, sm.check));
    yields.push_back(shSel(builder, loc, keepSM, smCapo, sm.capo));
    yields.push_back(shSel(builder, loc, keepSM, smOldcapoO, sm.oldcapoO));
    yields.push_back(shSel(builder, loc, keepSM, smT, sm.t));
    yields.push_back(shSel(builder, loc, keepSM, smIncr, sm.incr));
    yields.push_back(shSel(builder, loc, keepSM, smIter, sm.iter));
    yields.push_back(shSel(builder, loc, keepSM, smOldind, sm.oldind));
    yields.push_back(shSel(builder, loc, keepSM, smInd, sm.ind));
    yields.push_back(shSel(builder, loc, keepSM, smOldF, sm.old_f));
    yields.push_back(shSel(builder, loc, keepSM, smOffset, sm.offset));
    yields.push_back(shSel(builder, loc, keepSM, smCh, sm.ch));
    yields.push_back(shSel(builder, loc, keepSM, smOrdCh, sm.ord_ch));
    yields.push_back(shSel(builder, loc, keepSM, smNumRep, sm.num_rep));
    yields.append(newPrimal.begin(), newPrimal.end());
    yields.append(newCkpts.begin(), newCkpts.end());
    yields.push_back(newIdxBuf);
    yields.push_back(newDone);
    yields.push_back(newStepsRem);
    stablehlo::ReturnOp::create(builder, loc, yields);
  }

  // After scaffold: extract results
  builder.setInsertionPointAfter(scaffoldWhile);
  auto wr = scaffoldWhile.getResults();
  Value finalNumFwd = wr[IDX_NUM_FWD];
  auto finalPrimalState = wr.slice(IDX_PRIMAL, numCarried);
  auto finalCkpts = wr.slice(IDX_CKPT, numCarried);
  Value finalCkptIdxBuf = wr[IDX_CKPT_IDX];

  SmallVector<Value> caches;
  for (auto ckpt : finalCkpts)
    caches.push_back(gutils->initAndPushCache(ckpt, builder));
  caches.push_back(gutils->initAndPushCache(finalCkptIdxBuf, builder));
  caches.push_back(gutils->initAndPushCache(finalNumFwd, builder));

  gutils->replaceOrigOpWith(
      whileOp,
      SmallVector<Value>(finalPrimalState.begin(), finalPrimalState.end()));
  gutils->erase(newWhileOp);
  gutils->originalToNewFn.map(whileOp.getOperation(),
                              scaffoldWhile.getOperation());

  return caches;
}

} // namespace online
} // namespace enzyme
} // namespace mlir

#endif // ENZYMEJAX_ONLINE_CHECKPOINTING_H_
