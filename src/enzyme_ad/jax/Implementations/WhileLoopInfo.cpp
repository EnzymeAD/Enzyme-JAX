#include <cassert>
#include <optional>
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-braces"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-braces"
#endif
#include "stablehlo/dialect/StablehloOps.h"
#ifdef __clang__
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/IR/Matchers.h"

#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::stablehlo;

static bool definedOutside(Value v, Operation *op) {
  return !op->isAncestor(v.getParentBlock()->getParentOp());
}

void WhileLoopInfo::computeConstantValues() {
  constStep = getConstantStepCalculate();
  constLimit = getConstantLimitCalculate();
  constStart = getConstantStartCalculate();
}

Value WhileLoopInfo::getStep(OpBuilder &builder, const IRMapping &mapping) {
  if (step)
    return mapping.lookupOrDefault(step);

  auto Ty = start.getType();
  return stablehlo::ConstantOp::create(
      builder, op->getLoc(), Ty,
      cast<ElementsAttr>(makeAttr(Ty, stepInt.getSExtValue())));
}

LogicalResult WhileLoopInfo::computeInfo() {
  auto &condBlk = op.getCond().front();
  auto condTerm =
      dyn_cast_or_null<stablehlo::ReturnOp>(condBlk.getTerminator());
  if (!condTerm || condTerm->getNumOperands() != 1) {
    return failure();
  }
  auto condV = condTerm->getOperand(0);
  auto cond = condV.getDefiningOp<stablehlo::CompareOp>();
  if (!cond) {
    return failure();
  }

  auto induct = dyn_cast<BlockArgument>(cond.getOperand(0));
  if (!induct) {
    return failure();
  }
  if (induct.getOwner() != &condBlk) {
    return failure();
  }

  if (cond.getComparisonDirection() != stablehlo::ComparisonDirection::LT) {
    return failure();
  }

  start = op->getOperand(induct.getArgNumber());
  limit = cond.getOperand(1);

  auto bodyTerm =
      cast<stablehlo::ReturnOp>(op.getBody().front().getTerminator());

  // Check if limit is constant over iterations
  if (auto ba = dyn_cast<BlockArgument>(limit)) {
    if (ba.getOwner() == &op.getCond().front()) {
      Value limitInit = op->getOperand(ba.getArgNumber());
      Value newLimit = bodyTerm->getOperand(ba.getArgNumber());
      BlockArgument newLimitBA = dyn_cast<BlockArgument>(newLimit);

      if (!newLimitBA && newLimit != limitInit)
        return failure(); // limit changes across iterations
      else if (newLimitBA && (newLimitBA.getArgNumber() != ba.getArgNumber() ||
                              newLimitBA.getOwner() != &op.getBody().front())) {
        return failure();
      }

      limit = limitInit;
    }
  }

  auto incV = bodyTerm->getOperand(induct.getArgNumber());

  // Only the chain from the induction variable to its next value matters
  // here, not the affine form of every value of the body.
  if (auto indexInfo = traceAffineIndexInfo(incV)) {
    if (indexInfo->scale.isOne()) {
      stepInt = indexInfo->offset;
      foundStep = true;
      computeConstantValues();
      return success();
    } else {
      return failure();
    }
  }

  // simpler check
  auto inc = incV.getDefiningOp<stablehlo::AddOp>();
  if (!inc) {
    return failure();
  }

  auto loopBodyBlock = &op.getBody().front();

  auto incba0 = dyn_cast<BlockArgument>(inc.getOperand(0));
  auto incba1 = dyn_cast<BlockArgument>(inc.getOperand(1));

  foundStep = false;

  if (incba0 && (incba0.getOwner() == loopBodyBlock) &&
      (incba0.getArgNumber() == induct.getArgNumber())) {
    step = inc.getOperand(1);
    foundStep = true;
  }

  if (!foundStep && incba1 && (incba1.getOwner() == loopBodyBlock) &&
      (incba1.getArgNumber() == induct.getArgNumber())) {
    step = inc.getOperand(0);
    foundStep = true;
  }

  if (!foundStep) {
    return failure();
  }

  computeConstantValues();
  return success();
}

int64_t getBitWidth(Value v) {
  auto tensorType = cast<RankedTensorType>(v.getType());
  return tensorType.getElementType().getIntOrFloatBitWidth();
}

std::optional<int64_t> WhileLoopInfo::getConstantStepCalculate() {
  if (!step)
    return stepInt.getSExtValue();

  llvm::APInt constVal(getBitWidth(step), 0, true);
  if (isConstantValue(step, constVal))
    return constVal.getSExtValue();
  return std::nullopt;
}

std::optional<int64_t> WhileLoopInfo::getConstantStartCalculate() {
  llvm::APInt constVal(getBitWidth(start), 0, true);
  if (isConstantValue(start, constVal))
    return constVal.getSExtValue();
  return std::nullopt;
}

std::optional<int64_t> WhileLoopInfo::getConstantLimitCalculate() {
  llvm::APInt constVal(getBitWidth(limit), 0, true);
  if (isConstantValue(limit, constVal))
    return constVal.getSExtValue();
  return std::nullopt;
}

int64_t WhileLoopInfo::getConstantNumIters() {
  int64_t start = getConstantStart().value(),
          limit = getConstantLimit().value(), step = getConstantStep().value();

  if (limit < start) // cmp is lt
    return 0;

  if (step < 0 && limit > start)
    return 0;

  return (limit - start + step - 1) / step; // ceil division
}

Value WhileLoopInfo::getNumIters(mlir::OpBuilder &builder,
                                 const IRMapping &mapping) {
  if (isConstant()) {
    return stablehlo::ConstantOp::create(
        builder, op->getLoc(), start.getType(),
        cast<ElementsAttr>(makeAttr(start.getType(), getConstantNumIters())));
  }

  auto opReg = op->getParentRegion();
  // Limit and Step are only usable here if they are defined in a region that
  // encloses the while op -- a region of our own is not enough, that is the
  // Condition/Block case.
  if (!limit.getParentRegion()->isAncestor(opReg) ||
      (step && !step.getParentRegion()->isAncestor(opReg))) {
    return {};
  }

  // numIters = ceil((limit - start) / step);
  Value stepVal = getStep(builder, mapping);
  Value range = stablehlo::SubtractOp::create(builder, op->getLoc(),
                                              mapping.lookupOrDefault(limit),
                                              mapping.lookupOrDefault(start));
  if (!isStepOne()) {
    // stablehlo.divide truncates, and the last iteration may cover less than a
    // full step.
    Value one = stablehlo::ConstantOp::create(
        builder, op->getLoc(), stepVal.getType(),
        cast<ElementsAttr>(makeAttr(stepVal.getType(), 1)));
    Value stepMinusOne =
        stablehlo::SubtractOp::create(builder, op->getLoc(), stepVal, one);
    range =
        stablehlo::AddOp::create(builder, op->getLoc(), range, stepMinusOne);
  }

  return stablehlo::DivOp::create(builder, op->getLoc(), range, stepVal);
}

WhileLoopInfo::AffineIndexInfo
WhileLoopInfo::updateAffineIndexInfo(AffineIndexInfo curInfo, llvm::APInt scale,
                                     llvm::APInt offset) {
  if (curInfo.offset.getBitWidth() != offset.getBitWidth()) {
    offset = offset.sextOrTrunc(curInfo.offset.getBitWidth());
  }
  if (curInfo.scale.getBitWidth() != scale.getBitWidth()) {
    scale = scale.sextOrTrunc(curInfo.scale.getBitWidth());
  }
  return AffineIndexInfo{scale * curInfo.scale,
                         scale * curInfo.offset + offset};
}

bool WhileLoopInfo::isStepOne() {
  if (step) {
    return matchPattern(step, m_One());
  }

  return stepInt.isOne();
}

bool WhileLoopInfo::isConstantValue(Value v, llvm::APInt &constVal) {
  if (matchPattern(v, m_ConstantInt(&constVal))) {
    return true;
  }

  Value outerValue;
  if (isDirectlyInvariant(op, v, outerValue) &&
      matchPattern(outerValue, m_ConstantInt(&constVal))) {
    return true;
  }
  return false;
}

WhileLoopInfo::AffineIndexInfo WhileLoopInfo::getInductionVariableInfo() {
  unsigned bitWidth = 64;
  if (auto tensorType =
          dyn_cast<RankedTensorType>(getInductionVariable().getType())) {
    if (auto intType = dyn_cast<IntegerType>(tensorType.getElementType())) {
      bitWidth = intType.getWidth();
    }
  }
  return AffineIndexInfo{APInt(bitWidth, 1, true), APInt(bitWidth, 0, true)};
}

// The affine form of the result of `user`, given `curInfo` the affine form of
// its one operand that is not constant, or nullopt if `user` is not affine in
// that operand.
std::optional<WhileLoopInfo::AffineIndexInfo>
WhileLoopInfo::getUserAffineIndexInfo(Operation *user,
                                      AffineIndexInfo curInfo) {
  auto bitWidth = curInfo.scale.getBitWidth();
  APInt baseScaling(bitWidth, 1, true);
  APInt baseOffset(bitWidth, 0, true);
  APInt constVal(bitWidth, 0, true);

  if (auto addOp = dyn_cast<stablehlo::AddOp>(user)) {
    if (isConstantValue(addOp.getLhs(), constVal) ||
        isConstantValue(addOp.getRhs(), constVal))
      return updateAffineIndexInfo(curInfo, baseScaling, constVal);
  } else if (auto subOp = dyn_cast<stablehlo::SubtractOp>(user)) {
    if (isConstantValue(subOp.getRhs(), constVal))
      return updateAffineIndexInfo(curInfo, baseScaling, -constVal);
    if (isConstantValue(subOp.getLhs(), constVal))
      return updateAffineIndexInfo(curInfo, -baseScaling, constVal);
  } else if (isa<stablehlo::ConvertOp>(user)) {
    return curInfo;
  } else if (auto mulOp = dyn_cast<stablehlo::MulOp>(user)) {
    if (isConstantValue(mulOp.getRhs(), constVal) ||
        isConstantValue(mulOp.getLhs(), constVal))
      return updateAffineIndexInfo(curInfo, constVal, baseOffset);
  } else if (isa<stablehlo::NegOp>(user)) {
    return updateAffineIndexInfo(curInfo, -baseScaling, baseOffset);
  } else if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(user)) {
    if (cast<ShapedType>(reshapeOp.getType()).getNumElements() == 1)
      return updateAffineIndexInfo(curInfo, baseScaling, baseOffset);
  }
  return std::nullopt;
}

namespace {
// A dynamic_slice reading one integer element of an iota-like tensor, along
// the one dimension whose start index is not zero.
struct IotaSlice {
  Value index;
  int64_t iotaStart;
  int64_t iotaScale;
};
} // namespace

static std::optional<IotaSlice> matchIotaSlice(DynamicSliceOp sliceOp) {
  auto sliceOutTy = cast<RankedTensorType>(sliceOp.getType());
  if (sliceOutTy.getNumElements() != 1 ||
      !sliceOutTy.getElementType().isInteger() ||
      // skip over boolean types
      sliceOutTy.getElementType().isInteger(1))
    return std::nullopt;

  int64_t sliceDim = -1;
  for (int64_t i = 0; i < sliceOp.getSliceSizes().size(); i++) {
    if (matchPattern(sliceOp.getStartIndices()[i], m_Zero()))
      continue;
    if (sliceDim != -1)
      return std::nullopt;
    sliceDim = i;
  }

  auto iotaDetection = detectIotaLikeTensor(sliceOp.getOperand());
  if (!iotaDetection || sliceDim != iotaDetection->dimension ||
      !isa<mlir::IntegerType>(iotaDetection->tensorType.getElementType()))
    return std::nullopt;

  auto startAttr = dyn_cast<IntegerAttr>(iotaDetection->start);
  auto scaleAttr = dyn_cast<IntegerAttr>(iotaDetection->scale);
  if (!startAttr || !scaleAttr)
    return std::nullopt;

  return IotaSlice{sliceOp.getStartIndices()[sliceDim],
                   startAttr.getValue().getSExtValue(),
                   scaleAttr.getValue().getSExtValue()};
}

// The slice result is: iotaScale * (indexInfo.scale * i + indexInfo.offset) +
// iotaStart = (iotaScale * indexInfo.scale) * i +
// (iotaScale * indexInfo.offset + iotaStart)
static WhileLoopInfo::AffineIndexInfo
composeIotaSlice(const IotaSlice &slice,
                 const WhileLoopInfo::AffineIndexInfo &indexInfo) {
  auto newScale = indexInfo.scale * slice.iotaScale;
  auto newOffset =
      slice.iotaScale * indexInfo.offset.getSExtValue() + slice.iotaStart;
  return WhileLoopInfo::AffineIndexInfo{
      newScale, llvm::APInt(indexInfo.offset.getBitWidth(), newOffset, true)};
}

// The affine form of `v` in the induction variable, found by walking the
// use-def chain of `v` back to it rather than propagating through the whole
// body. The result is recorded for every value of the chain.
std::optional<WhileLoopInfo::AffineIndexInfo>
WhileLoopInfo::traceAffineIndexInfo(Value v) {
  Value inductionVar = getInductionVariable();
  SmallVector<std::pair<Value, std::optional<IotaSlice>>> chain;
  std::optional<AffineIndexInfo> info;
  while (true) {
    if (v == inductionVar) {
      info = getInductionVariableInfo();
      break;
    }
    if (auto it = tracedAffineIndexInfo.find(v);
        it != tracedAffineIndexInfo.end()) {
      info = it->second;
      break;
    }

    Operation *def = v.getDefiningOp();
    if (!def)
      break;

    if (auto sliceOp = dyn_cast<DynamicSliceOp>(def)) {
      auto slice = matchIotaSlice(sliceOp);
      chain.emplace_back(v, slice);
      if (!slice)
        break;
      v = slice->index;
      continue;
    }

    chain.emplace_back(v, std::nullopt);
    Value in;
    bool hasSingleInput = true;
    for (Value operand : def->getOperands()) {
      APInt constVal;
      if (isConstantValue(operand, constVal))
        continue;
      if (in) {
        hasSingleInput = false;
        break;
      }
      in = operand;
    }
    if (!in || !hasSingleInput)
      break;
    v = in;
  }

  for (auto &[value, slice] : llvm::reverse(chain)) {
    if (info)
      info = slice ? composeIotaSlice(*slice, *info)
                   : getUserAffineIndexInfo(value.getDefiningOp(), *info);
    tracedAffineIndexInfo[value] = info;
  }
  return info;
}

std::optional<WhileLoopInfo::AffineIndexInfo>
WhileLoopInfo::getAffineIndexInfo(Value v) {
  if (!affineIndexInfoPropagated)
    return traceAffineIndexInfo(v);
  auto it = affineIndexInfo.find(v);
  if (it == affineIndexInfo.end())
    return std::nullopt;
  return it->second;
}

void WhileLoopInfo::propagateAffineIndexInfo() {
  if (affineIndexInfoPropagated)
    return;
  affineIndexInfoPropagated = true;

  SmallVector<Value> newPropagated;
  propagateAffineIndexInfo(getInductionVariable(), getInductionVariableInfo(),
                           newPropagated);

  // A slice of an iota at an affine index is itself affine. Find the
  // candidates in one walk of the body, then revisit only them until no new
  // slice resolves: a resolved slice can feed the index of another.
  SmallVector<std::pair<DynamicSliceOp, IotaSlice>> iotaSlices;
  op.getBody().front().walk([&](DynamicSliceOp sliceOp) {
    if (auto slice = matchIotaSlice(sliceOp))
      iotaSlices.emplace_back(sliceOp, *slice);
  });

  bool anyNewPropagated;
  do {
    anyNewPropagated = false;
    for (auto &[sliceOp, slice] : iotaSlices) {
      if (affineIndexInfo.contains(sliceOp.getResult()))
        continue;
      auto indexIt = affineIndexInfo.find(slice.index);
      if (indexIt == affineIndexInfo.end())
        continue;
      anyNewPropagated = true;
      propagateAffineIndexInfo(sliceOp.getResult(),
                               composeIotaSlice(slice, indexIt->second),
                               newPropagated);
    }
  } while (anyNewPropagated);
}

void WhileLoopInfo::propagateAffineIndexInfo(
    Value v, AffineIndexInfo vInfo, SmallVectorImpl<Value> &newPropagated) {
  SmallVector<Value> worklist;
  worklist.push_back(v);
  affineIndexInfo[v] = vInfo;

  while (!worklist.empty()) {
    auto cur = worklist.pop_back_val();
    if (affineIndexPropagationVisited.contains(cur)) {
      continue;
    }
    affineIndexPropagationVisited.insert(cur);

    AffineIndexInfo curInfo = affineIndexInfo[cur];

    for (auto user : cur.getUsers()) {
      auto newInfo = getUserAffineIndexInfo(user, curInfo);
      if (!newInfo)
        continue;
      Value result = user->getResult(0);
      if (!affineIndexInfo.contains(result)) {
        affineIndexInfo[result] = *newInfo;
        newPropagated.push_back(result);
        worklist.push_back(result);
      }
    }
  }
}

bool enzyme::isDirectlyInvariant(stablehlo::WhileOp op, Value v,
                                 Value &outerValue) {
  if (definedOutside(v, op)) {
    outerValue = v;
    return true;
  }
  auto &body = op.getBody().front();
  auto blockArg = dyn_cast<BlockArgument>(v);
  if (!blockArg || v.getParentBlock() != &body)
    return false;
  int64_t blockArgIndex = blockArg.getArgNumber();
  auto terminator = body.getTerminator();
  if (terminator && blockArgIndex < terminator->getNumOperands() &&
      terminator->getOperand(blockArgIndex) ==
          body.getArgument(blockArgIndex)) {
    outerValue = op->getOperand(blockArgIndex);
    return true;
  }
  return false;
}

bool enzyme::isDirectlyInvariant(stablehlo::WhileOp op, Value v) {
  Value outerValue;
  return isDirectlyInvariant(op, v, outerValue);
}

bool WhileLoopInvariance::isConstantAcrossIterations(Value v) {
  return isDirectlyInvariant(op, v) || computeInvariance(v);
}

bool WhileLoopInvariance::isConstantAcrossIterations(
    Value v, Value &outerValue, SmallVector<Operation *> &canBeHoisted) {
  if (isDirectlyInvariant(op, v, outerValue))
    return true;

  if (!computeInvariance(v))
    return false;

  // Invariant, but computed in the body: the caller recomputes it outside.
  outerValue = nullptr;
  collectHoistableChain(v, canBeHoisted);
  return true;
}

bool WhileLoopInvariance::computeInvariance(Value root) {
  if (auto it = invarianceCache.find(root); it != invarianceCache.end())
    return it->second;

  // Iterative so that a long chain of ops does not become a long chain of
  // frames: a loop body a few thousand ops deep is not unusual after AD. A
  // frame is a value whose operands are being decided, and how far along it
  // is.
  struct Frame {
    Value v;
    Operation *defOp;
    unsigned nextOperand;
  };
  SmallVector<Frame> stack;

  // Start deciding `v`: either it is varying outright, or a frame is opened
  // for its operands. Returns whether a frame was opened.
  auto open = [&](Value v) {
    auto defOp = v.getDefiningOp();
    // A block argument not passed straight through varies with the
    // iteration. So, as far as this analysis goes, does an op whose regions
    // can read the body: its nested ops are not analyzed.
    if (!defOp || (defOp->getNumRegions() != 0 &&
                   !defOp->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>())) {
      invarianceCache[v] = false;
      return false;
    }
    // Provisionally varying while its operands are decided; flipped once
    // they all turn out invariant.
    invarianceCache[v] = false;
    stack.push_back(Frame{v, defOp, 0});
    return true;
  };

  open(root);
  while (!stack.empty()) {
    Frame &frame = stack.back();
    bool varies = false, descended = false;
    while (frame.nextOperand < frame.defOp->getNumOperands()) {
      Value operand = frame.defOp->getOperand(frame.nextOperand);
      Value outerValue;
      if (isDirectlyInvariant(op, operand, outerValue)) {
        ++frame.nextOperand;
        continue;
      }
      auto it = invarianceCache.find(operand);
      if (it != invarianceCache.end()) {
        if (it->second) {
          ++frame.nextOperand;
          continue;
        }
        varies = true;
        break;
      }
      // Undecided: decide the operand first. This frame resumes afterwards
      // at the same operand, whose verdict is then in the memo. (`open` may
      // grow the stack, which invalidates `frame`; it is not touched again
      // in this round.)
      if (open(operand)) {
        descended = true;
      } else {
        varies = true;
      }
      break;
    }
    if (descended)
      continue;
    // The memo already says "varies" from `open`; only the other outcome
    // needs recording.
    if (!varies)
      invarianceCache[frame.v] = true;
    stack.pop_back();
  }

  return invarianceCache[root];
}

void WhileLoopInvariance::collectHoistableChain(
    Value v, SmallVectorImpl<Operation *> &chain) {
  SmallPtrSet<Operation *, 8> seen;
  SmallVector<Value> worklist{v};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    Value outerValue;
    if (isDirectlyInvariant(op, cur, outerValue))
      continue;
    // Every value below an invariant one is in the memo, and invariant.
    assert(invarianceCache.lookup(cur) && "operand of an invariant value");
    Operation *defOp = cur.getDefiningOp();
    if (!seen.insert(defOp).second)
      continue;
    chain.push_back(defOp);
    for (Value operand : defOp->getOperands())
      worklist.push_back(operand);
  }
}

namespace mlir {
namespace enzyme {

template <typename OpTy>
void hoistStartIndicesOutsideLoop(OpTy op, OpBuilder &builder,
                                  SmallVectorImpl<Value> &newStartIndices,
                                  SmallVectorImpl<int64_t> &dimensions,
                                  WhileLoopInfo &whileLoopInfo) {
  newStartIndices.resize(op.getStartIndices().size());

  llvm::MapVector<Value, SmallVector<Operation *>> hoistMap;
  SmallVector<int64_t> needToHoist;
  auto &invariance = whileLoopInfo.getInvariance();
  for (size_t i = 0; i < op.getStartIndices().size(); i++) {
    auto startIndex = op.getStartIndices()[i];

    if (llvm::is_contained(dimensions, i)) {
      newStartIndices[i] = startIndex;
      continue;
    }

    SmallVector<Operation *> canBeHoisted;
    Value outerValue;
    auto isConst = invariance.isConstantAcrossIterations(startIndex, outerValue,
                                                         canBeHoisted);
    assert(isConst);
    (void)isConst;
    if (outerValue) {
      newStartIndices[i] = outerValue;
      continue;
    }

    needToHoist.push_back(i);
    hoistMap[startIndex] = canBeHoisted;
  }

  if (!hoistMap.empty()) {
    DenseMap<Value, Value> hoistedValues;
    hoistChainOfOps(hoistMap, builder, whileLoopInfo.getOp(), whileLoopInfo,
                    hoistedValues);
    for (auto i : needToHoist) {
      auto startIndex = op.getStartIndices()[i];
      newStartIndices[i] = hoistedValues[startIndex];
    }
  }
}

template <typename OpTy>
void constructScatterGatherIndices(OpTy op, Value &result, OpBuilder &builder,
                                   SmallVectorImpl<int64_t> &dimensions,
                                   WhileLoopInfo &whileLoopInfo) {
  SmallVector<Value> startIndices;
  mlir::enzyme::hoistStartIndicesOutsideLoop(op, builder, startIndices,
                                             dimensions, whileLoopInfo);

  auto indexTy = startIndices[0].getType();
  auto indexElemTy = cast<ShapedType>(indexTy).getElementType();
  Location loc = op.getLoc();
  auto &affineIndexInfo = whileLoopInfo.getAffineIndexInfo();

  SmallVector<int64_t> indexVectorShape = {whileLoopInfo.getConstantNumIters(),
                                           1};
  auto depIndicesTy = RankedTensorType::get(indexVectorShape, indexElemTy);

  auto bcastIndex = [&](Value val) {
    if (cast<RankedTensorType>(val.getType()).getElementType() != indexElemTy) {
      val = stablehlo::ConvertOp::create(
          builder, loc, RankedTensorType::get({}, indexElemTy), val);
    }

    return stablehlo::BroadcastInDimOp::create(
        builder, loc, depIndicesTy, val, builder.getDenseI64ArrayAttr({}));
  };

  Value startVal = bcastIndex(whileLoopInfo.getStart());

  SmallVector<Value> concatInputs;
  for (size_t i = 0; i < startIndices.size(); i++) {
    if (!llvm::is_contained(dimensions, i)) {
      concatInputs.push_back(bcastIndex(startIndices[i]));
      continue;
    }

    auto depIndex = startIndices[i];
    auto indexInfo = affineIndexInfo.lookup(depIndex);
    auto scale = indexInfo.scale.getSExtValue();
    auto offset = indexInfo.offset.getSExtValue();

    Value depIndices = stablehlo::IotaOp::create(builder, loc, depIndicesTy, 0);

    // step * iota
    if (!whileLoopInfo.isStepOne()) {
      depIndices = stablehlo::MulOp::create(
          builder, loc, depIndices, bcastIndex(whileLoopInfo.getStep(builder)));
    }

    // step * iota + offset
    depIndices = stablehlo::AddOp::create(builder, loc, depIndices, startVal);

    // apply affine map
    auto scaleConst = stablehlo::ConstantOp::create(
        builder, loc, depIndicesTy,
        cast<ElementsAttr>(makeAttr(depIndicesTy, scale)));
    auto offsetConst = stablehlo::ConstantOp::create(
        builder, loc, depIndicesTy,
        cast<ElementsAttr>(makeAttr(depIndicesTy, offset)));

    depIndices = stablehlo::MulOp::create(builder, loc, depIndices, scaleConst);
    depIndices =
        stablehlo::AddOp::create(builder, loc, depIndices, offsetConst);

    concatInputs.push_back(depIndices);
  }

  result = stablehlo::ConcatenateOp::create(builder, loc, concatInputs, 1);
  return;
}

bool WhileLoopInfo::canHoistOperationFromLoop(
    mlir::stablehlo::DynamicSliceOp sliceOp,
    SmallVectorImpl<int64_t> &dimensions) {
  if (!isConstant())
    return false;

  propagateAffineIndexInfo();
  for (auto dim : dimensions) {
    auto depIndex = sliceOp.getStartIndices()[dim];
    // The same window every iteration is not swept (a slice of stride 0).
    if (!affineIndexInfo.contains(depIndex) ||
        affineIndexInfo[depIndex].scale.isZero())
      return false;
    // A window of several elements is only hoisted alone, and when the windows
    // of the iterations are apart and in order (see slicedRegion); a gather
    // takes one element per index.
    int64_t window = sliceOp.getSliceSizes()[dim];
    if (window != 1 && (dimensions.size() != 1 ||
                        affineIndexInfo[depIndex].scale.getSExtValue() *
                                getConstantStep().value() <
                            window))
      return false;
  }

  return true;
}

// The region of the sliced dimension that the windows of all iterations
// sweep, as {start, size}. With a window of one element, for i in [lb, ub):
// idx_min = scale * lb + offset
// idx_max = scale * (ub - 1) + offset
// size = idx_max - idx_min + 1 = (N - 1) * scale + 1 where N = ub - lb
// A wider window (canHoistOperationFromLoop: apart and in order) makes a
// region of one stride of scale * step per iteration, each starting with the
// window of that iteration.
static std::pair<int64_t, int64_t>
slicedRegion(const WhileLoopInfo::AffineIndexInfo &indexInfo, int64_t lb,
             int64_t ub, int64_t step, int64_t numIters, int64_t window) {
  auto scale = indexInfo.scale.getSExtValue();
  auto offset = indexInfo.offset.getSExtValue();
  if (window != 1)
    return {scale * lb + offset, numIters * scale * step};
  auto rawMin = scale * lb + offset;
  auto rawMax = scale * (ub - 1) + offset;
  // flip if negative scale
  auto actualMin = std::min(rawMin, rawMax);
  auto actualMax = std::max(rawMin, rawMax);
  return {actualMin, actualMax - actualMin + 1};
}

bool WhileLoopInfo::slicedRegionFitsOperand(
    Value operand, mlir::stablehlo::DynamicSliceOp sliceOp,
    int64_t sliceIndex) {
  propagateAffineIndexInfo();
  auto [start, size] =
      slicedRegion(affineIndexInfo[sliceOp.getStartIndices()[sliceIndex]],
                   getConstantStart().value(), getConstantLimit().value(),
                   getConstantStep().value(), getConstantNumIters(),
                   sliceOp.getSliceSizes()[sliceIndex]);
  auto operandTy = cast<RankedTensorType>(operand.getType());
  // The dynamic_slice of every iteration clamps its own window, the hoisted
  // one would clamp the whole region instead: it has to be in bounds.
  if (start < 0 || start + size > operandTy.getDimSize(sliceIndex))
    return false;
  for (auto [i, sliceSize] : llvm::enumerate(sliceOp.getSliceSizes())) {
    if ((int64_t)i != sliceIndex && sliceSize > operandTy.getDimSize(i))
      return false;
  }
  return true;
}

bool WhileLoopInfo::canHoistOperationFromLoop(
    Value operand, mlir::stablehlo::DynamicSliceOp sliceOp,
    SmallVectorImpl<int64_t> &dimensions) {
  if (!canHoistOperationFromLoop(sliceOp, dimensions))
    return false;
  // A single hoisted dimension becomes one slice of the operand, which must
  // exist; several become a gather, which clamps.
  return dimensions.size() != 1 ||
         slicedRegionFitsOperand(operand, sliceOp, dimensions[0]);
}

bool WhileLoopInfo::hoistOperationFromLoop(
    OpBuilder &builder, Value operand, mlir::stablehlo::DynamicSliceOp sliceOp,
    int64_t sliceIndex, Value &result) {
  SmallVector<int64_t> dimensions = {sliceIndex};
  if (!canHoistOperationFromLoop(sliceOp, dimensions))
    return false;

  // Decide before creating any op: a pattern that modifies the IR and then
  // fails leaves the greedy driver revisiting the loop forever.
  if (!slicedRegionFitsOperand(operand, sliceOp, sliceIndex)) {
    sliceOp->emitError("Out of bounds access detected in the array. Bailing "
                       "out of automatic hoisting of the code from the loop. "
                       "This typically indicates a bug in the user code.");
    return false;
  }

  auto depIndex = sliceOp.getStartIndices()[sliceIndex];
  auto indexTy = depIndex.getType();

  // First we emit a DS op that covers the entire sliced region. This
  // might be converted into a Slice Op if the starts are static.
  // Next we do a strided slice of this DS op. If starts are static,
  // these will get fused into a single slice op.
  auto scale = affineIndexInfo[depIndex].scale.getSExtValue();
  auto step = getConstantStep().value();
  int64_t numIters = getConstantNumIters();
  int64_t window = sliceOp.getSliceSizes()[sliceIndex];
  auto [actualMin, actualSize] =
      slicedRegion(affineIndexInfo[depIndex], getConstantStart().value(),
                   getConstantLimit().value(), step, numIters, window);

  SmallVector<Value> dSliceStarts;
  mlir::enzyme::hoistStartIndicesOutsideLoop(sliceOp, builder, dSliceStarts,
                                             dimensions, *this);
  SmallVector<int64_t> dSliceSizes(sliceOp.getSliceSizes().begin(),
                                   sliceOp.getSliceSizes().end());
  auto idxMinConst = stablehlo::ConstantOp::create(
      builder, sliceOp.getLoc(), indexTy,
      cast<ElementsAttr>(makeAttr(indexTy, actualMin)));
  dSliceStarts[sliceIndex] = idxMinConst;
  dSliceSizes[sliceIndex] = actualSize;

  auto dSlice = stablehlo::DynamicSliceOpCreate(
      builder, sliceOp.getLoc(), operand, dSliceStarts, dSliceSizes);
  auto dType = dyn_cast<RankedTensorType>(dSlice.getType());
  assert(dType);

  if (window != 1) {
    // Cut the region into one stride per iteration and keep the window at
    // the start of each: the windows of the iterations, one after the other.
    int64_t stride = scale * step;
    SmallVector<int64_t> split;
    for (auto [i, size] : llvm::enumerate(dType.getShape())) {
      if ((int64_t)i != sliceIndex) {
        split.push_back(size);
        continue;
      }
      split.push_back(numIters);
      split.push_back(stride);
    }
    result =
        stablehlo::ReshapeOpCreate(builder, sliceOp.getLoc(), dSlice, split);
    if (stride != window) {
      SmallVector<int64_t> starts(split.size(), 0), limits(split),
          strides(split.size(), 1);
      limits[sliceIndex + 1] = window;
      result = stablehlo::SliceOpCreate(builder, sliceOp.getLoc(), result,
                                        starts, limits, strides);
    }
    SmallVector<int64_t> merged(dType.getShape());
    merged[sliceIndex] = numIters * window;
    result =
        stablehlo::ReshapeOpCreate(builder, sliceOp.getLoc(), result, merged);
    return true;
  }

  // j(i) = (scale * i + offset) - idx_min = scale * (i - lb)
  SmallVector<int64_t> sliceStarts(dSliceStarts.size(), 0);
  SmallVector<int64_t> sliceStrides(dSliceSizes.size(), 1);
  sliceStrides[sliceIndex] = std::abs(scale) * step;
  SmallVector<int64_t> sliceLimits(dType.getShape().begin(),
                                   dType.getShape().end());

  result = stablehlo::SliceOpCreate(builder, sliceOp.getLoc(), dSlice,
                                    sliceStarts, sliceLimits, sliceStrides);

  if (scale < 0) {
    result = stablehlo::ReverseOp::create(
        builder, sliceOp.getLoc(), result,
        builder.getDenseI64ArrayAttr({sliceIndex}));
  }

  return true;
}

bool WhileLoopInfo::hoistOperationFromLoop(
    OpBuilder &builder, Value operand, mlir::stablehlo::DynamicSliceOp sliceOp,
    SmallVectorImpl<int64_t> &dimensions, Value &result) {
  if (!canHoistOperationFromLoop(sliceOp, dimensions))
    return false;

  if (dimensions.size() == 1) {
    return hoistOperationFromLoop(builder, operand, sliceOp, dimensions[0],
                                  result);
  }

  Value gatherIndices;
  constructScatterGatherIndices(sliceOp, gatherIndices, builder, dimensions,
                                *this);

  auto sliceSizes = sliceOp.getSliceSizes();

  SmallVector<int64_t> gatherSliceSizes;
  for (size_t i = 0; i < sliceSizes.size(); i++) {
    if (!llvm::is_contained(dimensions, i)) {
      gatherSliceSizes.push_back(sliceSizes[i]);
      continue;
    }
    gatherSliceSizes.push_back(1);
  }

  auto operandTy = dyn_cast<RankedTensorType>(operand.getType());

  SmallVector<int64_t> offsetDims(operandTy.getRank() - dimensions.size());
  std::iota(offsetDims.begin(), offsetDims.end(), 0);

  SmallVector<int64_t> startIndexMap(sliceSizes.size());
  std::iota(startIndexMap.begin(), startIndexMap.end(), 0);

  auto gatherOp = stablehlo::GatherOp::create(
      builder, sliceOp.getLoc(), operand, gatherIndices,
      stablehlo::GatherDimensionNumbersAttr::get(
          sliceOp.getContext(),
          /*offsetDims*/ offsetDims,
          /*collapsedSliceDims*/ dimensions,
          /*operandBatchingDims*/ {},
          /*startIndicesBatchingDims*/ {},
          /*startIndexMap*/ startIndexMap,
          /*indexVectorDim*/ 1),
      gatherSliceSizes);
  result = gatherOp.getResult();

  return true;
}

bool WhileLoopInfo::canHoistOperationFromLoop(
    mlir::stablehlo::DynamicUpdateSliceOp dusOp,
    SmallVectorImpl<int64_t> &dimensions) {
  propagateAffineIndexInfo();
  auto operandTy = dyn_cast<RankedTensorType>(dusOp.getOperand().getType());
  auto updateTy = dyn_cast<RankedTensorType>(dusOp.getUpdate().getType());
  for (auto dim : dimensions) {
    auto depIndex = dusOp.getStartIndices()[dim];
    if (!affineIndexInfo.contains(depIndex) ||
        affineIndexInfo[depIndex].scale.isZero())
      return false;

    if (isConstant() && operandTy && updateTy) {
      int64_t numIters = getConstantNumIters();
      if (numIters > 0) {
        if (operandTy.isDynamicDim(dim) || updateTy.isDynamicDim(dim))
          return false;
        int64_t dimSize = operandTy.getDimSize(dim);
        int64_t winSize = updateTy.getDimSize(dim);
        int64_t lb = getConstantStart().value();
        int64_t step = getConstantStep().value();
        const auto &indexInfo = affineIndexInfo[depIndex];
        unsigned w = std::max<unsigned>({256, indexInfo.scale.getBitWidth(),
                                         indexInfo.offset.getBitWidth()});
        llvm::APInt scale = indexInfo.scale.sext(w);
        llvm::APInt offset = indexInfo.offset.sext(w);
        llvm::APInt lbAP(w, lb, true);
        llvm::APInt stepAP(w, step, true);
        llvm::APInt lastIterAP(w, numIters - 1, true);
        llvm::APInt first = scale * lbAP + offset;
        llvm::APInt last = scale * (lbAP + lastIterAP * stepAP) + offset;
        llvm::APInt rawMin = first.slt(last) ? first : last;
        llvm::APInt rawMax = first.sgt(last) ? first : last;
        if (rawMin.isNegative() || (rawMax + llvm::APInt(w, winSize, true))
                                       .sgt(llvm::APInt(w, dimSize, true)))
          return false;
      }
    }
  }

  return true;
}

bool WhileLoopInfo::hoistOperationFromLoop(
    OpBuilder &builder, Value operand, Value update,
    mlir::stablehlo::DynamicUpdateSliceOp dusOp, int64_t dusIndex,
    Value &result) {
  SmallVector<int64_t> dimensions = {dusIndex};
  if (!canHoistOperationFromLoop(dusOp, dimensions) || !isStepOne())
    return false;

  auto depIndex = dusOp.getStartIndices()[dusIndex];
  auto indexTy = depIndex.getType();
  auto indexInfo = affineIndexInfo[depIndex];

  if (!indexInfo.scale.isOne()) {
    return false;
  }

  SmallVector<Value> dusStartIndices;
  mlir::enzyme::hoistStartIndicesOutsideLoop(dusOp, builder, dusStartIndices,
                                             dimensions, *this);

  // move the update dim = 0 to dusIndex
  SmallVector<int64_t> perm(dusOp.getStartIndices().size() - 1);
  std::iota(perm.begin(), perm.end(), 1);
  perm.insert(perm.begin() + dusIndex, 0);

  update = stablehlo::TransposeOp::create(builder, dusOp.getLoc(), update,
                                          builder.getDenseI64ArrayAttr(perm));

  auto constOffset = stablehlo::ConstantOp::create(
      builder, dusOp.getLoc(), indexTy,
      cast<ElementsAttr>(makeAttr(indexTy, indexInfo.offset.getSExtValue())));

  Value startVal = start;
  if (start.getType() != indexTy) {
    startVal =
        stablehlo::ConvertOp::create(builder, dusOp.getLoc(), indexTy, start);
  }

  dusStartIndices[dusIndex] =
      stablehlo::AddOp::create(builder, dusOp.getLoc(), startVal, constOffset);

  result = stablehlo::DynamicUpdateSliceOp::create(
      builder, dusOp.getLoc(), operand, update, dusStartIndices);
  return true;
}

// dimension 0 of the update is the batch dimension
bool WhileLoopInfo::hoistOperationFromLoop(
    OpBuilder &builder, Value operand, Value update,
    mlir::stablehlo::DynamicUpdateSliceOp dusOp,
    SmallVectorImpl<int64_t> &dimensions, Value &result) {
  if (!canHoistOperationFromLoop(dusOp, dimensions))
    return false;

  if (dimensions.size() == 1 &&
      hoistOperationFromLoop(builder, operand, update, dusOp, dimensions[0],
                             result)) {
    return true;
  }

  Value scatterIndices;
  constructScatterGatherIndices(dusOp, scatterIndices, builder, dimensions,
                                *this);

  auto updateTy = cast<RankedTensorType>(update.getType());
  auto operandTy = cast<RankedTensorType>(operand.getType());

  SmallVector<int64_t> updateWindowDims(updateTy.getRank() - 1);
  std::iota(updateWindowDims.begin(), updateWindowDims.end(), 1);

  SmallVector<int64_t> scatterDimsToOperandDims(operandTy.getRank());
  std::iota(scatterDimsToOperandDims.begin(), scatterDimsToOperandDims.end(),
            0);

  auto scatterOp = stablehlo::ScatterOp::create(
      builder, dusOp.getLoc(), ValueRange{operand}, scatterIndices,
      ValueRange{update},
      stablehlo::ScatterDimensionNumbersAttr::get(
          dusOp.getContext(),
          /*updateWindowDims*/ updateWindowDims,
          /*insertedWindowDims*/ dimensions,
          /*inputBatchingDims*/ {},
          /*scatterIndicesBatchingDims*/ {},
          /*scatterDimsToOperandDims*/ scatterDimsToOperandDims,
          /*indexVectorDim*/ 1),
      /*indicesAreSorted*/ false, /*uniqueIndices*/ true);
  result = scatterOp.getResult(0);

  Block *updateBody = new Block();
  scatterOp.getUpdateComputation().push_back(updateBody);

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(updateBody);
    auto unrankedTy = RankedTensorType::get({}, updateTy.getElementType());
    updateBody->addArgument(unrankedTy, dusOp.getLoc());
    Value updateInBody = updateBody->addArgument(unrankedTy, dusOp.getLoc());
    stablehlo::ReturnOp::create(builder, dusOp.getLoc(), updateInBody);
  }
  return true;
}

void WhileLoopInfo::propagateBounds() {
  if (!isConstant()) {
    return; // need constant bounds
  }

  auto inductionVariable = getInductionVariable();

  auto inductionType = inductionVariable.getType();
  unsigned bitWidth = 64;
  if (auto tensorType = dyn_cast<RankedTensorType>(inductionType)) {
    if (auto intType = dyn_cast<IntegerType>(tensorType.getElementType())) {
      bitWidth = intType.getWidth();
    }
  }
  this->boundsBitWidth = bitWidth;

  SmallVector<Value> newPropagated;
  auto start = getConstantStart().value();
  auto limit = getConstantLimit().value();
  auto step = getConstantStep().value();

  // Initialize bounds for the induction variable
  Bounds inductionBounds;
  if (step > 0) {
    inductionBounds =
        Bounds{APInt(bitWidth, start, true), APInt(bitWidth, limit - 1, true)};
  } else {
    inductionBounds =
        Bounds{APInt(bitWidth, limit + 1, true), APInt(bitWidth, start, true)};
  }

  propagateBounds(inductionVariable, inductionBounds, newPropagated);
  return;
}

void WhileLoopInfo::propagateBounds(Value v, Bounds curBounds,
                                    SmallVectorImpl<Value> &newPropagated) {
  SmallVector<Value> worklist;
  DenseSet<Operation *> visited;
  worklist.push_back(v);
  boundsMap[v] = curBounds;

  while (!worklist.empty()) {
    auto cur = worklist.pop_back_val();

    for (auto user : cur.getUsers()) {
      if (visited.contains(user)) {
        continue;
      }
      visited.insert(user);

      auto bounds = computeBounds(user);
      if (bounds.has_value()) {
        for (auto result : user->getResults()) {
          boundsMap[result] = bounds.value();
          newPropagated.push_back(result);
          worklist.push_back(result);
        }
      }
    }
  }
}

std::optional<WhileLoopInfo::Bounds> WhileLoopInfo::getBounds(Value value) {
  if (boundsMap.count(value)) {
    return boundsMap.lookup(value);
  }

  // Try to read bounds from IR attribute using the utility function
  if (auto irBounds = enzyme::getBoundsFromIR(value, boundsBitWidth)) {
    return Bounds{irBounds->first, irBounds->second};
  }

  SplatElementsAttr splatAttr;
  if (matchPattern(value, m_Constant(&splatAttr))) {
    auto attr = splatAttr.getSplatValue<Attribute>();
    if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
      auto intVal = intAttr.getValue().sextOrTrunc(boundsBitWidth);
      return Bounds{intVal, intVal};
    }
  }
  return std::nullopt;
}

// Helper functions for APInt min/max since std::min/max don't work with APInt
static APInt smin(const APInt &a, const APInt &b) { return a.slt(b) ? a : b; }
static APInt smax(const APInt &a, const APInt &b) { return a.sgt(b) ? a : b; }

std::optional<WhileLoopInfo::Bounds>
WhileLoopInfo::computeBounds(Operation *op) {
  if (!op || !stablehlo::hasTraitElementwise(op)) {
    return std::nullopt;
  }

  if (op->getNumOperands() == 1) {
    if (isa<stablehlo::SineOp, stablehlo::CosineOp>(op)) {
      APInt one(boundsBitWidth, 1);
      return Bounds{-one, one};
    }

    auto optionalBounds = getBounds(op->getOperand(0));
    if (!optionalBounds.has_value()) {
      return std::nullopt;
    }
    auto bounds = optionalBounds.value();

    return TypeSwitch<Operation *, std::optional<Bounds>>(op)
        .Case<stablehlo::NegOp>([&](stablehlo::NegOp negOp) {
          return Bounds{-bounds.max, -bounds.min};
        })
        .Case<stablehlo::AbsOp>([&](stablehlo::AbsOp absOp) {
          APInt zero(boundsBitWidth, 0);
          if (bounds.min.sge(zero)) { // all positive
            return Bounds{bounds.min, bounds.max};
          } else if (bounds.max.sle(zero)) { // all negative
            return Bounds{-bounds.max, -bounds.min};
          } else { // mixed signs
            APInt newMax = bounds.max.abs().sgt(bounds.min.abs())
                               ? bounds.max.abs()
                               : (-bounds.min).abs();
            return Bounds{zero, newMax};
          }
        })
        .Case<stablehlo::ConvertOp>([&](stablehlo::ConvertOp convertOp)
                                        -> std::optional<Bounds> {
          auto outType = convertOp.getResult().getType();
          if (auto tensorType = dyn_cast<RankedTensorType>(outType)) {
            if (auto intType =
                    dyn_cast<IntegerType>(tensorType.getElementType())) {
              unsigned outBitWidth = intType.getWidth();
              if (boundsBitWidth < outBitWidth) {
                return std::nullopt;
              }
              APInt outMin =
                  APInt::getSignedMinValue(outBitWidth).sext(boundsBitWidth);
              APInt outMax =
                  APInt::getSignedMaxValue(outBitWidth).sext(boundsBitWidth);
              if (bounds.min.sge(outMin) && bounds.max.sle(outMax)) {
                return Bounds{bounds.min, bounds.max};
              }
            }
          }
          return std::nullopt;
        })
        .Default([&](Operation *) { return std::nullopt; });
  }

  if (op->getNumOperands() == 2) {
    auto lhsOptionalBounds = getBounds(op->getOperand(0));
    auto rhsOptionalBounds = getBounds(op->getOperand(1));

    if (!lhsOptionalBounds.has_value() || !rhsOptionalBounds.has_value()) {
      return std::nullopt;
    }

    auto lhsBounds = lhsOptionalBounds.value();
    auto rhsBounds = rhsOptionalBounds.value();

    return TypeSwitch<Operation *, std::optional<Bounds>>(op)
        .Case<stablehlo::AddOp>([&](stablehlo::AddOp addOp) {
          return Bounds{lhsBounds.min + rhsBounds.min,
                        lhsBounds.max + rhsBounds.max};
        })
        .Case<stablehlo::SubtractOp>([&](stablehlo::SubtractOp subOp) {
          return Bounds{lhsBounds.min - rhsBounds.max,
                        lhsBounds.max - rhsBounds.min};
        })
        .Case<stablehlo::MulOp>([&](stablehlo::MulOp mulOp) {
          auto p1 = lhsBounds.min * rhsBounds.min;
          auto p2 = lhsBounds.min * rhsBounds.max;
          auto p3 = lhsBounds.max * rhsBounds.min;
          auto p4 = lhsBounds.max * rhsBounds.max;
          return Bounds{smin(smin(p1, p2), smin(p3, p4)),
                        smax(smax(p1, p2), smax(p3, p4))};
        })
        .Case<stablehlo::DivOp>(
            [&](stablehlo::DivOp divOp) -> std::optional<Bounds> {
              APInt zero(boundsBitWidth, 0);
              if (rhsBounds.min.sle(zero) && rhsBounds.max.sge(zero)) {
                // divisor range includes zero, cannot compute safe bounds
                return std::nullopt;
              }
              auto d1 = lhsBounds.min.sdiv(rhsBounds.min);
              auto d2 = lhsBounds.min.sdiv(rhsBounds.max);
              auto d3 = lhsBounds.max.sdiv(rhsBounds.min);
              auto d4 = lhsBounds.max.sdiv(rhsBounds.max);

              return Bounds{smin(smin(d1, d2), smin(d3, d4)),
                            smax(smax(d1, d2), smax(d3, d4))};
            })
        .Case<stablehlo::MinOp>([&](stablehlo::MinOp minOp) {
          return Bounds{smin(lhsBounds.min, rhsBounds.min),
                        smin(lhsBounds.max, rhsBounds.max)};
        })
        .Case<stablehlo::MaxOp>([&](stablehlo::MaxOp maxOp) {
          return Bounds{smax(lhsBounds.min, rhsBounds.min),
                        smax(lhsBounds.max, rhsBounds.max)};
        })
        .Case<stablehlo::RemOp>(
            [&](stablehlo::RemOp remOp) -> std::optional<Bounds> {
              // Only handle constant positive RHS for now
              if (rhsBounds.min != rhsBounds.max) {
                return std::nullopt;
              }
              APInt zero(boundsBitWidth, 0);
              APInt rhsVal = rhsBounds.min;
              if (rhsVal.sle(zero)) {
                return std::nullopt;
              }
              // For x % M where M > 0:
              // If lhs >= 0: result is in [0, min(lhs_max, M-1)]
              // If lhs < 0: result is in [max(lhs_min, -(M-1)), 0]
              // If mixed: result is in [max(lhs_min, -(M-1)), min(lhs_max,
              // M-1)]
              APInt maxRemainder = rhsVal - 1;
              APInt minRemainder = -(rhsVal - 1);

              if (lhsBounds.min.sge(zero)) {
                // All non-negative
                return Bounds{zero, smin(lhsBounds.max, maxRemainder)};
              } else if (lhsBounds.max.sle(zero)) {
                // All non-positive
                return Bounds{smax(lhsBounds.min, minRemainder), zero};
              } else {
                // Mixed signs
                return Bounds{smax(lhsBounds.min, minRemainder),
                              smin(lhsBounds.max, maxRemainder)};
              }
            })
        .Default([&](Operation *) { return std::nullopt; });
  }

  return std::nullopt;
}

void hoistChainOfOps(llvm::MapVector<Value, SmallVector<Operation *>> &hoistMap,
                     OpBuilder &builder, stablehlo::WhileOp whileOp,
                     WhileLoopInfo &info,
                     DenseMap<Value, Value> &hoistedValues) {
  IRMapping mapper;
  for (auto &[val, ops] : hoistMap) {
    llvm::SetVector<Operation *> toHoist(ops.begin(), ops.end());
    auto sorted = topologicalSort(toHoist);

    for (auto &op : sorted) {
      if (llvm::all_of(op->getResults(),
                       [&](Value v) { return mapper.contains(v); }))
        continue;

      for (auto operand : op->getOperands()) {
        if (mapper.contains(operand)) {
          continue;
        }

        if (!definedOutside(operand, whileOp)) {
          Value outerValue;
          if (isDirectlyInvariant(whileOp, operand, outerValue)) {
            mapper.map(operand, outerValue);
          }
        }
      }
      auto hoisted = builder.clone(*op, mapper);
      for (auto [origRes, newRes] :
           llvm::zip_equal(op->getResults(), hoisted->getResults())) {
        mapper.map(origRes, newRes);
      }
    }

    hoistedValues[val] = mapper.lookup(val);
  }
}

template void hoistStartIndicesOutsideLoop<stablehlo::DynamicSliceOp>(
    stablehlo::DynamicSliceOp op, OpBuilder &builder,
    SmallVectorImpl<Value> &newStartIndices,
    SmallVectorImpl<int64_t> &dimensions, WhileLoopInfo &whileLoopInfo);

template void hoistStartIndicesOutsideLoop<stablehlo::DynamicUpdateSliceOp>(
    stablehlo::DynamicUpdateSliceOp op, OpBuilder &builder,
    SmallVectorImpl<Value> &newStartIndices,
    SmallVectorImpl<int64_t> &dimensions, WhileLoopInfo &whileLoopInfo);

} // namespace enzyme
} // namespace mlir
