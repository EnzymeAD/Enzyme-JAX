//===- StableHLOAutoDiffOpInterfaceImpl.cpp - Interface external model ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the MLIR stablehlo dialect.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Implementations/LoopCheckpointing.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"
#include "Enzyme/MLIR/Passes/RemovalUtils.h"
#include "src/enzyme_ad/jax/Implementations/SHLOGenericBatchOpInterface.h"

#include "mlir/Analysis/TopologicalSortUtils.h"

#include "llvm/ADT/PointerUnion.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Interfaces/Utils/MemorySlotUtils.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/RegionUtils.h"

#include "Dialect/Ops.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/TypeUtilities.h"

#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Implementations/OnlineCheckpointing.h"
#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"
#include "src/enzyme_ad/jax/Utils.h"
#include <cstdint>
#include <utility>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::stablehlo;

static int64_t to_i64(int64_t x) { return x; }
static int64_t to_i64(llvm::APInt x) { return x.getSExtValue(); }

static mlir::DenseI64ArrayAttr getI64Attr(OpBuilder &builder,
                                          llvm::ArrayRef<int64_t> vals) {
  return builder.getDenseI64ArrayAttr(vals);
}

static int64_t getI64Value(llvm::ArrayRef<int64_t> attr, size_t pos) {
  return attr[pos];
}

static mlir::DenseBoolArrayAttr getBoolAttr(OpBuilder &builder,
                                            llvm::ArrayRef<bool> vals) {
  return builder.getDenseBoolArrayAttr(vals);
}

static llvm::ArrayRef<bool> getBoolIter(llvm::ArrayRef<bool> vals) {
  return vals;
}

Value makeIntegerConstant(Location loc, OpBuilder &builder, Type type,
                          int64_t val) {
  auto unrankedTensorType = RankedTensorType::get({}, type);
  return ConstantOp::create(
             builder, loc, unrankedTensorType,
             SplatElementsAttr::get(
                 unrankedTensorType,
                 ArrayRef<Attribute>(IntegerAttr::get(type, val))))
      .getResult();
}

static Value makeI64Constant(Location loc, OpBuilder &builder, int64_t val) {
  return makeIntegerConstant(loc, builder, builder.getI64Type(), val);
}

static Value makeI32Constant(Location loc, OpBuilder &builder, int32_t val) {
  return makeIntegerConstant(loc, builder, builder.getI32Type(), val);
}

static Value makeZero(OpBuilder &builder, Location loc, Type T) {
  auto TT = dyn_cast<mlir::ShapedType>(T);
  return TT && TT.getElementType().isIntOrIndexOrFloat()
             ? stablehlo::ConstantOp::create(builder, loc, T,
                                             cast<ElementsAttr>(makeAttr(T, 0)))
             : cast<AutoDiffTypeInterface>(T).createNullValue(builder, loc);
}

static inline Operation *createAddRegion(Operation *op) {
  mlir::OpBuilder builder(op->getContext());
  mlir::Block *block = new Block();
  op->getRegion(0).push_back(block);
  auto elemType = cast<ShapedType>(op->getResult(0).getType()).getElementType();
  auto tensorType = RankedTensorType::get({}, elemType);
  block->addArguments({tensorType, tensorType}, {op->getLoc(), op->getLoc()});
  builder.setInsertionPointToEnd(block);
  mlir::stablehlo::ReturnOp::create(
      builder, op->getLoc(),
      mlir::stablehlo::AddOp::create(
          builder, op->getLoc(), block->getArgument(0), block->getArgument(1))
          ->getResult(0));
  return op;
}

// Row-major position of each element within its reduction window.
static Value createWindowIndex(OpBuilder &builder, Location loc,
                               RankedTensorType idxTy,
                               ArrayRef<int64_t> reducedDims) {
  SmallVector<int64_t> dims(reducedDims);
  llvm::sort(dims);
  Value linIdx = nullptr;
  int64_t stride = 1;
  for (int64_t d : llvm::reverse(dims)) {
    Value iota = IotaOp::create(builder, loc, idxTy, d);
    if (stride != 1)
      iota = MulOp::create(
          builder, loc, iota,
          ConstantOp::create(builder, loc,
                             cast<ElementsAttr>(makeAttr(idxTy, stride))));
    linIdx = linIdx ? AddOp::create(builder, loc, linIdx, iota) : iota;
    stride *= idxTy.getDimSize(d);
  }
  return linIdx ? linIdx
                : ConstantOp::create(builder, loc,
                                     cast<ElementsAttr>(makeAttr(idxTy, 0)));
}

// Computes the window index (see createWindowIndex) of the element that
// `result`, a reduce maximum/minimum of `input` and `init`, is taken from: the
// last one on ties, a NaN over any number, and -1 when the init value wins.
//
// Without NaNs the winners are the elements equal to the result. With them,
// the winners are the NaN elements, or the init value if only it is NaN; they
// are found without looking at the result, since not every backend returns
// NaN for a reduction over one. Each step is elementwise or a reduction with
// a single operation, so it vectorizes, unlike a reduction that carries the
// value and its index.
static Value createWinnerIndex(OpBuilder &builder, Location loc, Value input,
                               Value init, Value result,
                               ArrayRef<int64_t> reducedDims) {
  auto inTy = cast<RankedTensorType>(input.getType());
  int64_t windowSize = 1;
  SmallVector<int64_t> resShape, keptDims;
  for (auto [i, size] : llvm::enumerate(inTy.getShape())) {
    if (llvm::is_contained(reducedDims, (int64_t)i)) {
      windowSize *= size;
    } else {
      resShape.push_back(size);
      keptDims.push_back(i);
    }
  }
  Type idxElTy = windowSize <= std::numeric_limits<int32_t>::max()
                     ? builder.getI32Type()
                     : builder.getI64Type();

  auto idxTy = RankedTensorType::get(inTy.getShape(), idxElTy);
  auto idxScalarTy = RankedTensorType::get({}, idxElTy);
  auto keptAttr = builder.getDenseI64ArrayAttr(keptDims);

  auto cmp = [&](Value x, Value y, ComparisonDirection dir) -> Value {
    return CompareOp::create(builder, loc, x, y, dir);
  };
  // A reduction of `value` with a single operation.
  auto reduce = [&](Value value, Value initValue, auto createInner) -> Value {
    auto scalarTy = cast<RankedTensorType>(initValue.getType());
    auto red = ReduceOp::create(
        builder, loc,
        TypeRange{RankedTensorType::get(resShape, scalarTy.getElementType())},
        ValueRange{value}, ValueRange{initValue}, reducedDims);
    Block *block = new Block();
    red.getBody().push_back(block);
    block->addArguments({scalarTy, scalarTy}, {loc, loc});
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(block);
    Value combined = createInner(block->getArgument(0), block->getArgument(1));
    ReturnOp::create(builder, loc, ValueRange{combined});
    return red.getResult(0);
  };

  Value resultBc =
      BroadcastInDimOp::create(builder, loc, inTy, result, keptAttr);
  Value isWinner = cmp(input, resultBc, ComparisonDirection::EQ);
  if (isa<FloatType>(inTy.getElementType())) {
    auto boolTy = cast<RankedTensorType>(isWinner.getType());
    auto boolScalarTy = RankedTensorType::get({}, boolTy.getElementType());
    Value inputNan = cmp(input, input, ComparisonDirection::NE);
    Value noNan = ConstantOp::create(
        builder, loc, cast<ElementsAttr>(makeAttr(boolScalarTy, 0)));
    Value anyNan = reduce(inputNan, noNan, [&](Value a, Value b) -> Value {
      return stablehlo::OrOp::create(builder, loc, a, b);
    });
    Value anyNanBc =
        BroadcastInDimOp::create(builder, loc, boolTy, anyNan, keptAttr);
    Value initNan = cmp(init, init, ComparisonDirection::NE);
    Value initOk = stablehlo::NotOp::create(builder, loc, initNan);
    Value initOkBc = BroadcastInDimOp::create(builder, loc, boolTy, initOk,
                                              builder.getDenseI64ArrayAttr({}));
    Value equalsResult =
        stablehlo::AndOp::create(builder, loc, isWinner, initOkBc);
    isWinner = SelectOp::create(builder, loc, anyNanBc, inputNan, equalsResult);
  }

  Value linIdx = createWindowIndex(builder, loc, idxTy, reducedDims);
  Value notFound = ConstantOp::create(
      builder, loc, cast<ElementsAttr>(makeAttr(idxScalarTy, -1)));
  Value noCandidate =
      ConstantOp::create(builder, loc, cast<ElementsAttr>(makeAttr(idxTy, -1)));
  Value candidates =
      SelectOp::create(builder, loc, isWinner, linIdx, noCandidate);
  return reduce(candidates, notFound, [&](Value a, Value b) -> Value {
    return stablehlo::MaxOp::create(builder, loc, a, b);
  });
}

Operation *cloneWithNewResultTypes(Operation *op, OpBuilder &builder,
                                   IRMapping &mapper,
                                   TypeRange newResultTypes) {
  OperationState state(op->getLoc(), op->getName());
  state.addTypes(newResultTypes);

  SmallVector<Value, 8> operands;
  operands.reserve(op->getNumOperands());
  for (auto opValue : op->getOperands())
    operands.push_back(mapper.lookup(opValue));
  state.addOperands(operands);

  state.addAttributes(op->getAttrs());

  for (Region &region : op->getRegions()) {
    Region *newRegion = state.addRegion();
    region.cloneInto(newRegion, mapper);
  }

  return builder.create(state);
}

static inline DenseI64ArrayAttr getBroadcastInDimsAttr(OpBuilder &builder,
                                                       ArrayRef<int64_t> dims) {
  return builder.getDenseI64ArrayAttr(dims);
}

static inline SmallVector<int64_t> shiftDimensions(ArrayRef<int64_t> dims,
                                                   SmallVector<int64_t> newDims,
                                                   int64_t addFactor) {
  SmallVector<int64_t> shiftedDims(newDims.begin(), newDims.end());
  for (auto dim : dims) {
    shiftedDims.push_back(dim + addFactor);
  }
  return shiftedDims;
}

namespace {

using mlir::stablehlo::TransposeOp;
#include "src/enzyme_ad/jax/Implementations/StableHLODerivatives.inc"

// From
// https://github.com/openxla/stablehlo/blob/5d1a9c892500c2e9fecbfedfa66ffe84ff1caf7b/stablehlo/dialect/StablehloOps.cpp#L1498C1-L1532C1
bool hasSameOperandAndResultTypes(Operation &op) {
  Type expected;
  if (op.getNumResults() != 0)
    expected = op.getResult(0).getType();
  if (op.getNumOperands() != 0)
    expected = op.getOperand(0).getType();
  if (!expected)
    return false;

  auto typeMatch = [&](Type actual) { return actual == expected; };
  return llvm::all_of(op.getOperandTypes(), typeMatch) &&
         llvm::all_of(op.getResultTypes(), typeMatch);
}

template <typename OpTy> static bool isEligibleForCompactPrint(OpTy op) {
  // Check E1.
  auto &block = op.getBody().front();
  if (!hasSingleElement(block.without_terminator()))
    return false;

  Operation &innerOp = *block.begin();

  // Check E2.
  if (innerOp.getDialect() != op->getDialect())
    return false;

  if (innerOp.getNumOperands() != 2 ||
      !innerOp.hasTrait<mlir::OpTrait::OneResult>() ||
      !hasSameOperandAndResultTypes(innerOp) ||
      !innerOp.hasTrait<mlir::hlo::OpTrait::IsCommutative>() ||
      !innerOp.hasTrait<mlir::OpTrait::ZeroRegions>())
    return false;

  // Check E3.
  if (op.getInputs().empty())
    return false;

  auto elemType =
      cast<ShapedType>(op.getInputs()[0].getType()).getElementType();
  auto expectedInnerOpType = RankedTensorType::get(/*shape=*/{}, elemType);
  if (innerOp.getOperands()[0].getType() != expectedInnerOpType)
    return false;

  // Check E4.
  if (!llvm::equal(block.getArguments(), innerOp.getOperands()))
    return false;

  // Check E5.
  auto retOp = dyn_cast<ReturnOp>(block.getTerminator());
  if (!retOp)
    return false;

  return llvm::equal(innerOp.getResults(), retOp.getOperands());
}

template <typename OpTy>
class AutoDiffReduceCF : public ControlFlowAutoDiffOpInterface::ExternalModel<
                             AutoDiffReduceCF<OpTy>, OpTy> {
public:
  Operation *createWithShadows(Operation *op, OpBuilder &builder,
                               MGradientUtils *gutils, Operation *original,
                               ValueRange remappedOperands,
                               TypeRange rettys) const {
    return OpTy::create(builder, original->getLoc(), rettys, remappedOperands,
                        original->getAttrs());
  }
};

template <typename OpTy>
class AutoDiffReduceFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffReduceFwd<OpTy>, OpTy> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto red = cast<OpTy>(orig);
    if (!isEligibleForCompactPrint(red)) {
      orig->emitError() << "Unsupported operation in reduction autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    Operation &innerOp = red.getBody().front().front();

    if (isa<MaxOp>(innerOp) || isa<MinOp>(innerOp)) {
      llvm::SmallDenseSet<unsigned> operandPositionsToShadow;
      llvm::SmallDenseSet<unsigned> resultPositionsToShadow;
      for (auto operand : orig->getOpResults()) {
        if (!gutils->isConstantValue(operand)) {
          operandPositionsToShadow.insert(
              red.getInitValues().getBeginOperandIndex() +
              operand.getResultNumber());
          operandPositionsToShadow.insert(
              red.getInputs().getBeginOperandIndex() +
              operand.getResultNumber());
          resultPositionsToShadow.insert(operand.getResultNumber());
        }
      }
      return mlir::enzyme::detail::controlFlowForwardHandler(
          orig, builder, gutils, operandPositionsToShadow,
          resultPositionsToShadow);
    }

    if (!isa<AddOp>(innerOp)) {
      orig->emitError() << "Unsupported operation in reduction autodiff(2): "
                        << *orig << "\n";
      return failure();
    }

    Operation *primal = gutils->getNewFromOriginal(orig);

    IRMapping map;
    for (auto &operand : orig->getOpOperands()) {
      bool isInitVal = operand.getOperandNumber() >=
                       red.getInitValues().getBeginOperandIndex();
      if (!gutils->isConstantValue(operand.get())) {
        if (gutils->width > 1 && isInitVal) {
          orig->emitError()
              << "Unsupported non-constant init arg to batched reduce forward "
                 "handler(opidx="
              << operand.getOperandNumber() << ", op=" << operand.get()
              << ")\n";
          return failure();
        }
        map.map(operand.get(), gutils->invertPointerM(operand.get(), builder));
        continue;
      }
      if (auto iface =
              dyn_cast<AutoDiffTypeInterface>(operand.get().getType())) {
        if (!iface.isMutable()) {
          Type retTy = iface.getShadowType(isInitVal ? 1 : gutils->width);
          auto toret = cast<AutoDiffTypeInterface>(retTy).createNullValue(
              builder, operand.get().getLoc());
          map.map(operand.get(), toret);
          continue;
        }
      }
      orig->emitError() << "Unsupported constant arg to reduce forward "
                           "handler(opidx="
                        << operand.getOperandNumber()
                        << ", op=" << operand.get() << ")\n";
      return failure();
    }

    Operation *shadow;
    SmallVector<Type> newResultTypes;
    if (gutils->width > 1) { // batched forward mode
      SmallVector<Type> newResultTypes;
      for (auto result : orig->getResults()) {
        auto oldType = dyn_cast<RankedTensorType>(result.getType());
        if (!oldType || !oldType.hasStaticShape()) {
          orig->emitError("Unsupported result type for batched reduce\n");
          return failure();
        }

        SmallVector<int64_t> newShape;
        newShape.push_back(gutils->width); // prepend batch dim
        newShape.append(oldType.getShape().begin(), oldType.getShape().end());

        newResultTypes.push_back(
            RankedTensorType::get(newShape, oldType.getElementType()));
      }

      shadow = cloneWithNewResultTypes(orig, builder, map, newResultTypes);
    } else {
      shadow = builder.clone(*orig, map);
    }

    if (auto invAdd =
            gutils->invertedPointers.lookupOrNull(innerOp.getResult(0))) {
      gutils->invertedPointers.erase(innerOp.getResult(0));
      gutils->erase(invAdd.getDefiningOp());
    }
    BitVector baToErase(cast<OpTy>(primal).getBody().front().getNumArguments());
    for (auto ba : red.getBody().front().getArguments()) {
      if (auto invBA = dyn_cast_or_null<BlockArgument>(
              gutils->invertedPointers.lookupOrNull(ba))) {
        gutils->invertedPointers.erase(ba);
        baToErase.set(invBA.getArgNumber());
      }
    }
    cast<OpTy>(primal).getBody().front().eraseArguments(baToErase);

    if (gutils->width > 1) { // batched forward mode
      if constexpr (std::is_same_v<OpTy, ReduceOp>) {
        auto dimsAttr =
            dyn_cast<DenseI64ArrayAttr>(shadow->getAttr("dimensions"));
        if (!dimsAttr) {
          shadow->emitError("Missing 'dimensions' attribute on ReduceOp");
          return failure();
        }

        SmallVector<int64_t> dims;
        for (int64_t d : dimsAttr.asArrayRef())
          dims.push_back(d + 1);

        shadow->setAttr("dimensions",
                        DenseI64ArrayAttr::get(builder.getContext(), dims));
      } else if constexpr (std::is_same_v<OpTy, ReduceWindowOp>) {
        auto shadowRW = cast<ReduceWindowOp>(shadow);
        SmallVector<int64_t> windowDims = {1};
        windowDims.append(shadowRW.getWindowDimensions().begin(),
                          shadowRW.getWindowDimensions().end());
        shadowRW.setWindowDimensionsAttr(
            builder.getDenseI64ArrayAttr(windowDims));

        if (shadowRW.getWindowStrides()) {
          SmallVector<int64_t> windowStrides = {1};
          windowStrides.append(shadowRW.getWindowStrides()->begin(),
                               shadowRW.getWindowStrides()->end());
          shadowRW.setWindowStridesAttr(
              builder.getDenseI64ArrayAttr(windowStrides));
        }

        if (shadowRW.getBaseDilations()) {
          SmallVector<int64_t> baseDilations = {1};
          baseDilations.append(shadowRW.getBaseDilations()->begin(),
                               shadowRW.getBaseDilations()->end());
          shadowRW.setBaseDilationsAttr(
              builder.getDenseI64ArrayAttr(baseDilations));
        }

        if (shadowRW.getWindowDilations()) {
          SmallVector<int64_t> windowDilations = {1};
          windowDilations.append(shadowRW.getWindowDilations()->begin(),
                                 shadowRW.getWindowDilations()->end());
          shadowRW.setWindowDilationsAttr(
              builder.getDenseI64ArrayAttr(windowDilations));
        }

        if (shadowRW.getPadding()) {
          auto paddingOriginal =
              llvm::to_vector(shadowRW.getPadding()->getValues<int64_t>());
          auto paddingType = RankedTensorType::get(
              {static_cast<int64_t>(1 + paddingOriginal.size() / 2), 2},
              builder.getI64Type());
          SmallVector<int64_t> newPadding = {0, 0};
          newPadding.append(paddingOriginal.begin(), paddingOriginal.end());
          shadowRW.setPaddingAttr(
              mlir::DenseIntElementsAttr::get(paddingType, newPadding));
        }
      }
    }

    size_t shadowCnt = 0;
    for (auto origRes : orig->getResults()) {
      if (!gutils->isConstantValue(origRes)) {
        gutils->setDiffe(origRes, shadow->getResult(shadowCnt), builder);
        shadowCnt++;
      }
    }
    gutils->eraseIfUnused(orig);
    return success();
  }
};

class AutoDiffIfFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffIfFwd,
                                                stablehlo::IfOp> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    llvm::SmallDenseSet<unsigned> operandPositionsToShadow;
    llvm::SmallDenseSet<unsigned> resultPositionsToShadow;

    for (auto res : orig->getOpResults()) {
      if (!gutils->isConstantValue(res))
        resultPositionsToShadow.insert(res.getResultNumber());
    }

    return mlir::enzyme::detail::controlFlowForwardHandler(
        orig, builder, gutils, operandPositionsToShadow,
        resultPositionsToShadow);
  }
};

class AutoDiffIfCF
    : public ControlFlowAutoDiffOpInterface::ExternalModel<AutoDiffIfCF,
                                                           stablehlo::IfOp> {
public:
  Operation *createWithShadows(Operation *op, OpBuilder &builder,
                               MGradientUtils *gutils, Operation *original,
                               ValueRange remappedOperands,
                               TypeRange rettys) const {
    return stablehlo::IfOp::create(builder, original->getLoc(), rettys,
                                   remappedOperands, original->getAttrs());
  }
};

static SmallVector<Value> takeResultAdjoints(Operation *orig,
                                             OpBuilder &builder,
                                             MGradientUtilsReverse *gutils) {
  SmallVector<Value> adjoints;
  for (auto ret : orig->getResults()) {
    if (gutils->isConstantValue(ret)) {
      adjoints.push_back(nullptr);
      continue;
    }
    adjoints.push_back(gutils->diffe(ret, builder));
    gutils->zeroDiffe(ret, builder);
  }
  return adjoints;
}

class AutoDiffIfRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffIfRev,
                                                       stablehlo::IfOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    SmallVector<Value> adjoints = takeResultAdjoints(orig, builder, gutils);
    auto revOp = stablehlo::IfOp::create(
        builder, orig->getLoc(), ArrayRef<mlir::Type>{},
        gutils->popCache(caches[0], builder), orig->getAttrs());

    bool valid = true;
    for (auto &&[origReg, newReg] :
         llvm::zip_equal(orig->getRegions(), revOp->getRegions())) {
      Block *oBB = &origReg.front();

      newReg.push_back(new Block());
      Block *reverseBB = &newReg.front();

      OpBuilder revBuilder(reverseBB, reverseBB->end());
      auto term = oBB->getTerminator();

      for (auto &&[adjoint, op] :
           llvm::zip_equal(adjoints, term->getOperands())) {
        if (!adjoint)
          continue;
        if (gutils->isConstantValue(op))
          continue;

        gutils->addToDiffe(op, adjoint, revBuilder);
      }

      auto first = oBB->rbegin();
      first++; // skip terminator

      auto last = oBB->rend();

      for (auto it = first; it != last; ++it) {
        Operation *op = &*it;
        valid &= gutils->Logic.visitChild(op, revBuilder, gutils).succeeded();
      }

      stablehlo::ReturnOp::create(revBuilder, orig->getLoc(),
                                  ArrayRef<Value>{});
    }

    return success(valid);
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    SmallVector<Value> caches;

    auto op = cast<stablehlo::IfOp>(orig);

    Operation *newOp = gutils->getNewFromOriginal(orig);
    OpBuilder cacheBuilder(newOp);

    Value predCache = gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getPred()), cacheBuilder);
    caches.push_back(predCache);

    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

class AutoDiffCaseFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffCaseFwd,
                                                stablehlo::CaseOp> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    llvm::SmallDenseSet<unsigned> operandPositionsToShadow;
    llvm::SmallDenseSet<unsigned> resultPositionsToShadow;

    for (auto res : orig->getOpResults()) {
      if (!gutils->isConstantValue(res))
        resultPositionsToShadow.insert(res.getResultNumber());
    }
    return mlir::enzyme::detail::controlFlowForwardHandler(
        orig, builder, gutils, operandPositionsToShadow,
        resultPositionsToShadow);
  }
};

class AutoDiffCaseCF
    : public ControlFlowAutoDiffOpInterface::ExternalModel<AutoDiffCaseCF,
                                                           stablehlo::CaseOp> {
public:
  Operation *createWithShadows(Operation *op, OpBuilder &builder,
                               MGradientUtils *gutils, Operation *original,
                               ValueRange remappedOperands,
                               TypeRange rettys) const {
    return stablehlo::CaseOp::create(
        builder, original->getLoc(), rettys, remappedOperands,
        original->getAttrs(), cast<stablehlo::CaseOp>(op).getBranches().size());
  }
};

class AutoDiffCaseRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffCaseRev,
                                                       stablehlo::CaseOp> {
public:
  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<stablehlo::CaseOp>(orig);
    OpBuilder cacheBuilder(gutils->getNewFromOriginal(orig));
    return {gutils->initAndPushCache(gutils->getNewFromOriginal(op.getIndex()),
                                     cacheBuilder)};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto caseOp = cast<stablehlo::CaseOp>(orig);
    SmallVector<Value> adjoints = takeResultAdjoints(orig, builder, gutils);
    auto revOp = stablehlo::CaseOp::create(
        builder, orig->getLoc(), ArrayRef<mlir::Type>{},
        gutils->popCache(caches[0], builder), orig->getAttrs(),
        caseOp.getBranches().size());
    bool valid = true;
    for (auto &&[origReg, newReg] :
         llvm::zip_equal(orig->getRegions(), revOp->getRegions())) {
      Block *oBB = &origReg.front();

      newReg.push_back(new Block());
      Block *reverseBB = &newReg.front();

      OpBuilder revBuilder(reverseBB, reverseBB->end());
      auto term = oBB->getTerminator();

      for (auto &&[adjoint, op] :
           llvm::zip_equal(adjoints, term->getOperands())) {
        if (!adjoint)
          continue;
        if (gutils->isConstantValue(op))
          continue;

        gutils->addToDiffe(op, adjoint, revBuilder);
      }

      auto first = oBB->rbegin(); // terminator
      first++;

      auto last = oBB->rend();

      for (auto it = first; it != last; ++it) {
        Operation *op = &*it;
        valid &= gutils->Logic.visitChild(op, revBuilder, gutils).succeeded();
      }

      stablehlo::ReturnOp::create(revBuilder, orig->getLoc(),
                                  ArrayRef<Value>{});
    }
    return success(valid);
  }
};

class AutoDiffWhileFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffWhileFwd, WhileOp> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<WhileOp>(orig);

    llvm::SmallDenseSet<unsigned> operandPositionsToShadow;
    llvm::SmallDenseSet<unsigned> resultPositionsToShadow;

    for (auto &&[res, arg] :
         llvm::zip(op->getResults(), op.getBody().front().getArguments()))
      if (!gutils->isConstantValue(res) || !gutils->isConstantValue(arg)) {
        operandPositionsToShadow.insert(res.getResultNumber());
        resultPositionsToShadow.insert(res.getResultNumber());
      }

    auto res = mlir::enzyme::detail::controlFlowForwardHandler(
        op, builder, gutils, operandPositionsToShadow, resultPositionsToShadow);

    // Rewrite block arguments to match the shadowing
    for (auto reg : {&op.getCond(), &op.getBody()}) {
      auto nb = gutils->getNewFromOriginal(&reg->front());
      size_t curidx = 0;
      for (auto arg : reg->front().getArguments()) {
        curidx++;
        auto idx = arg.getArgNumber();
        if (resultPositionsToShadow.count(idx)) {
          if (gutils->isConstantValue(arg)) {
            nb->insertArgument(curidx,
                               cast<AutoDiffTypeInterface>(arg.getType())
                                   .getShadowType(gutils->width),
                               op.getLoc());
          }
          curidx++;
        }
      }
    }

    return res;
  }
};

class AutoDiffWhileRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffWhileRev,
                                                       WhileOp>,
      public LoopCheckpointing<AutoDiffWhileRev, stablehlo::WhileOp> {

  // Both checkpointing schemes are handled by LoopCheckpointing (see the hook
  // block below), so all that is left to pick between here is a reverse loop
  // whose trip count is a compile-time constant and one that has to read it
  // back from a cache.
  enum ReverseMode { CONSTANT, UNKNOWN };
  struct ReverseModeInfo {
    enum ReverseMode mode = UNKNOWN;
    WhileLoopInfo info;

    ReverseModeInfo(stablehlo::WhileOp op) : info(op) {}
  };

  static struct ReverseModeInfo getReverseMode(Operation *orig) {
    struct ReverseModeInfo revInfo(cast<stablehlo::WhileOp>(orig));

    if (!revInfo.info.computeInfo().succeeded() || !revInfo.info.isValid())
      return revInfo;

    if (revInfo.info.isConstant())
      revInfo.mode = CONSTANT;

    return revInfo;
  }

  // Drop the entries `mapping` holds for the block arguments inside `op`'s
  // regions, so the clone gets its own. Region::cloneInto reuses an existing
  // entry rather than materializing a fresh argument (`!mapper.contains(arg)`),
  // so a leftover entry -- from an earlier clone of the same body, or inherited
  // from the whole-function primal clone -- would leave the cloned regions
  // argument-less and silently wire their bodies back to that other copy. Block
  // arguments are the only entities that need this: the cloner maps blocks and
  // nested op results unconditionally as it goes.
  static void forgetNestedBlockArgs(Operation *op, IRMapping &mapping) {
    for (Region &region : op->getRegions())
      for (Block &block : region) {
        for (BlockArgument arg : block.getArguments())
          mapping.erase(Value(arg));
        for (Operation &nested : block)
          forgetNestedBlockArgs(&nested, mapping);
      }
  }

  // forceAugmentedReturns gives each block nested in the augmented body of
  // `orig` a shadow argument after each active mutable argument (e.g. the
  // buffers of a jit_region). Checkpointing copies that body into primal-only
  // recompute loops and erases it before any reverse rule gets to use the
  // shadows, so the copies would keep arguments nothing provides. Drop them up
  // front; reverse rules visiting the replayed body re-create what they need.
  static void dropNestedShadowArgs(Operation *orig,
                                   MGradientUtilsReverse *gutils) {
    orig->walk([&](Block *blk) {
      Block *nblk = gutils->getNewFromOriginal(blk);
      if (nblk->getNumArguments() == blk->getNumArguments())
        return;
      for (BlockArgument val : llvm::reverse(blk->getArguments())) {
        if (gutils->isConstantValue(val))
          continue;
        auto iface = dyn_cast<AutoDiffTypeInterface>(val.getType());
        if (!iface || !iface.isMutable())
          continue;
        unsigned pos = cast<BlockArgument>(gutils->getNewFromOriginal(val))
                           .getArgNumber() +
                       1;
        if (!nblk->getArgument(pos).use_empty())
          continue;
        nblk->eraseArgument(pos);
        gutils->invertedPointers.erase(val);
      }
    });
  }

  // arr[index:index+1, :, :, :] = val
  static Value setIndex(OpBuilder &builder, Value arr, Value index, Value val) {
    SmallVector<int64_t> updateShape{1};
    SmallVector<Value> startIndices{index};
    Value zero = makeI64Constant(val.getLoc(), builder, 0);
    for (auto s : cast<ShapedType>(val.getType()).getShape()) {
      startIndices.push_back(zero);
      updateShape.push_back(s);
    }

    arr = stablehlo::DynamicUpdateSliceOp::create(
        builder, arr.getLoc(), arr,
        ReshapeOpCreate(builder, val.getLoc(), val, updateShape), startIndices);

    return arr;
  }

  // Runs `build`, then marks every `stablehlo.while` it added under `scope` as
  // a checkpoint segment loop (see markCheckpointSegmentLoop).
  // LoopCheckpointing creates the scaffold's loops itself, through hooks that
  // are not told what they are building, so there is no per-loop place to mark
  // from; the loops it just created are exactly the ones that were not there
  // before. `scope` has to outlive the call -- the scaffold replaces the loop
  // being differentiated, so pass an ancestor of it, not the loop.
  template <typename BuildFn>
  static auto markScaffoldLoops(Operation *scope, BuildFn &&build) {
    DenseSet<Operation *> before;
    scope->walk([&](stablehlo::WhileOp op) { before.insert(op); });

    auto result = std::forward<BuildFn>(build)();

    if (result) {
      scope->walk([&](stablehlo::WhileOp op) {
        if (!before.contains(op))
          markCheckpointSegmentLoop(op);
      });
    }
    return result;
  }

  static stablehlo::WhileOp makeForLoop(OpBuilder &builder, Location loc,
                                        int64_t start, int64_t limit,
                                        int64_t step, ValueRange operands) {
    Value startVal = makeI64Constant(loc, builder, start);
    Value limitVal = makeI64Constant(loc, builder, limit);
    Value stepVal = makeI64Constant(loc, builder, step);
    return makeForLoop(builder, loc, startVal, limitVal, stepVal, operands);
  }

  static stablehlo::WhileOp makeForLoop(OpBuilder &builder, Location loc,
                                        int64_t start, Value limit,
                                        int64_t step, ValueRange operands) {
    Value startVal = makeI64Constant(loc, builder, start);
    Value stepVal = makeI64Constant(loc, builder, step);
    return makeForLoop(builder, loc, startVal, limit, stepVal, operands);
  }

  static stablehlo::WhileOp makeForLoop(OpBuilder &builder, Location loc,
                                        Value start, Value limit, Value step,
                                        ValueRange operands) {
    OpBuilder::InsertionGuard guard(builder);

    SmallVector<Value> operandsWithInduction{start};
    operandsWithInduction.append(operands.begin(), operands.end());

    auto types = ValueRange(operandsWithInduction).getTypes();
    auto whileOp =
        stablehlo::WhileOp::create(builder, loc, types, operandsWithInduction);

    SmallVector<Location> locs{loc};
    locs.reserve(operands.size() + 1);
    for (Value val : operands)
      locs.push_back(val.getLoc());

    Block *cond = builder.createBlock(&whileOp.getCond(), {}, types, locs);
    Value cmp = stablehlo::CompareOp::create(builder, loc, cond->getArgument(0),
                                             limit, ComparisonDirection::LT);
    stablehlo::ReturnOp::create(builder, loc, cmp);

    Block *body = builder.createBlock(&whileOp.getBody(), {}, types, locs);
    Value newVal =
        stablehlo::AddOp::create(builder, loc, body->getArgument(0), step);
    operandsWithInduction.assign(body->getArguments().begin(),
                                 body->getArguments().end());
    operandsWithInduction[0] = newVal;
    stablehlo::ReturnOp::create(builder, loc, operandsWithInduction);

    return whileOp;
  }

  // The hooks below are called from LoopCheckpointing, i.e. from a base class,
  // so they have to be reachable from outside this one.
public:
  //===--------------------------------------------------------------------===//
  // Hooks for LoopCheckpointing<AutoDiffWhileRev, stablehlo::WhileOp>.
  //
  // stablehlo.while differs from the memref dialects' loops in four ways the
  // shared checkpointing code has to be told about:
  //
  //  - it is a while, not a for, so the induction variable is a regular
  //    iteration argument (position 0, by the convention makeForLoop and
  //    WhileLoopInfo both follow) and comes back as a regular result;
  //  - its body block is handed over with its terminator already created, so
  //    body ops go *before* that terminator and the "yield" fills it in;
  //  - it counts in tensor<i64> rather than `index`;
  //  - the values it reads from above are immutable tensors, so nothing needs
  //    snapshotting for a replay and nothing may be rebound behind the
  //    caller's back.
  //===--------------------------------------------------------------------===//

  // Analyzed loop bounds. Recomputed at each use rather than threaded through:
  // computeInfo() is a local walk of the cond region and the terminator, and
  // the hooks are called a handful of times per differentiated loop.
  static WhileLoopInfo getLoopInfo(stablehlo::WhileOp op) {
    WhileLoopInfo info(op);
    (void)info.computeInfo();
    return info;
  }

  // Whether the loop is one the checkpointing scaffold can rebuild at all: a
  // canonical `for` whose induction variable is the first iteration argument.
  static bool isCanonicalForLoop(stablehlo::WhileOp op) {
    WhileLoopInfo info = getLoopInfo(op);
    return info.isValid() && info.getArgNumber() == 0;
  }

  static std::optional<int64_t>
  getConstantNumberOfIterations(stablehlo::WhileOp op) {
    WhileLoopInfo info = getLoopInfo(op);
    if (!info.isValid() || !info.isConstant())
      return std::nullopt;
    return info.getConstantNumIters();
  }

  // The shared condition, plus this dialect's own requirement that the loop be
  // a canonical counted one before anything can be read as a trip count.
  static bool needsCheckpointing(stablehlo::WhileOp op) {
    if (!checkpointingEnabled(op) || hasBinomialAttr(op))
      return false;
    if (!isCanonicalForLoop(op))
      return false;
    if (getConstantNumberOfIterations(op).has_value())
      return true;
    // A dynamic trip count would need the period stated, having no compile-time
    // N to take the square root of -- but this dialect does not take that path
    // at all (see supportsDynamicPeriodic), so the request is declined here and
    // diagnosed by warnUnsupportedCheckpointing(), which runs once.
    auto period = getCheckpointBudget(op);
    return supportsDynamicPeriodic() && period.has_value() && *period > 0;
  }

  static bool needsBinomialCheckpointing(stablehlo::WhileOp op) {
    return checkpointingEnabled(op) && hasBinomialAttr(op) &&
           isCanonicalForLoop(op);
  }

  // Periodic checkpointing was asked for on a loop that cannot have it. Warns
  // exactly where the old hand-written dispatch did.
  static void warnUnsupportedCheckpointing(stablehlo::WhileOp op) {
    if (!checkpointingEnabled(op) || hasBinomialAttr(op) ||
        !isCanonicalForLoop(op) || needsCheckpointing(op))
      return;
    op->emitWarning("requested periodic checkpointing on a loop that does not "
                    "have constant iteration bounds. this is currently not "
                    "supported");
  }

  static Value materializeLowerBound(OpBuilder &builder, Location loc,
                                     stablehlo::WhileOp op,
                                     MGradientUtilsReverse *gutils) {
    WhileLoopInfo info = getLoopInfo(op);
    return gutils->originalToNewFn.lookupOrDefault(info.getStart());
  }

  static Value materializeUpperBound(OpBuilder &builder, Location loc,
                                     stablehlo::WhileOp op,
                                     MGradientUtilsReverse *gutils) {
    WhileLoopInfo info = getLoopInfo(op);
    // getLimit() is not guaranteed to dominate the loop; a constant one is
    // rematerialized instead of referenced.
    if (info.isConstantLimit())
      return makeI64Constant(loc, builder, *info.getConstantLimit());
    return gutils->originalToNewFn.lookupOrDefault(info.getLimit());
  }

  static Value materializeStep(OpBuilder &builder, Location loc,
                               stablehlo::WhileOp op,
                               MGradientUtilsReverse *gutils) {
    WhileLoopInfo info = getLoopInfo(op);
    return info.getStep(builder, gutils->originalToNewFn);
  }

  // WhileLoopInfo already knows how to express the trip count, including the
  // cases where the limit has to be recomputed rather than referenced.
  static Value getNumIterationsValue(OpBuilder &builder, Location loc,
                                     stablehlo::WhileOp op,
                                     MGradientUtilsReverse *gutils) {
    WhileLoopInfo info = getLoopInfo(op);
    return gutils->originalToNewFn.lookupOrDefault(
        info.getNumIters(builder, gutils->originalToNewFn));
  }

  static int64_t getConstantStart(stablehlo::WhileOp op) {
    return *getLoopInfo(op).getConstantStart();
  }

  static int64_t getConstantStep(stablehlo::WhileOp op) {
    return *getLoopInfo(op).getConstantStep();
  }

  // Nothing to reject up front: a loop whose bounds the scaffold cannot
  // reproduce never reaches here, since needsCheckpointing() requires
  // isCanonicalForLoop().
  static LogicalResult requireSingleResultBounds(stablehlo::WhileOp) {
    return success();
  }

  static void cloneOp(OpBuilder &builder, Operation &op, IRMapping &mapping) {
    // Region::cloneInto reuses an existing mapping entry for a block argument
    // instead of materializing a fresh one, so a leftover entry from an earlier
    // clone of the same body would wire the copy back to that other one.
    forgetNestedBlockArgs(&op, mapping);
    builder.clone(op, mapping);
  }

  static ValueRange getInits(stablehlo::WhileOp op) {
    return op->getOperands().drop_front(1);
  }

  static Value getInductionVar(stablehlo::WhileOp op) {
    return op.getBody().front().getArgument(0);
  }

  static Block *getBodyBlock(stablehlo::WhileOp op) {
    return &op.getBody().front();
  }

  static size_t getNumRegionIterArgs(stablehlo::WhileOp op) {
    return op.getBody().front().getNumArguments() - 1;
  }

  static OperandRange getCarriedTerminatorOperands(Operation *term) {
    return term->getOperands().drop_front(1);
  }

  static ResultRange getCarriedResults(Operation *loop) {
    return loop->getResults().drop_front(1);
  }

  // The terminator, if this block already has one. Not Block::getTerminator(),
  // which is only valid once the block is complete -- the scaffold builds some
  // of its blocks terminator-last, and on an empty block that accessor reads
  // off the end of the operation list.
  static Operation *findTerminator(Block *block) {
    if (block->empty())
      return nullptr;
    Operation *last = &block->back();
    return last->hasTrait<OpTrait::IsTerminator>() ? last : nullptr;
  }

  static void setInsertionPointToBodyEnd(OpBuilder &builder, Block *block) {
    if (Operation *term = findTerminator(block))
      builder.setInsertionPoint(term);
    else
      builder.setInsertionPointToEnd(block);
  }

  // makeForLoop has already created the terminator, along with the induction
  // variable's increment feeding its first operand: fill in the carried values
  // and move that increment down next to it, so it reads after the body it
  // belongs to instead of ahead of it.
  static void createScaffoldYield(OpBuilder &builder, Location loc,
                                  ValueRange operands) {
    Operation *term = findTerminator(builder.getInsertionBlock());
    assert(term && "scaffold loop was built without its terminator");
    if (Operation *ivUpdate = term->getOperand(0).getDefiningOp())
      if (ivUpdate->getBlock() == term->getBlock())
        ivUpdate->moveBefore(term);
    term->setOperands(1, operands.size(), operands);
  }

  // The scaffold counts segments (or checkpoints), so its own induction
  // variable is not the original loop's: that one ended at the limit, which is
  // what every use of the original's first result expects to see.
  static SmallVector<Value> getPrimalResults(OpBuilder &builder, Location loc,
                                             stablehlo::WhileOp op,
                                             ValueRange state,
                                             MGradientUtilsReverse *gutils) {
    SmallVector<Value> results{materializeUpperBound(builder, loc, op, gutils)};
    results.append(state.begin(), state.end());
    return results;
  }

  //---- checkpoint storage: tensors, so every write yields a new value ----

  static bool storesAreLoopCarried() { return true; }

  static Value createStore(OpBuilder &b, Location loc, int64_t budget,
                           Type valTy) {
    auto shaped = cast<ShapedType>(valTy);
    SmallVector<int64_t> shape{budget};
    shape.append(shaped.getShape().begin(), shaped.getShape().end());
    return makeZero(b, loc, shaped.clone(shape));
  }

  static Value storeSlot(OpBuilder &b, Location loc, Value store, Value slot,
                         Value val) {
    return setIndex(b, store, slot, val);
  }

  static Value loadSlot(OpBuilder &b, Location loc, Value store, Value slot,
                        Type valTy) {
    auto storeTy = cast<ShapedType>(store.getType());
    SmallVector<int64_t> sliceSizes(storeTy.getShape().begin(),
                                    storeTy.getShape().end());
    sliceSizes[0] = 1;

    SmallVector<Value> startIndices{slot};
    Value zero = makeI64Constant(loc, b, 0);
    for (int64_t i = 1, e = storeTy.getRank(); i < e; ++i)
      startIndices.push_back(zero);

    Value slice = stablehlo::DynamicSliceOp::create(b, loc, store, startIndices,
                                                    sliceSizes);
    return ReshapeOpCreate(b, loc, slice, cast<ShapedType>(valTy).getShape());
  }

  // Nothing to release: a tensor is a value, not an allocation.
  static void destroyStore(OpBuilder &b, Location loc, Value store) {}

  //---- scaffold loops ----

  static ScaffoldLoop createScaffoldForLoop(OpBuilder &b, Location loc,
                                            Value lb, Value ub, Value step,
                                            ValueRange inits) {
    auto loop = makeForLoop(b, loc, lb, ub, step, inits);
    return {loop, &loop.getBody().front(), /*firstCarriedArg=*/1,
            /*firstCarriedResult=*/1};
  }

  static ScaffoldLoop createScaffoldWhileLoop(
      OpBuilder &b, Location loc, ValueRange inits,
      llvm::function_ref<Value(OpBuilder &, Location, ValueRange)> cond) {
    OpBuilder::InsertionGuard guard(b);
    auto types = ValueRange(inits).getTypes();
    SmallVector<Location> locs = llvm::map_to_vector(
        inits, [](Value operand) { return operand.getLoc(); });

    auto loop = stablehlo::WhileOp::create(b, loc, types, inits);
    Block *condBlock = b.createBlock(&loop.getCond(), {}, types, locs);
    b.setInsertionPointToEnd(condBlock);
    stablehlo::ReturnOp::create(b, loc,
                                cond(b, loc, condBlock->getArguments()));
    b.createBlock(&loop.getBody(), {}, types, locs);
    return {loop, &loop.getBody().front(), 0, 0};
  }

  // A counted loop's terminator was created up front by makeForLoop, along
  // with the induction variable's increment; a while's body is still empty.
  static void finalizeScaffoldLoop(OpBuilder &b, Location loc,
                                   const ScaffoldLoop &loop,
                                   ValueRange yields) {
    if (loop.firstCarriedResult == 0) {
      stablehlo::ReturnOp::create(b, loc, yields);
      return;
    }
    createScaffoldYield(b, loc, yields);
  }

  static Value emitCmpLT(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::CompareOp::create(b, loc, l, r,
                                        stablehlo::ComparisonDirection::LT);
  }

  static Value emitCmpEQ(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::CompareOp::create(b, loc, l, r,
                                        stablehlo::ComparisonDirection::EQ);
  }

  static Value emitSelect(OpBuilder &b, Location loc, Value c, Value t,
                          Value f) {
    return stablehlo::SelectOp::create(b, loc, c, t, f);
  }

  // One step of the original body is differentiated per iteration of the
  // reverse loop, and every value it defines is local to that iteration, so
  // each of their gradient slots starts at zero. Doing it here rather than
  // leaving it to the mincut machinery is what keeps
  // remove-unnecessary-enzyme-ops from having to prove it.
  static void primeStepGradients(OpBuilder &builder,
                                 MGradientUtilsReverse *gutils, Block *origBody,
                                 Block *revOuterBody,
                                 ArrayRef<bool> operandsActive) {
    auto isMutable = [](Value val) {
      return cast<AutoDiffTypeInterface>(val.getType()).isMutable();
    };

    for (auto arg : origBody->getArguments())
      if (!gutils->isConstantValue(arg) && !isMutable(arg))
        gutils->zeroDiffe(arg, builder);

    for (auto &it : origBody->getOperations())
      for (auto res : it.getResults())
        if (!gutils->isConstantValue(res) && !isMutable(res))
          gutils->zeroDiffe(res, builder);
  }

  // The outside refs are immutable tensors popped from caches, private to the
  // replay: an op visited after the loop must still see the caller's value.
  static bool publishesCopiedSeeds() { return false; }

  static void primeSegmentGradients(OpBuilder &builder,
                                    MGradientUtilsReverse *gutils,
                                    Block *origBody, Block *revLoopBody,
                                    ArrayRef<bool> operandsActive) {
    builder.setInsertionPointToStart(revLoopBody);
    localizeGradients(builder, gutils, origBody);
  }

  // A cache a body op's reverse rule asks for while the segment is being
  // replayed has to be initialized outside the replay loop, not in the
  // enclosing function: the reverse pass runs one segment per outer iteration.
  static CacheCreator makeSegmentCacheCreator(MGradientUtilsReverse *gutils,
                                              Operation *anchor) {
    OpBuilder cacheBuilder(anchor);
    Location loc = anchor->getLoc();
    return [cacheBuilder, loc](Type t) mutable {
      Value cache = enzyme::InitOp::create(cacheBuilder, loc, t);
      return std::make_pair(cache, cache);
    };
  }

  //---- index-like arithmetic: stablehlo counts in tensor<i64> ----

  static Type getIndexLikeType(OpBuilder &builder) {
    return RankedTensorType::get({}, builder.getI64Type());
  }

  static Value emitConst(OpBuilder &b, Location loc, int64_t v) {
    return makeI64Constant(loc, b, v);
  }

  static Value emitAdd(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::AddOp::create(b, loc, l, r);
  }

  static Value emitSub(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::SubtractOp::create(b, loc, l, r);
  }

  static Value emitMul(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::MulOp::create(b, loc, l, r);
  }

  static Value emitDivU(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::DivOp::create(b, loc, l, r);
  }

  static Value emitMin(OpBuilder &b, Location loc, Value l, Value r) {
    return stablehlo::MinOp::create(b, loc, l, r);
  }

  static Value castToType(OpBuilder &builder, Location loc, Value v,
                          Type targetType) {
    if (v.getType() == targetType)
      return v;
    return stablehlo::ConvertOp::create(builder, loc, targetType, v);
  }

  //---- periodic scaffold ----

  // A dynamic trip count falls back to the plain reverse path, as it does for
  // affine.for. Budgeting the segment count keeps the checkpoint buffers
  // statically shaped, but it moves the runtime quantity into the segment
  // length -- ceil(numIters / nOuter), which has no compile-time upper bound --
  // and the per-segment replay tape is sized by that. A dynamically shaped
  // tensor is not something XLA can translate, so what this path would emit
  // does not compile; the plain path caches the same values against the trip
  // count itself, which bounds analysis can often still pin down.
  static bool supportsDynamicPeriodic() { return false; }

  // Both outer loops count segments, one forward and one back: one iteration
  // per checkpoint, so the trip count is the stated period.
  static stablehlo::WhileOp
  createForwardOuterLoop(OpBuilder &builder, Location loc,
                         const PeriodicSchedule &sched, ValueRange inits) {
    return makeForLoop(builder, loc, 0, sched.numSegments(), 1, inits);
  }

  static stablehlo::WhileOp
  createReverseOuterLoop(OpBuilder &builder, Location loc,
                         const PeriodicSchedule &sched, ValueRange inits) {
    return createForwardOuterLoop(builder, loc, sched, inits);
  }

  // {segment base, segment length}. The base is what the replayed induction
  // variable is measured from, and is computed here rather than in
  // computeForwardSegmentIV so that it is emitted once, before the segment
  // loop, and shared by both.
  static SmallVector<Value>
  computeForwardSegmentHint(OpBuilder &builder, Location loc, Value outerIV,
                            const PeriodicSchedule &sched) {
    Value base = stablehlo::MulOp::create(builder, loc, outerIV, sched.nInnerV);
    return {base, computeSegmentLength(builder, loc, base, sched)};
  }

  // min(nInner, numIters - base), except where the trip count is a whole
  // multiple of nInner and every segment is provably full: a static length is
  // what lets the tensors downstream of it keep a static shape.
  //
  // Not the shared segmentLength(): a `select` against the trailing segment
  // would compute the same thing, but the bound annotated below is what lets
  // the cache buffers downstream keep a static shape, and it is read off a min.
  static Value computeSegmentLength(OpBuilder &builder, Location loc,
                                    Value base, const PeriodicSchedule &sched) {
    assert(!sched.isDynamic() && "see supportsDynamicPeriodic");
    if (!sched.hasTrailing())
      return sched.nInnerV;

    Value numIters = makeI64Constant(
        loc, builder, sched.nInner * sched.nOuter + sched.trailingIters);
    Value remaining =
        stablehlo::SubtractOp::create(builder, loc, numIters, base);
    Value length =
        stablehlo::MinOp::create(builder, loc, sched.nInnerV, remaining);
    // Annotate the upper bound on the runtime min so that downstream passes
    // (cache buffer sizing in the reverse-mode while rewrite) can still pick a
    // static shape instead of falling back to a dynamic one. Read by
    // enzyme::getBoundsFromIR.
    auto i64Ty = builder.getI64Type();
    auto resultBounds =
        builder.getArrayAttr({builder.getIntegerAttr(i64Ty, 1),
                              builder.getIntegerAttr(i64Ty, sched.nInner)});
    length.getDefiningOp()->setAttr("enzymexla.bounds",
                                    builder.getArrayAttr({resultBounds}));
    return length;
  }

  static stablehlo::WhileOp
  createForwardSegmentLoop(OpBuilder &builder, Location loc, Value outerIV,
                           ArrayRef<Value> fwdHint,
                           const PeriodicSchedule &sched, ValueRange inits) {
    return makeForLoop(builder, loc, 0, fwdHint[1], 1, inits);
  }

  static Value computeForwardSegmentIV(OpBuilder &builder, Location loc,
                                       stablehlo::WhileOp op, Value outerIV,
                                       Value localIV,
                                       const PeriodicSchedule &sched,
                                       ArrayRef<Value> fwdHint) {
    return computeIVFromStep(
        builder, loc, op,
        stablehlo::AddOp::create(builder, loc, localIV, fwdHint[0]), sched);
  }

  // {segment base, segment length}, for the segment being replayed -- counted
  // from the end, so segment numSegments()-1 comes first.
  static SmallVector<Value>
  computeReverseSegmentHint(OpBuilder &builder, Location loc, Value outerIV,
                            const PeriodicSchedule &sched) {
    Value last = makeI64Constant(loc, builder, sched.numSegments() - 1);
    Value segment = stablehlo::SubtractOp::create(builder, loc, last, outerIV);
    Value base = stablehlo::MulOp::create(builder, loc, sched.nInnerV, segment);
    return {base, computeSegmentLength(builder, loc, base, sched)};
  }

  static stablehlo::WhileOp
  createReverseSegmentLoop(OpBuilder &builder, Location loc, Value outerIV,
                           ArrayRef<Value> revHint,
                           const PeriodicSchedule &sched, ValueRange inits) {
    return makeForLoop(builder, loc, 0, revHint[1], 1, inits);
  }

  static Value computeReverseSegmentIV(OpBuilder &builder, Location loc,
                                       stablehlo::WhileOp op, Value outerIV,
                                       Value localIV,
                                       const PeriodicSchedule &sched,
                                       ArrayRef<Value> revHint) {
    return computeIVFromStep(
        builder, loc, op,
        stablehlo::AddOp::create(builder, loc, revHint[0], localIV), sched);
  }

  // start + step * step_index, the original loop's induction variable at a
  // given (0-based) iteration of it.
  //
  // The identity terms are skipped rather than emitted and left for a folder:
  // stablehlo's canonicalizer does not fold a multiply by one, and the
  // overwhelmingly common loop -- start 0, step 1 -- would otherwise carry two
  // dead ops through every replayed body.
  static Value computeIVFromStep(OpBuilder &builder, Location loc,
                                 stablehlo::WhileOp op, Value stepIndex,
                                 const PeriodicSchedule &sched) {
    assert(!sched.isDynamic() && "see supportsDynamicPeriodic");
    int64_t start = getConstantStart(op), step = getConstantStep(op);
    Value scaled =
        step == 1
            ? stepIndex
            : stablehlo::MulOp::create(
                  builder, loc, makeI64Constant(loc, builder, step), stepIndex);
    if (start == 0)
      return scaled;
    return stablehlo::AddOp::create(
        builder, loc, makeI64Constant(loc, builder, start), scaled);
  }

  static stablehlo::WhileOp
  createLoopWithSameBounds(OpBuilder &builder, Location loc,
                           stablehlo::WhileOp templateLoop, ValueRange inits) {
    // The template is one of our own scaffold loops, so its trip count is the
    // limit its condition compares against.
    auto cmp = cast<stablehlo::CompareOp>(
        cast<stablehlo::ReturnOp>(
            templateLoop.getCond().front().getTerminator())
            ->getOperand(0)
            .getDefiningOp());
    Value zero = makeI64Constant(loc, builder, 0);
    Value one = makeI64Constant(loc, builder, 1);
    return makeForLoop(builder, loc, zero, cmp.getOperand(1), one, inits);
  }

private:
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto whileOp = cast<WhileOp>(orig);
    // While op has the same number of results and operands.
    // if the while is not executed (i.e. the condition is false on the first
    // evaluation), then the arguments are returned. This means that we need to
    // pass differentials for all non-constant results or non-constants
    // operands.
    SmallVector<bool> operandsActive(orig->getNumOperands(), false);
    for (int i = 0; i < operandsActive.size(); ++i) {
      operandsActive[i] =
          !gutils->isConstantValue(orig->getOperand(i)) ||
          !gutils->isConstantValue(whileOp.getCond().front().getArgument(i)) ||
          !gutils->isConstantValue(whileOp.getBody().front().getArgument(i)) ||
          !gutils->isConstantValue(orig->getResult(i));
    }

    // Online_r2 checkpointing (non-canonical while loops).  Dispatched
    // before periodic/binomial because online does not require a canonical
    // for-loop or an induction variable at position 0.
    if (mlir::enzyme::online::whileNeedsOnlineCheckpointing(whileOp)) {
      auto budget = mlir::enzyme::online::whileGetCheckpointBudget(whileOp);
      if (budget) {
        // Online checkpointing treats ALL operands as carried (no IV).
        SmallVector<Value> incomingGradients;
        for (auto &&[active, res] :
             llvm::zip_equal(operandsActive, orig->getResults())) {
          if (active) {
            incomingGradients.push_back(gutils->diffe(res, builder));
            if (!gutils->isConstantValue(res))
              gutils->zeroDiffe(res, builder);
          }
        }

        Operation *scope = builder.getInsertionBlock()->getParentOp();
        if (auto r =
                markScaffoldLoops(scope, [&]() -> std::optional<LogicalResult> {
                  return reverseOnlineV2(whileOp, *budget, builder, gutils,
                                         caches, operandsActive,
                                         incomingGradients);
                }))
          return *r;
      }
    }

    // Checkpointing cached a layout of its own (see
    // LoopCheckpointing::cachePeriodic / cacheBinomial), so it has to be
    // dispatched before any of `caches` is read as a trip count below.
    if (needsCheckpointing(whileOp) || needsBinomialCheckpointing(whileOp)) {
      // The shared code indexes iteration arguments without the induction
      // variable, which -- being an integer counter -- is never active.
      assert(!operandsActive[0] &&
             "the induction variable of a checkpointed loop cannot be active");
      ArrayRef<bool> carriedActive =
          ArrayRef<bool>(operandsActive).drop_front();

      SmallVector<Value> incomingGradients;
      for (auto &&[active, res] :
           llvm::zip_equal(carriedActive, orig->getResults().drop_front())) {
        if (active) {
          incomingGradients.push_back(gutils->diffe(res, builder));
          if (!gutils->isConstantValue(res))
            gutils->zeroDiffe(res, builder);
        }
      }

      Operation *scope = builder.getInsertionBlock()->getParentOp();
      if (auto r = markScaffoldLoops(scope, [&] {
            return tryCreateReverseModeAdjoint(whileOp, orig, builder, gutils,
                                               caches, carriedActive,
                                               incomingGradients);
          }))
        return *r;
    }

    auto revInfo = getReverseMode(orig);

    // The reverse of the while loop is a for loop where the number
    // of iterations is either known or cached from the augmented primal.
    Value numIters;
    if (revInfo.mode == CONSTANT) {
      auto iterType = orig->getOperand(0).getType();
      numIters = stablehlo::ConstantOp::create(
          builder, orig->getLoc(), iterType,
          cast<ElementsAttr>(
              makeAttr(iterType, revInfo.info.getConstantNumIters())));
    } else
      numIters = gutils->popCache(caches[0], builder);

    auto unrankedTensorType = RankedTensorType::get({}, builder.getI64Type());
    auto iterVarOp = ConstantOp::create(
        builder, orig->getLoc(), unrankedTensorType,
        SplatElementsAttr::get(
            unrankedTensorType,
            ArrayRef<Attribute>(IntegerAttr::get(builder.getI64Type(), 0))));
    auto iterVar = iterVarOp.getResult();

    SmallVector<Value> operands;
    operands.reserve(orig->getNumResults() + 1);
    operands.push_back(iterVar);

    for (auto [active, res] : llvm::zip(operandsActive, orig->getResults())) {
      if (active) {
        operands.push_back(gutils->diffe(res, builder));
        if (!gutils->isConstantValue(res))
          gutils->zeroDiffe(res, builder);
      }
    }

    auto revWhile = WhileOp::create(builder, orig->getLoc(),
                                    ValueRange(operands).getTypes(), operands);
    auto &condReg = revWhile.getCond();
    auto &bodyReg = revWhile.getBody();

    auto cond = new Block();
    auto body = new Block();

    condReg.push_back(cond);
    bodyReg.push_back(body);

    {
      for (auto operand : operands) {
        cond->addArgument(operand.getType(), orig->getLoc());
      }
      auto condIterVar = cond->getArgument(0);

      OpBuilder condBuilder(cond, cond->end());

      auto condIterVarElemType =
          cast<RankedTensorType>(condIterVar.getType()).getElementType();
      auto numItersElemType =
          cast<RankedTensorType>(numIters.getType()).getElementType();
      if (numItersElemType != condIterVarElemType) {
        builder.setInsertionPointAfter(iterVarOp);
        DenseIntElementsAttr numAttr;
        if (matchPattern(numIters, m_Constant(&numAttr))) {
          numIters = ConstantOp::create(
              builder, orig->getLoc(), condIterVar.getType(),
              cast<ElementsAttr>(makeAttr(condIterVar.getType(),
                                          (*numAttr.begin()).getSExtValue())));
        } else {
          numIters = ConvertOp::create(builder, orig->getLoc(), numIters,
                                       condIterVarElemType);
        }
        builder.setInsertionPointAfter(revWhile);
      }

      ReturnOp::create(
          condBuilder, orig->getLoc(),
          ValueRange(CompareOp::create(condBuilder, orig->getLoc(), condIterVar,
                                       numIters, ComparisonDirection::LT)
                         .getResult()));
    }

    bool valid = true;
    {
      for (auto operand : operands) {
        body->addArgument(operand.getType(), orig->getLoc());
      }
      OpBuilder bodyBuilder(body, body->end());
      auto one = ConstantOp::create(
          bodyBuilder, orig->getLoc(), unrankedTensorType,
          SplatElementsAttr::get(unrankedTensorType,
                                 ArrayRef<Attribute>(IntegerAttr::get(
                                     bodyBuilder.getI64Type(), 1))));
      Value bodyIterVar =
          AddOp::create(bodyBuilder, orig->getLoc(), body->getArgument(0), one);

      Block *oBB = &orig->getRegion(1).front();
      auto term = oBB->getTerminator();

      // All values defined in the body should have no use outside this block
      // therefore we can set their diffe to zero upon entering the reverse
      // block to simplify the work of the remove-unnecessary-enzyme-ops pass.
      for (auto operand : oBB->getArguments()) {
        if (!gutils->isConstantValue(operand)) {
          gutils->zeroDiffe(operand, bodyBuilder);
        }
      }

      for (auto &it : oBB->getOperations()) {
        for (auto res : it.getResults()) {
          if (!gutils->isConstantValue(res)) {
            auto iface = cast<AutoDiffTypeInterface>(res.getType());
            if (iface.isMutable())
              continue;
            gutils->zeroDiffe(res, bodyBuilder);
          }
        }
      }

      int revIdx = 1;
      for (auto &&[active, operand] :
           llvm::zip(operandsActive, term->getOperands())) {
        if (active) {
          if (!gutils->isConstantValue(operand))
            gutils->addToDiffe(operand, body->getArgument(revIdx), bodyBuilder);
          revIdx++;
        }
      }

      auto first = oBB->rbegin();
      first++; // skip terminator

      auto last = oBB->rend();

      for (auto it = first; it != last; ++it) {
        Operation *op = &*it;
        valid &= gutils->Logic.visitChild(op, bodyBuilder, gutils).succeeded();
      }

      SmallVector<Value> newResults;
      newResults.reserve(operands.size());
      newResults.push_back(bodyIterVar);

      for (auto &&[active, arg] :
           llvm::zip(operandsActive, oBB->getArguments())) {
        if (active) {
          newResults.push_back(gutils->diffe(arg, bodyBuilder));
          if (!gutils->isConstantValue(arg))
            gutils->zeroDiffe(arg, bodyBuilder);
        }
      }

      ReturnOp::create(bodyBuilder, orig->getLoc(), newResults);
    }

    int revIdx = 1;
    for (auto &&[active, arg] :
         llvm::zip(operandsActive, orig->getOperands())) {
      if (active) {
        if (!gutils->isConstantValue(arg))
          gutils->addToDiffe(arg, revWhile->getResult(revIdx), builder);
        revIdx++;
      }
    }

    return success(valid);
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    // The primal is augmented to store the number of iterations
    auto newWhile = cast<WhileOp>(gutils->getNewFromOriginal(orig));
    OpBuilder revBuilder(newWhile);

    Type elementType = loopConditionVariableElementType(newWhile, revBuilder);

    Value numIters;

    // Online_r2 checkpointing (non-canonical while loops with unknown
    // trip count).  Dispatched FIRST because online does NOT require
    // isCanonicalForLoop() or isValid() — it handles arbitrary while
    // conditions including data-dependent convergence criteria.
    {
      auto whileOp = cast<stablehlo::WhileOp>(orig);
      if (mlir::enzyme::online::whileNeedsOnlineCheckpointing(whileOp)) {
        auto budget = mlir::enzyme::online::whileGetCheckpointBudget(whileOp);
        if (budget) {
          dropNestedShadowArgs(orig, gutils);
          Operation *scope = newWhile->getParentOp();
          if (auto caches = markScaffoldLoops(
                  scope, [&]() -> std::optional<SmallVector<Value>> {
                    return mlir::enzyme::online::cacheWhileOnlineStablehloV2(
                        whileOp, *budget, gutils);
                  }))
            return *caches;
        }
      }
    }

    WhileLoopInfo info(cast<WhileOp>(orig));
    if (info.computeInfo().succeeded()) {
      // no need to cache number of iterations if it is a known constant.
      if (info.isValid()) {

        // for any value that is a reference from the outside we can hoist the
        // push/pop from outside the outer really.

        // Checkpointing rewrites the primal into a scaffold of its own and
        // caches the snapshots it takes; the layout it returns is the one
        // LoopCheckpointing's reverse expects to pop.
        auto whileOp = cast<stablehlo::WhileOp>(orig);
        warnUnsupportedCheckpointing(whileOp);

        if (needsCheckpointing(whileOp) ||
            needsBinomialCheckpointing(whileOp)) {
          dropNestedShadowArgs(orig, gutils);
          Operation *scope = newWhile->getParentOp();
          if (auto caches = markScaffoldLoops(
                  scope, [&] { return tryCacheValues(whileOp, orig, gutils); }))
            return *caches;
        }

        if (info.isConstant()) {
          // CONSTANT mode: bounds are all compile-time constants, no caching
          // needed.
          return {};
        }
        // Non-constant, non-binomial: fall through to numIters caching below.
      }

      numIters = gutils->originalToNewFn.lookupOrDefault(
          info.getNumIters(revBuilder, gutils->originalToNewFn));
    }

    if (!numIters) {
      auto cond = &newWhile.getCond().front();
      auto body = &newWhile.getBody().front();

      auto unrankedTensorType = RankedTensorType::get({}, elementType);
      auto numItersInit =
          ConstantOp::create(
              revBuilder, orig->getLoc(), unrankedTensorType,
              SplatElementsAttr::get(
                  unrankedTensorType,
                  ArrayRef<Attribute>(IntegerAttr::get(elementType, 0))))
              .getResult();

      newWhile->insertOperands(newWhile->getNumOperands(),
                               ValueRange(numItersInit));
      cond->addArgument(numItersInit.getType(), orig->getLoc());
      Value numItersInBlock =
          body->addArgument(numItersInit.getType(), orig->getLoc());

      OpBuilder inBodyBuilder(body, body->begin());
      auto one = ConstantOp::create(
          inBodyBuilder, orig->getLoc(), unrankedTensorType,
          SplatElementsAttr::get(
              unrankedTensorType,
              ArrayRef<Attribute>(IntegerAttr::get(elementType, 1))));
      numItersInBlock = AddOp::create(inBodyBuilder, orig->getLoc(),
                                      numItersInBlock, one.getResult());
      auto term = body->getTerminator();
      term->insertOperands(term->getNumOperands(), ValueRange(numItersInBlock));

      SmallVector<Type> resultTypes(newWhile->getResultTypes().begin(),
                                    newWhile->getResultTypes().end());
      resultTypes.push_back(numItersInit.getType());

      auto newnewWhile = WhileOp::create(revBuilder, orig->getLoc(),
                                         resultTypes, newWhile->getOperands());
      newnewWhile.getCond().takeBody(newWhile.getCond());
      newnewWhile.getBody().takeBody(newWhile.getBody());

      SmallVector<Value> newResults(newnewWhile->getResults().begin(),
                                    --newnewWhile->getResults().end());

      gutils->replaceOrigOpWith(orig, newResults);
      gutils->erase(newWhile);
      gutils->originalToNewFn.map(orig, newnewWhile.getOperation());

      Value inductionOut =
          newnewWhile->getResult(newnewWhile->getNumResults() - 1);
      numIters = inductionOut;
      newWhile = newnewWhile;
    }

    revBuilder.setInsertionPointAfter(newWhile);
    Value numItersCache = gutils->initAndPushCache(numIters, revBuilder);

    return {numItersCache};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }

private:
  Type loopConditionVariableElementType(WhileOp whileOp,
                                        OpBuilder &builder) const {
    auto *condBlock = &whileOp.getCond().front();

    auto condReturnOp =
        llvm::dyn_cast<stablehlo::ReturnOp>(condBlock->getTerminator());
    if (!condReturnOp || condReturnOp->getNumOperands() == 0)
      return builder.getI64Type();

    auto condVal = condReturnOp->getOperand(0);
    auto *defOp = condVal.getDefiningOp();

    auto cond = llvm::dyn_cast_or_null<stablehlo::CompareOp>(defOp);
    if (!cond)
      return builder.getI64Type();

    auto lhsType = cast<RankedTensorType>(cond.getOperand(0).getType());
    if (!lhsType)
      return builder.getI64Type();

    return lhsType.getElementType();
  }

  // ─── Online_r2 reverse (pure StableHLO) ─────────────────────────────────
  // Uses the same Revolve reconstruction as binomial, but operates on the
  // tensor-stacked checkpoint layout from cacheWhileOnlineStablehloV2.
  static LogicalResult reverseOnlineV2(stablehlo::WhileOp whileOp,
                                       int64_t budget, OpBuilder &builder,
                                       MGradientUtilsReverse *gutils,
                                       SmallVector<Value> caches,
                                       ArrayRef<bool> operandsActive,
                                       ArrayRef<Value> incomingGradients) {

    using namespace mlir::enzyme::online;
    Location loc = whileOp.getLoc();
    size_t numCarried = whileOp.getNumOperands();
    auto i64ty0 = RankedTensorType::get({}, builder.getI64Type());

    // Pop caches (layout from cacheWhileOnlineStablehloV2):
    //   [0..N-1] = stacked checkpoint tensors
    //   [N]      = checkpoint index buffer  tensor<budget+1 × i64>
    //   [N+1]    = numFwd                   tensor<i64>
    SmallVector<Value> ckptTensors;
    for (size_t i = 0; i < numCarried; ++i)
      ckptTensors.push_back(gutils->popCache(caches[i], builder));
    Value ckptIdxTensor = gutils->popCache(caches[numCarried], builder);
    Value numItersV = gutils->popCache(caches[numCarried + 1], builder);

    Value zero = shC(builder, loc, 0);
    Value one = shC(builder, loc, 1);
    Value negOne = shC(builder, loc, -1);
    Value totalBudget = shC(builder, loc, budget);

    SmallVector<RankedTensorType> primalCarriedTys;
    for (auto ty : whileOp.getOperandTypes())
      primalCarriedTys.push_back(cast<RankedTensorType>(ty));

    // Outer reverse for-loop over numIters steps.
    SmallVector<Value> outerInit(incomingGradients.begin(),
                                 incomingGradients.end());
    outerInit.append(ckptTensors.begin(), ckptTensors.end());
    outerInit.push_back(ckptIdxTensor);

    auto outerLoop = makeForLoop(builder, loc, zero, numItersV, one, outerInit);
    outerLoop->setAttr("enzymexla.checkpoint_segment",
                       mlir::UnitAttr::get(builder.getContext()));

    bool valid = true;
    {
      Block *outerBody = &outerLoop.getBody().front();
      OpBuilder::InsertionGuard outerGuard(builder);
      // Insert before the existing terminator (makeForLoop creates one).
      builder.setInsertionPoint(outerBody->getTerminator());

      Value ivO = outerBody->getArgument(0);                  // induction var
      auto allArgs = outerBody->getArguments().drop_front(1); // carried
      size_t numGrads = incomingGradients.size();
      auto adjArgs = allArgs.slice(0, numGrads);
      auto liveCkpt = allArgs.slice(numGrads, numCarried);
      Value liveIdxBuf = allArgs[numGrads + numCarried];

      Value currentRevStep = shSub(builder, loc, numItersV, ivO);
      Value targetStep = shSub(builder, loc, currentRevStep, one);

      // Scan: find slot with highest stored step ≤ targetStep.
      auto scanLoop = shWhile(
          builder, loc, SmallVector<Value>{zero, zero, negOne},
          [&](OpBuilder &b, Location l, ValueRange args) -> Value {
            return shCmpLT(b, l, args[0], totalBudget);
          },
          [&](OpBuilder &b, Location l, ValueRange args) -> SmallVector<Value> {
            Value slot = args[0], bestCapo = args[1], bestStep = args[2];
            Value stepAtSlot = shLoad(b, l, liveIdxBuf, slot);
            Value withinTarget = shCmpLE(b, l, stepAtSlot, targetStep);
            Value isBetter = shCmpLT(b, l, bestStep, stepAtSlot);
            Value update = shAnd(b, l, withinTarget, isBetter);
            Value newBestCapo = shSel(b, l, update, slot, bestCapo);
            Value newBestStep = shSel(b, l, update, stepAtSlot, bestStep);
            return {shAdd(b, l, slot, one), newBestCapo, newBestStep};
          });
      Value capo = scanLoop->getResult(1);

      // Load checkpoint state at capo.
      SmallVector<Value> ckptState;
      for (size_t i = 0; i < numCarried; ++i)
        ckptState.push_back(
            stackedLoad(builder, loc, liveCkpt[i], capo, primalCarriedTys[i]));
      Value ckptStep = shLoad(builder, loc, liveIdxBuf, capo);

      // Inner Revolve reconstruction while loop.
      // Carry: (pos, acapo, primalState..., ckptTensors..., ckptIdxBuf)
      SmallVector<Value> whileInitInner;
      whileInitInner.push_back(ckptStep); // pos
      whileInitInner.push_back(capo);     // acapo
      whileInitInner.append(ckptState.begin(), ckptState.end());
      whileInitInner.append(liveCkpt.begin(), liveCkpt.end());
      whileInitInner.push_back(liveIdxBuf);

      auto revWhile = shWhile(
          builder, loc, whileInitInner,
          [&](OpBuilder &b, Location l, ValueRange args) -> Value {
            Value posPlus1 = shAdd(b, l, args[0], shC(b, l, 1));
            return shCmpLT(b, l, posPlus1, currentRevStep);
          },
          [&](OpBuilder &b, Location l, ValueRange args) -> SmallVector<Value> {
            Value pos = args[0];
            Value acapo = args[1];
            auto astate = args.slice(2, numCarried);
            auto wCkpt = args.slice(2 + numCarried, numCarried);
            Value wIdxBuf = args[2 + numCarried + numCarried];

            Value remaining = shSub(b, l, currentRevStep, pos);
            Value budgetRem = shSub(b, l, totalBudget, acapo);
            budgetRem = shMin(b, l, budgetRem, remaining);
            Value split = enzyme::BinomialProgressOp::create(
                b, l, i64ty0, remaining, budgetRem);

            // Store current state at acapo.
            SmallVector<Value> updCkpt(wCkpt.begin(), wCkpt.end());
            for (size_t i = 0; i < numCarried; ++i)
              updCkpt[i] = stackedStore(b, l, updCkpt[i], acapo, astate[i]);
            Value updIdxBuf = shStore(b, l, wIdxBuf, acapo, pos);

            // Remat from pos to rematUB.
            Value posPlusSplit = shAdd(b, l, pos, split);
            Value isLast = shCmpEQ(b, l, posPlusSplit, currentRevStep);
            Value rematUB =
                shSel(b, l, isLast, shSub(b, l, posPlusSplit, shC(b, l, 1)),
                      posPlusSplit);

            // Inner remat for-loop via shWhile.
            SmallVector<Value> rematInit = {pos};
            rematInit.append(astate.begin(), astate.end());
            auto rematLoop = shWhile(
                b, l, rematInit,
                [&](OpBuilder &b2, Location l2, ValueRange ra) -> Value {
                  return shCmpLT(b2, l2, ra[0], rematUB);
                },
                [&](OpBuilder &b2, Location l2,
                    ValueRange ra) -> SmallVector<Value> {
                  auto rState = ra.slice(1, numCarried);
                  IRMapping condMap, bodyMap;
                  evalCondRegion(b2, l2, whileOp, gutils, rState, condMap);
                  SmallVector<Value> newState =
                      runBodyStep(b2, l2, whileOp, gutils, rState, bodyMap);
                  SmallVector<Value> rematYields = {
                      shAdd(b2, l2, ra[0], shC(b2, l2, 1))};
                  rematYields.append(newState.begin(), newState.end());
                  return rematYields;
                });

            Value newCapo = shAdd(b, l, acapo, shC(b, l, 1));
            SmallVector<Value> afterYields;
            afterYields.push_back(posPlusSplit); // new pos
            afterYields.push_back(newCapo);      // new acapo
            auto rematResults =
                rematLoop->getResults().drop_front(1); // skip IV
            afterYields.append(rematResults.begin(), rematResults.end());
            afterYields.append(updCkpt.begin(), updCkpt.end());
            afterYields.push_back(updIdxBuf);
            return afterYields;
          });

      // After inner Revolve: reconstruct state is in revWhile results.
      auto whileResults = revWhile->getResults();
      auto reconState = whileResults.slice(2, numCarried);
      auto newLiveCkpt = whileResults.slice(2 + numCarried, numCarried);
      Value newLiveIdxBuf = whileResults[2 + numCarried + numCarried];

      // Adjoint of one primal step using reconstructed state.
      IRMapping adjCondMap, adjBodyMap;
      evalCondRegion(builder, loc, whileOp, gutils, reconState, adjCondMap);

      // Register cond op mappings so the reverse visitChild pass
      // can find them via getNewFromOriginal (the initial clone's entries
      // became stale when cacheWhileOnlineStablehloV2 erased newWhileOp).
      // Only register op and result-value mappings — NOT block-arg
      // mappings, which would overwrite body-op value lookups.
      for (auto [oldOp, newOp] : adjCondMap.getOperationMap()) {
        if (!newOp)
          continue;
        gutils->originalToNewFn.map(oldOp, newOp);
        for (auto [oldRes, newRes] :
             llvm::zip(oldOp->getResults(), newOp->getResults()))
          gutils->originalToNewFn.map(oldRes, newRes);
      }

      Block *bodyBlock = &whileOp.getBody().front();
      for (auto &&[old, nw] :
           llvm::zip_equal(bodyBlock->getArguments(), reconState))
        adjBodyMap.map(old, nw);
      copyStablehloBlock(builder, bodyBlock, gutils, adjBodyMap);

      auto retOp = cast<stablehlo::ReturnOp>(bodyBlock->getTerminator());
      unsigned revIdx = 0;
      for (auto &&[active, operand] :
           llvm::zip_equal(operandsActive, retOp.getOperands())) {
        if (active) {
          gutils->addToDiffe(operand, adjArgs[revIdx], builder);
          revIdx++;
        }
      }

      {
        SegmentCacheCreatorGuard cacheGuard(gutils, revWhile);
        auto visitBlock = [&](Block *b) {
          for (auto it = b->rbegin(); it != b->rend(); ++it) {
            if (&*it == b->getTerminator())
              continue;
            valid &=
                gutils->Logic.visitChild(&*it, builder, gutils).succeeded();
          }
        };
        visitBlock(bodyBlock);
        visitBlock(&whileOp.getCond().front());
      }

      SmallVector<Value> newAdjoints;
      for (auto &&[active, arg] :
           llvm::zip_equal(operandsActive, bodyBlock->getArguments())) {
        if (active) {
          newAdjoints.push_back(gutils->diffe(arg, builder));
          if (!gutils->isConstantValue(arg))
            gutils->zeroDiffe(arg, builder);
        }
      }

      // Update the outer loop's terminator yields:
      // (gradients..., ckptTensors..., ckptIdxBuf)
      SmallVector<Value> outerYields = {outerBody->getArgument(0)};
      outerYields.back() = stablehlo::AddOp::create(
          builder, loc, outerBody->getArgument(0), one);
      outerYields.append(newAdjoints.begin(), newAdjoints.end());
      outerYields.append(newLiveCkpt.begin(), newLiveCkpt.end());
      outerYields.push_back(newLiveIdxBuf);

      // Replace the existing terminator's operands.
      auto *term = outerBody->getTerminator();
      for (size_t i = 0; i < outerYields.size(); ++i)
        term->setOperand(i, outerYields[i]);
    }

    // After outer loop: accumulate gradients to init args.
    builder.setInsertionPointAfter(outerLoop);
    auto revOuterResults = outerLoop.getResults().drop_front(1);
    unsigned revIdx = 0;
    for (auto &&[active, initArg] :
         llvm::zip_equal(operandsActive, whileOp.getOperands())) {
      if (active) {
        if (!gutils->isConstantValue(initArg))
          gutils->addToDiffe(initArg, revOuterResults[revIdx], builder);
        revIdx++;
      }
    }

    return success(valid);
  }
};

class AutoDiffBroadcastInDimRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffBroadcastInDimRev, BroadcastInDimOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<BroadcastInDimOp>(orig);
    auto inTy = op.getOperand().getType();
    auto outTy = op.getType();
    auto inDiffe = gutils->diffe(op, builder);
    gutils->zeroDiffe(op, builder);

    SmallVector<int64_t> bcastDims(op.getBroadcastDimensions().begin(),
                                   op.getBroadcastDimensions().end());

    SmallVector<int64_t> reducedDims;
    SmallVector<int64_t> iterShape;
    for (auto en : llvm::enumerate(outTy.getShape())) {
      ssize_t bcastIdx = -1;
      for (auto en2 : llvm::enumerate(bcastDims)) {
        if (en2.value() == en.index()) {
          bcastIdx = en2.index();
          break;
        }
      }
      if (bcastIdx != -1) {
        if (en.value() != inTy.getShape()[bcastIdx]) {
          reducedDims.push_back(en.index());
          assert(inTy.getShape()[bcastIdx] == 1);
        } else {
          iterShape.push_back(inTy.getShape()[bcastIdx]);
        }
        continue;
      }
      reducedDims.push_back(en.index());
    }

    SmallVector<int64_t> reshapedShape(outTy.getRank(), -1);
    for (auto [i, sz] : llvm::enumerate(outTy.getShape())) {
      if (llvm::is_contained(reducedDims, i)) {
        reshapedShape[i] = 1;
      } else {
        reshapedShape[i] = sz;
      }
    }

    SmallVector<int64_t> perm(outTy.getRank(), -1);
    SmallVector<int64_t> mapping(outTy.getRank(), -1);
    for (auto [i, dim] : llvm::enumerate(bcastDims)) {
      mapping[dim] = i;
    }

    int next = bcastDims.size();
    for (int i = 0; i < outTy.getRank(); i++) {
      if (mapping[i] == -1) {
        mapping[i] = next++;
      }
    }

    for (int i = 0; i < outTy.getRank(); i++) {
      perm[mapping[i]] = i;
    }

    auto reduceTy = RankedTensorType::get(iterShape, inTy.getElementType());
    auto bodyTy = RankedTensorType::get({}, inTy.getElementType());

    Value zero = cast<AutoDiffTypeInterface>(gutils->getShadowType(bodyTy))
                     .createNullValue(builder, op.getLoc());

    auto red = ReduceOp::create(builder, op.getLoc(),
                                TypeRange(gutils->getShadowType(reduceTy)),
                                inDiffe, zero, reducedDims);
    red.getBody().push_back(new Block());
    Block &body = red.getBody().front();
    OpBuilder bodyBuilder(orig->getContext());
    bodyBuilder.setInsertionPointToEnd(&body);

    body.addArgument(bodyTy, op.getLoc());
    body.addArgument(bodyTy, op.getLoc());
    auto add = AddOp::create(bodyBuilder, op.getLoc(), body.getArgument(0),
                             body.getArgument(1));
    ReturnOp::create(bodyBuilder, op.getLoc(), ValueRange(add));

    // for simplicity we do grad -> reduce -> reshape (restore 1 dims) ->
    // transpose -> reshape
    // The repeated reshapes are then eliminated via `enzyme-hlo-opt`.
    auto reshapedRed = stablehlo::ReshapeOp::create(
        builder, op.getLoc(),
        RankedTensorType::get(reshapedShape, inTy.getElementType()),
        red->getResult(0));
    auto transposedVal =
        TransposeOp::create(builder, op.getLoc(), reshapedRed, perm);
    auto res = stablehlo::ReshapeOp::create(
        builder, op.getLoc(), gutils->getShadowType(op.getOperand().getType()),
        transposedVal);

    gutils->addToDiffe(op.getOperand(), res, builder);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

class AutoDiffSliceRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffSliceRev,
                                                       stablehlo::SliceOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<stablehlo::SliceOp>(orig);
    auto inTy = op.getOperand().getType();
    auto inDiffe = gutils->diffe(op, builder);
    gutils->zeroDiffe(op, builder);

    SmallVector<int64_t> starts;
    SmallVector<int64_t> edge_padding_high;
    SmallVector<int64_t> interior_padding;
    for (auto &&[start, stride, dim, outDim] :
         llvm::zip(op.getStartIndices(), op.getStrides(), inTy.getShape(),
                   op.getType().getShape())) {
      starts.push_back(start);
      // The limit index of a strided slice need not be tight (e.g. x[1:1119:2]
      // and x[1:1118:2] of a 1120-element tensor both yield 559 elements), so
      // the high padding must be derived from the number of result elements
      // rather than from `dim - limit`. The padded result has
      // `outDim + start + high + (outDim - 1) * (stride - 1)` elements for
      // `outDim > 0`, which must equal `dim`.
      int64_t end = outDim == 0 ? start : start + (outDim - 1) * stride + 1;
      edge_padding_high.push_back(dim - end);
      interior_padding.push_back(stride - 1);
    }

    auto zeroPad = cast<AutoDiffTypeInterface>(
                       RankedTensorType::get({}, inTy.getElementType()))
                       .createNullValue(builder, op.getLoc());
    auto red = stablehlo::PadOp::create(
        builder, op.getLoc(), inDiffe, zeroPad,
        builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(edge_padding_high),
        builder.getDenseI64ArrayAttr(interior_padding));

    gutils->addToDiffe(op.getOperand(), red->getResult(0), builder);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

static void makeAddBlock(Region &region, Location loc,
                         Type unrankedTensorType) {
  auto block = new Block();
  region.push_back(block);

  auto a = block->addArgument(unrankedTensorType, loc);
  auto b = block->addArgument(unrankedTensorType, loc);

  OpBuilder builder(block, block->end());
  auto addOp = AddOp::create(builder, loc, a, b);
  stablehlo::ReturnOp::create(builder, loc, addOp.getResult());
}

class AutoDiffReduceWindowRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffReduceWindowRev,
                                                       ReduceWindowOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<ReduceWindowOp>(orig);

    if (op.getNumOperands() != 2) {
      orig->emitError() << "Unsupported reduce window rev autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    auto &region = op.getBody();
    if (!region.hasOneBlock()) {
      orig->emitError() << "Unsupported reduce window rev autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    if (!gutils->isConstantValue(op.getOperand(1))) {
      orig->emitError() << "Unsupported reduce window rev autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    auto &block = op.getBody().front();
    if (!hasSingleElement(block.without_terminator())) {
      orig->emitError() << "Unsupported reduce window rev autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    Operation &innerOp = *block.begin();
    bool ismin = isa<MinOp>(innerOp), ismax = isa<MaxOp>(innerOp),
         isadd = isa<AddOp>(innerOp);

    if (!(ismin || ismax || isadd) ||
        innerOp.getOperand(0) != block.getArgument(0) ||
        innerOp.getOperand(1) != block.getArgument(1)) {
      orig->emitError() << "Unsupported reduce window rev autodiff(1): "
                        << *orig << "\n";
      return failure();
    }

    auto unrankedTensorType = RankedTensorType::get(
        {}, cast<RankedTensorType>(op.getResult(0).getType()).getElementType());

    Value inDiffe = gutils->diffe(op->getResult(0), builder);
    gutils->zeroDiffe(op->getResult(0), builder);

    if (isadd) {
      auto operandType = cast<RankedTensorType>(op->getOperand(0).getType());
      auto outputType = cast<RankedTensorType>(op->getResult(0).getType());

      // Compute padding similarly to conv lhs grad.
      int64_t N = cast<RankedTensorType>(operandType).getShape().size();

      SmallVector<int64_t> paddingValues(2 * N, 0);

      SmallVector<int64_t> paddingHigh(N, 0);
      SmallVector<int64_t> paddingLow(N, 0);
      SmallVector<int64_t> paddingInterior(N, 0);

      auto initialPadding = op.getPadding();
      if (initialPadding.has_value()) {
        paddingValues.assign(initialPadding.value().value_begin<int64_t>(),
                             initialPadding.value().value_end<int64_t>());
      }

      auto dilateShape = [](int64_t shape, int64_t dilation) {
        if (dilation == 1)
          return shape;
        int64_t dilated = 1 + dilation * (shape - 1);
        return dilated < 0 ? 0 : dilated;
      };

      auto lhsDilations = op.getBaseDilations();
      auto rhsDilations = op.getWindowDilations();
      auto windowStrides = op.getWindowStrides();
      auto windowDimensions = op.getWindowDimensions();

      for (int i = 0; i < N; ++i) {
        auto padBefore = paddingValues[2 * i];

        auto lhsDilation =
            lhsDilations.has_value() ? getI64Value(lhsDilations.value(), i) : 1;
        auto rhsDilation =
            rhsDilations.has_value() ? getI64Value(rhsDilations.value(), i) : 1;
        auto windowStride = windowStrides.has_value()
                                ? getI64Value(windowStrides.value(), i)
                                : 1;

        auto lhsShape = dilateShape(operandType.getShape()[i], lhsDilation);
        auto rhsShape = dilateShape(windowDimensions[i], rhsDilation);
        auto outShape = dilateShape(outputType.getShape()[i], windowStride);

        auto newPadBefore = rhsShape - padBefore - 1;

        paddingHigh[i] = newPadBefore;
        paddingLow[i] = lhsShape + rhsShape - 1 - outShape - newPadBefore;
        paddingInterior[i] = windowStride - 1;
      }

      auto paddingType = RankedTensorType::get({N, 2}, builder.getI64Type());

      SmallVector<int64_t> zeroPadding(2 * N, 0);
      auto newPaddingAttr =
          mlir::DenseIntElementsAttr::get(paddingType, zeroPadding);

      SmallVector<int64_t> newBaseDilation(N, 1);

      auto zero = cast<AutoDiffTypeInterface>(unrankedTensorType)
                      .createNullValue(builder, op.getLoc());

      auto paddedIndiffe =
          stablehlo::PadOp::create(builder, op.getLoc(), inDiffe, zero,
                                   getI64Attr(builder, paddingHigh),
                                   getI64Attr(builder, paddingLow),
                                   getI64Attr(builder, paddingInterior))
              .getResult();

      auto revOp = stablehlo::ReduceWindowOp::create(
          builder, op.getLoc(), operandType, paddedIndiffe,
          /*init_value*/ zero,
          /*window_dimensions*/ op.getWindowDimensionsAttr(),
          /*window_strides*/ op.getBaseDilationsAttr(),
          /*base_dilations*/ getI64Attr(builder, newBaseDilation),
          /*window_dilations*/ op.getWindowDilationsAttr(),
          /*padding*/ newPaddingAttr);

      makeAddBlock(revOp.getBody(), op.getLoc(), unrankedTensorType);
      gutils->addToDiffe(op.getOperand(0), revOp.getResult(0), builder);
    } else if (ismax || ismin) {
      auto select = new Block();
      select->addArgument(unrankedTensorType, op.getLoc());
      select->addArgument(unrankedTensorType, op.getLoc());
      {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToEnd(select);

        auto cmpOp = CompareOp::create(
            builder, op.getLoc(), select->getArgument(0),
            select->getArgument(1),
            ismax ? ComparisonDirection::GE : ComparisonDirection::LE);
        ReturnOp::create(builder, op.getLoc(), cmpOp.getResult());
      }

      auto revOp = SelectAndScatterOp::create(
          builder, op.getLoc(), op.getOperand(0).getType(),
          gutils->popCache(caches[0], builder), inDiffe,
          cast<AutoDiffTypeInterface>(unrankedTensorType)
              .createNullValue(builder, op.getLoc()),
          op.getWindowDimensionsAttr(), op.getWindowStridesAttr(),
          op.getPaddingAttr());

      revOp.getSelect().push_back(select);
      makeAddBlock(revOp.getScatter(), op.getLoc(), unrankedTensorType);

      gutils->addToDiffe(op.getOperand(0), revOp.getResult(), builder);
    }

    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    SmallVector<Value> cachedArguments;

    Operation *newOp = gutils->getNewFromOriginal(orig);
    OpBuilder cacheBuilder(newOp);

    Value cache = gutils->initAndPushCache(
        gutils->getNewFromOriginal(orig->getOperand(0)), cacheBuilder);
    cachedArguments.push_back(cache);

    return cachedArguments;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

class AutoDiffReduceRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffReduceRev,
                                                       ReduceOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<ReduceOp>(orig);
    if (!isEligibleForCompactPrint(op)) {
      orig->emitError()
          << "Unsupported operation in reduction rev autodiff(1): " << *orig
          << "\n";
      return failure();
    }

    Operation &innerOp = op.getBody().front().front();

    auto inTy = cast<RankedTensorType>(op->getOperand(0).getType());
    auto zero =
        cast<AutoDiffTypeInterface>(inTy).createNullValue(builder, op.getLoc());
    auto inDiffe = gutils->diffe(op->getResult(0), builder);
    gutils->zeroDiffe(op->getResult(0), builder);

    SmallVector<int64_t> toBroadcast;
    for (auto en : llvm::enumerate(inTy.getShape())) {
      if (llvm::is_contained(op.getDimensions(), en.index())) {
        // reduced op
        continue;
      }
      toBroadcast.push_back(en.index());
    }

    if (isa<AddOp>(innerOp)) {
      if (!gutils->isConstantValue(op.getInputs()[0])) {
        Value bcast;

        bcast = BroadcastInDimOp::create(
            builder, op.getLoc(), gutils->getShadowType(inTy), inDiffe,
            builder.getDenseI64ArrayAttr(toBroadcast));

        gutils->addToDiffe(op.getInputs()[0], bcast, builder);
      }
      if (!gutils->isConstantValue(op.getInitValues()[0])) {
        gutils->addToDiffe(op.getInitValues()[0], inDiffe, builder);
      }
      return success();
    }

    if (isa<MaxOp>(innerOp) || isa<MinOp>(innerOp)) {
      bool inputActive = !gutils->isConstantValue(op.getInputs()[0]);
      bool initActive = !gutils->isConstantValue(op.getInitValues()[0]);
      if (!inputActive && !initActive)
        return success();

      // Position of the winner within its reduction window, or -1 if the
      // result came from the init value.
      Value winner = gutils->popCache(caches[0], builder);
      auto winnerTy = cast<RankedTensorType>(winner.getType());
      auto loc = op.getLoc();

      if (inputActive) {
        auto attr = builder.getDenseI64ArrayAttr(toBroadcast);
        auto idxTy =
            RankedTensorType::get(inTy.getShape(), winnerTy.getElementType());
        Value linIdx =
            createWindowIndex(builder, loc, idxTy, op.getDimensions());
        auto winnerBc =
            BroadcastInDimOp::create(builder, loc, idxTy, winner, attr);
        auto isWinner = CompareOp::create(builder, loc, linIdx, winnerBc,
                                          ComparisonDirection::EQ);
        auto bc2 = BroadcastInDimOp::create(
            builder, loc, gutils->getShadowType(inTy), inDiffe, attr);
        auto res = SelectOp::create(builder, loc, isWinner, bc2, zero);
        gutils->addToDiffe(op.getInputs()[0], res, builder);
      }

      if (initActive) {
        auto zeroI = cast<AutoDiffTypeInterface>(inDiffe.getType())
                         .createNullValue(builder, loc);
        auto fromInit = CompareOp::create(
            builder, loc, winner,
            ConstantOp::create(builder, loc,
                               cast<ElementsAttr>(makeAttr(winnerTy, -1))),
            ComparisonDirection::EQ);
        Value res = SelectOp::create(builder, loc, fromInit, inDiffe, zeroI);

        // The scalar init seeds every result element, so sum its adjoints.
        Value init = op.getInitValues()[0];
        auto initShadowTy = gutils->getShadowType(init.getType());
        SmallVector<int64_t> allDims = llvm::to_vector(llvm::seq<int64_t>(
            0, cast<RankedTensorType>(res.getType()).getRank()));
        auto initDiffeSum = ReduceOp::create(
            builder, loc, TypeRange{initShadowTy}, ValueRange{res},
            ValueRange{cast<AutoDiffTypeInterface>(initShadowTy)
                           .createNullValue(builder, loc)},
            allDims);
        createAddRegion(initDiffeSum);
        gutils->addToDiffe(init, initDiffeSum->getResult(0), builder);
      }
      return success();
    }

    if (isa<MulOp>(innerOp)) {
      Value value = op->getOperand(0);
      Value init = op->getOperand(1);
      bool valueActive = !gutils->isConstantValue(value);
      bool initActive = !gutils->isConstantValue(init);
      if (!valueActive && !initActive)
        return success();

      auto loc = op.getLoc();
      Value cachedValue = gutils->popCache(caches[0], builder);
      auto outTy = cast<RankedTensorType>(op.getResult(0).getType());
      auto scalarTy = RankedTensorType::get({}, inTy.getElementType());

      auto makeOne = [&](RankedTensorType ty) -> Value {
        if (auto cTy = dyn_cast<ComplexType>(ty.getElementType())) {
          auto rTy = RankedTensorType::get(ty.getShape(), cTy.getElementType());
          Value oneR = stablehlo::ConstantOp::create(
              builder, loc, rTy, cast<ElementsAttr>(makeAttr(rTy, 1)));
          Value zeroR = stablehlo::ConstantOp::create(
              builder, loc, rTy, cast<ElementsAttr>(makeAttr(rTy, 0)));
          return stablehlo::ComplexOp::create(builder, loc, ty, oneR, zeroR);
        }
        return stablehlo::ConstantOp::create(
            builder, loc, ty, cast<ElementsAttr>(makeAttr(ty, 1)));
      };

      // y = init * prod(x), so d/dx_i = init * prod_{j != i} x_j and
      // d/dinit = prod(x); neither needs a division by init.
      if (valueActive) {
        Value cachedInit = gutils->popCache(caches[1], builder);

        int64_t windowSize = 1;
        for (int64_t d : op.getDimensions())
          windowSize *= inTy.getDimSize(d);
        Type cntElTy = (windowSize < std::numeric_limits<int32_t>::max())
                           ? builder.getI32Type()
                           : builder.getI64Type();
        auto cntInTy = RankedTensorType::get(inTy.getShape(), cntElTy);
        auto cntScalarTy = RankedTensorType::get({}, cntElTy);
        auto cntOutTy = RankedTensorType::get(outTy.getShape(), cntElTy);

        // Reduce the product of the non-zero entries and the number of zero
        // entries of each window together.
        Value valIsZero = stablehlo::CompareOp::create(
            builder, loc, cachedValue, zero, ComparisonDirection::EQ);
        Value safeVal = stablehlo::SelectOp::create(builder, loc, valIsZero,
                                                    makeOne(inTy), cachedValue);
        Value oneCnt = stablehlo::ConstantOp::create(
            builder, loc, cntInTy, cast<ElementsAttr>(makeAttr(cntInTy, 1)));
        Value zeroCnt = stablehlo::ConstantOp::create(
            builder, loc, cntInTy, cast<ElementsAttr>(makeAttr(cntInTy, 0)));
        Value valZeroCnt = stablehlo::SelectOp::create(builder, loc, valIsZero,
                                                       oneCnt, zeroCnt);
        Value zeroCntScalar = stablehlo::ConstantOp::create(
            builder, loc, cntScalarTy,
            cast<ElementsAttr>(makeAttr(cntScalarTy, 0)));

        auto red = stablehlo::ReduceOp::create(
            builder, loc, TypeRange{outTy, cntOutTy},
            ValueRange{safeVal, valZeroCnt},
            ValueRange{makeOne(scalarTy), zeroCntScalar}, op.getDimensions());
        {
          OpBuilder::InsertionGuard guard(builder);
          Block *rblk = builder.createBlock(
              &red.getBody(), {},
              {scalarTy, cntScalarTy, scalarTy, cntScalarTy},
              {loc, loc, loc, loc});
          Value prodStep = stablehlo::MulOp::create(
              builder, loc, rblk->getArgument(0), rblk->getArgument(2));
          Value cntStep = stablehlo::AddOp::create(
              builder, loc, rblk->getArgument(1), rblk->getArgument(3));
          stablehlo::ReturnOp::create(builder, loc,
                                      ValueRange{prodStep, cntStep});
        }

        auto bcastAttr = builder.getDenseI64ArrayAttr(toBroadcast);
        auto binDiffe = stablehlo::BroadcastInDimOp::create(
            builder, loc, gutils->getShadowType(inTy), inDiffe, bcastAttr);
        auto prodBcast = stablehlo::BroadcastInDimOp::create(
            builder, loc, inTy, red.getResult(0), bcastAttr);
        auto cntBcast = stablehlo::BroadcastInDimOp::create(
            builder, loc, cntInTy, red.getResult(1), bcastAttr);
        auto initBcast = stablehlo::BroadcastInDimOp::create(
            builder, loc, inTy, cachedInit, builder.getDenseI64ArrayAttr({}));

        // safeVal has 0 replaced by 1, so prodBcast / safeVal never divides by
        // zero; the product excluding entry i is non-zero iff the window's zero
        // count equals (cachedValue[i] == 0 ? 1 : 0).
        Value quot = stablehlo::DivOp::create(builder, loc, prodBcast, safeVal);
        Value keep = stablehlo::CompareOp::create(
            builder, loc, cntBcast, valZeroCnt, ComparisonDirection::EQ);
        Value exclProd =
            stablehlo::SelectOp::create(builder, loc, keep, quot, zero);
        exclProd = stablehlo::MulOp::create(builder, loc, initBcast, exclProd);
        exclProd = cast<AutoDiffTypeInterface>(exclProd.getType())
                       .createConjOp(builder, loc, exclProd);
        Value outDiffe =
            stablehlo::MulOp::create(builder, loc, binDiffe, exclProd);
        gutils->addToDiffe(value, outDiffe, builder);
      }
      if (initActive) {
        // prod(x) is the original reduction with init replaced by 1.
        IRMapping map;
        map.map(value, cachedValue);
        map.map(init, makeOne(scalarTy));
        Value prod = builder.clone(*op, map)->getResult(0);
        prod = cast<AutoDiffTypeInterface>(prod.getType())
                   .createConjOp(builder, loc, prod);
        Value broadcastedInitDiffe =
            stablehlo::MulOp::create(builder, loc, prod, inDiffe);

        SmallVector<int64_t> allDims =
            llvm::to_vector(llvm::seq<int64_t>(0, outTy.getRank()));
        auto initShadowTy = gutils->getShadowType(init.getType());
        auto initDiffeSum = stablehlo::ReduceOp::create(
            builder, loc, TypeRange{initShadowTy},
            ValueRange{broadcastedInitDiffe},
            ValueRange{cast<AutoDiffTypeInterface>(initShadowTy)
                           .createNullValue(builder, loc)},
            allDims);
        createAddRegion(initDiffeSum);
        gutils->addToDiffe(init, initDiffeSum->getResult(0), builder);
      }
      return success();
    }

    orig->emitError() << "Unsupported operation in reduction rev autodiff(1): "
                      << *orig << "\n";
    return failure();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<ReduceOp>(orig);
    if (!isEligibleForCompactPrint(op)) {
      return {};
    }

    Operation &innerOp = op.getBody().front().front();
    if (isa<MaxOp, MinOp>(innerOp)) {
      if (gutils->isConstantValue(op.getInputs()[0]) &&
          gutils->isConstantValue(op.getInitValues()[0]))
        return {};

      Operation *newOp = gutils->getNewFromOriginal(orig);
      OpBuilder cacheBuilder(newOp);
      cacheBuilder.setInsertionPointAfter(newOp);
      Value winner =
          createWinnerIndex(cacheBuilder, op.getLoc(),
                            gutils->getNewFromOriginal(op.getInputs()[0]),
                            gutils->getNewFromOriginal(op.getInitValues()[0]),
                            newOp->getResult(0), op.getDimensions());
      return {gutils->initAndPushCache(winner, cacheBuilder)};
    }

    if (isa<MulOp>(innerOp)) {
      auto value = orig->getOperand(0);
      auto init = orig->getOperand(1);
      if (gutils->isConstantValue(value) && gutils->isConstantValue(init))
        return {};

      SmallVector<Value> caches;
      Operation *newOp = gutils->getNewFromOriginal(orig);
      OpBuilder cacheBuilder(newOp);

      // [value, init if value is active]
      caches.push_back(gutils->initAndPushCache(
          gutils->getNewFromOriginal(value), cacheBuilder));
      if (!gutils->isConstantValue(value))
        caches.push_back(gutils->initAndPushCache(
            gutils->getNewFromOriginal(init), cacheBuilder));

      return caches;
    }

    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

class AutoDiffConcatenateRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffConcatenateRev,
                                                       ConcatenateOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<ConcatenateOp>(orig);

    auto inDiffe = gutils->diffe(op->getResult(0), builder);
    gutils->zeroDiffe(op->getResult(0), builder);

    auto dim = op.getDimension();
    size_t startDim = 0;
    for (auto &ope : op->getOpOperands()) {
      auto op = ope.get();
      auto inTy = gutils->getShadowType(op.getType());
      SmallVector<int64_t> start;
      SmallVector<int64_t> limit;
      SmallVector<int64_t> strides;
      SmallVector<int64_t> tys;
      auto RT = cast<RankedTensorType>(inTy);
      for (auto i = 0; i < RT.getShape().size(); i++) {
        tys.push_back(RT.getShape()[i]);
        if (i == dim) {
          start.push_back(startDim);
          limit.push_back(startDim + RT.getShape()[i]);
          startDim += RT.getShape()[i];
          strides.push_back(1);
          continue;
        }
        start.push_back(0);
        limit.push_back(RT.getShape()[i]);
        strides.push_back(1);
      }
      if (gutils->isConstantValue(op))
        continue;
      auto res = stablehlo::SliceOp::create(
          builder, op.getLoc(), RankedTensorType::get(tys, RT.getElementType()),
          inDiffe, start, limit, strides);
      auto res2 = stablehlo::ReshapeOp::create(builder, op.getLoc(), inTy, res);
      gutils->addToDiffe(op, res2, builder);
    }
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct SHLOGetDimensionSizeOpBatchInterface
    : public BatchOpInterface::ExternalModel<
          SHLOGetDimensionSizeOpBatchInterface, GetDimensionSizeOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto getDimSizeOp = cast<GetDimensionSizeOp>(src);

    auto newOp = GetDimensionSizeOp::create(
        builder, src->getLoc(), mapper.lookup(getDimSizeOp.getOperand()),
        cast<IntegerAttr>(getDimSizeOp.getDimensionAttr()).getInt() +
            batchSizes.size());
    auto bcastOp = BroadcastInDimOp::create(
        builder, src->getLoc(),
        RankedTensorType::get(
            batchSizes, cast<RankedTensorType>(newOp->getResult(0).getType())
                            .getElementType()),
        newOp->getResult(0), builder.getDenseI64ArrayAttr({}));
    mapper.map(src->getResult(0), bcastOp->getResult(0));
    return success();
  }
};

struct SHLOTransposeOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOTransposeOpBatchInterface,
                                             TransposeOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {

    SmallVector<Type> resultTypes(src->getResultTypes().begin(),
                                  src->getResultTypes().end());
    for (auto &Ty : resultTypes) {
      auto T = cast<TensorType>(Ty);
      SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
      shape.append(T.getShape().begin(), T.getShape().end());
      Ty = T.clone(shape);
    }

    // The batch dimensions lead and stay in place; the permutation moves up
    // behind them. Any other attribute (an analysis annotation such as
    // enzymexla.symmetric_matrix) describes the unbatched value and is left
    // behind.
    auto op = cast<TransposeOp>(src);
    SmallVector<int64_t> perm;
    for (size_t i = 0; i < batchSizes.size(); i++)
      perm.push_back(i);
    for (auto val : op.getPermutation())
      perm.push_back(val + batchSizes.size());
    Value operand = mapper.lookup(op.getOperand());
    auto cop = TransposeOp::create(builder, src->getLoc(), resultTypes[0],
                                   operand, perm);
    mapper.map(src->getResult(0), cop.getResult());
    return success();
  }
};

struct ADDataFlowSortOp
    : public ADDataFlowOpInterface::ExternalModel<ADDataFlowSortOp, SortOp> {

  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   mlir::OpResult v) const {
    auto srt = cast<SortOp>(op);
    return {srt.getInputs()[v.getResultNumber()]};
  }
  SmallVector<Value>
  getPotentialIncomingValuesArg(Operation *op, mlir::BlockArgument v) const {
    auto srt = cast<SortOp>(op);
    size_t num = v.getArgNumber() / 2;
    return {srt.getInputs()[num]};
  }
  // The return of region is a comparison, non differentiable, and non flowing
  SmallVector<Value> getPotentialTerminatorUsers(Operation *op, Operation *term,
                                                 Value v) const {
    return {};
  }
};

struct ScatterActivity
    : public ActivityOpInterface::ExternalModel<ScatterActivity, ScatterOp> {
  bool isInactive(Operation *op) const { return false; }
  bool isArgInactive(Operation *op, size_t idx) const {
    auto scat = cast<ScatterOp>(op);
    if (idx >= scat.getInputs().getBeginOperandIndex() &&
        idx < scat.getInputs().getBeginOperandIndex() + scat.getInputs().size())
      return false;
    if (idx >= scat.getUpdates().getBeginOperandIndex() &&
        idx <
            scat.getUpdates().getBeginOperandIndex() + scat.getUpdates().size())
      return false;
    return true;
  }
};

// A convert between floating-point (or complex) types is linear and is
// differentiated by the tablegen rule. A convert to or from an integer type
// (a truncation, or the use of a truncated value) is piecewise constant, so
// the op is inactive: the integer side carries no shadow and nothing flows
// through it. Without this, `float(unsafe_trunc(Int, x))` differentiated as
// the identity since the two converts composed to a linear round trip.
struct ConvertActivity
    : public ActivityOpInterface::ExternalModel<ConvertActivity, ConvertOp> {
  static bool isFloatLike(Type ty) {
    return isa<FloatType, ComplexType>(getElementTypeOrSelf(ty));
  }
  bool isInactive(Operation *op) const {
    auto cvt = cast<ConvertOp>(op);
    return !isFloatLike(cvt.getOperand().getType()) ||
           !isFloatLike(cvt.getResult().getType());
  }
  bool isArgInactive(Operation *op, size_t idx) const { return isInactive(op); }
};

struct ADDataFlowWhileOp
    : public ADDataFlowOpInterface::ExternalModel<ADDataFlowWhileOp, WhileOp> {

  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   mlir::OpResult v) const {
    auto srt = cast<WhileOp>(op);
    auto resvals = cast<ReturnOp>(srt.getBody().front().back());
    return {
        srt.getOperand()[v.getResultNumber()],
        resvals.getOperands()[v.getResultNumber()],
    };
  }

  SmallVector<Value>
  getPotentialIncomingValuesArg(Operation *op, mlir::BlockArgument v) const {
    auto srt = cast<WhileOp>(op);
    auto resvals = cast<ReturnOp>(srt.getBody().front().back());
    return {
        srt.getOperand()[v.getArgNumber()],
        resvals.getOperands()[v.getArgNumber()],
    };
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *op, Operation *term,
                                                 Value v) const {
    auto srt = cast<WhileOp>(op);
    if (&srt.getCond() == term->getParentRegion())
      return {};
    SmallVector<Value> sv;
    for (auto &&[res, arg, barg] :
         llvm::zip(srt.getResults(), term->getOperands(),
                   srt.getBody().front().getArguments())) {
      if (arg == v) {
        sv.push_back(res);
        sv.push_back(barg);
      }
    }
    return sv;
  }
};

template <typename OpTy>
struct ADDataFlowReduceOp
    : public ADDataFlowOpInterface::ExternalModel<ADDataFlowReduceOp<OpTy>,
                                                  OpTy> {

  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   mlir::OpResult v) const {
    auto srt = cast<OpTy>(op);
    auto resvals = cast<ReturnOp>(op->getRegion(0).front().back());
    return {
        srt.getInputs()[v.getResultNumber()],
        srt.getInitValues()[v.getResultNumber()],
        resvals.getOperands()[v.getResultNumber()],
    };
  }
  SmallVector<Value>
  getPotentialIncomingValuesArg(Operation *op, mlir::BlockArgument v) const {
    auto srt = cast<OpTy>(op);
    auto resvals = cast<ReturnOp>(op->getRegion(0).front().back());
    if (v.getArgNumber() < srt.getInitValues().size())
      return {srt.getInitValues()[v.getArgNumber()],
              resvals.getOperands()[v.getArgNumber()]};
    else
      return {
          srt.getInputs()[v.getArgNumber() - srt.getInitValues().size()],
          resvals.getOperands()[v.getArgNumber() - srt.getInitValues().size()]};
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *op, Operation *term,
                                                 Value v) const {
    auto srt = cast<OpTy>(op);
    SmallVector<Value> sv;
    for (size_t i = 0; i < srt.getInputs().size(); i++) {
      if (term->getOperands()[i] == v) {
        sv.push_back(srt.getResults()[i]);
        sv.push_back(op->getRegion(0).front().getArguments()[i]);
        sv.push_back(op->getRegion(0)
                         .front()
                         .getArguments()[srt.getInitValues().size() + i]);
      }
    }
    return sv;
  }
};

struct ADDataFlowScatterOp
    : public ADDataFlowOpInterface::ExternalModel<ADDataFlowScatterOp,
                                                  ScatterOp> {

  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   mlir::OpResult v) const {
    auto srt = cast<ScatterOp>(op);
    auto resvals = cast<ReturnOp>(op->getRegion(0).front().back());
    return {
        srt.getInputs()[v.getResultNumber()],
        resvals.getOperands()[v.getResultNumber()],
    };
  }
  SmallVector<Value>
  getPotentialIncomingValuesArg(Operation *op, mlir::BlockArgument v) const {
    auto srt = cast<ScatterOp>(op);
    auto resvals = cast<ReturnOp>(op->getRegion(0).front().back());
    if (v.getArgNumber() < srt.getInputs().size())
      return {resvals.getOperands()[v.getArgNumber()],
              srt.getInputs()[v.getArgNumber()]};
    else
      return {srt.getUpdates()[v.getArgNumber() - srt.getInputs().size()]};
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *op, Operation *term,
                                                 Value v) const {
    auto srt = cast<ScatterOp>(op);
    SmallVector<Value> sv;
    for (size_t i = 0; i < srt.getInputs().size(); i++) {
      if (term->getOperands()[i] == v) {
        sv.push_back(srt.getResults()[i]);
      }
    }
    return sv;
  }
};

class AutoDiffScatterFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffScatterFwd, ScatterOp> {
public:
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto scat = cast<ScatterOp>(op);
    SmallVector<int> inds;

    for (auto idx = scat.getInputs().getBeginOperandIndex();
         idx <
         scat.getInputs().getBeginOperandIndex() + scat.getInputs().size();
         idx++)
      inds.push_back((int)idx);

    for (auto idx = scat.getUpdates().getBeginOperandIndex();
         idx <
         scat.getUpdates().getBeginOperandIndex() + scat.getUpdates().size();
         idx++)
      inds.push_back((int)idx);

    SmallVector<Type> ResultTypes;
    SmallVector<Value> Inputs;
    SmallVector<Value> Updates;
    for (auto &&[res, inp, up] :
         llvm::zip(op->getResults(), scat.getInputs(), scat.getUpdates())) {
      ResultTypes.push_back(res.getType());
      Inputs.push_back(gutils->getNewFromOriginal(inp));
      Updates.push_back(gutils->getNewFromOriginal(up));
      if (!gutils->isConstantValue(res)) {
        ResultTypes.push_back(
            cast<AutoDiffTypeInterface>(res.getType()).getShadowType());
        if (!gutils->isConstantValue(inp)) {
          Inputs.push_back(gutils->invertPointerM(inp, builder));
        } else {
          Inputs.push_back(cast<AutoDiffTypeInterface>(inp.getType())
                               .createNullValue(builder, op->getLoc()));
        }
        if (!gutils->isConstantValue(up)) {
          Updates.push_back(gutils->invertPointerM(up, builder));
        } else {
          Updates.push_back(cast<AutoDiffTypeInterface>(up.getType())
                                .createNullValue(builder, op->getLoc()));
        }
      }
    }

    auto replacement = ScatterOp::create(
        builder, scat.getLoc(), ResultTypes, Inputs,
        gutils->getNewFromOriginal(scat.getScatterIndices()), Updates,
        scat.getScatterDimensionNumbersAttr(), scat.getIndicesAreSortedAttr(),
        scat.getUniqueIndicesAttr());
    auto newOp = gutils->getNewFromOriginal(op);
    for (auto &&[region, replacementRegion] :
         llvm::zip(newOp->getRegions(), replacement->getRegions())) {
      replacementRegion.takeBody(region);
    }

    auto nb = gutils->getNewFromOriginal(&scat->getRegion(0).front());
    // Rewrite block arguments to match the shadowing
    size_t curidx = 0;
    for (int j = 0; j < 2; j++) {
      for (size_t i = 0; i < scat.getInputs().size(); i++) {
        auto inp = scat.getInputs()[i];
        auto up = scat.getUpdates()[i];
        // primal
        curidx++;
        if (gutils->isConstantValue(inp) && gutils->isConstantValue(up)) {
          continue;
        }
        auto ba = scat->getRegion(0)
                      .front()
                      .getArguments()[i + j * scat.getInputs().size()];
        if (gutils->isConstantValue(ba)) {
          nb->insertArgument(
              curidx, cast<AutoDiffTypeInterface>(ba.getType()).getShadowType(),
              scat.getLoc());
        }
        // shadow
        curidx++;
      }
    }

    // Inject the mapping for the new results into GradientUtil's shadow
    // table.
    SmallVector<Value> reps;
    size_t idx = 0;
    for (Value r : op->getResults()) {
      // TODO only if used
      reps.push_back(replacement->getResult(idx));
      idx++;
      if (!gutils->isConstantValue(r)) {
        auto inverted = gutils->invertedPointers.lookupOrNull(r);
        assert(inverted);
        gutils->invertedPointers.map(r, replacement->getResult(idx));
        inverted.replaceAllUsesWith(replacement->getResult(idx));
        gutils->erase(inverted.getDefiningOp());
        idx++;
      }
    }

    // Differentiate body.
    for (auto &origRegion : op->getRegions()) {
      for (auto &origBlock : origRegion) {
        for (Operation &o : origBlock) {
          if (failed(gutils->visitChild(&o))) {
            return failure();
          }
        }
      }
    }

    // Replace all uses of original results
    gutils->replaceOrigOpWith(op, reps);
    gutils->erase(newOp);
    gutils->originalToNewFn.map(op, replacement.getOperation());
    return success();
  }
};

class AutoDiffScatterRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffScatterRev,
                                                       ScatterOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto scatterOp = cast<ScatterOp>(op);

    auto checkCommonScatterOp =
        mlir::stablehlo::CheckCommonScatterOp(scatterOp);

    using ScatterOpKind = mlir::stablehlo::ScatterOpKind;
    switch (checkCommonScatterOp.kind) {
    case stablehlo::ScatterOpKind::Setindex:
    case stablehlo::ScatterOpKind::ConstantSetindex:
    case stablehlo::ScatterOpKind::Add:
    case stablehlo::ScatterOpKind::AddConstantUpdate:
    case stablehlo::ScatterOpKind::AddConstantInput:
    case stablehlo::ScatterOpKind::Sub:
    case stablehlo::ScatterOpKind::Mul:
    case stablehlo::ScatterOpKind::MulConstantUpdate:
    case stablehlo::ScatterOpKind::MulConstantInput:
      break;
    default:
      op->emitError("AutoDiffScatterRev only supports Setindex, AddScatter, "
                    "SubScatter and MulScatter operations");
      return failure();
    }

    if ((checkCommonScatterOp.kind == ScatterOpKind::Mul ||
         checkCommonScatterOp.kind == ScatterOpKind::MulConstantInput) &&
        !scatterOp.getUniqueIndices()) {
      for (auto update : scatterOp.getUpdates()) {
        if (!gutils->isConstantValue(update)) {
          op->emitError("Mul scatter with non-unique indices and update "
                        "requires adjoint. This is currently unsupported");
          return failure();
        }
      }
    }

    SmallVector<Value> outputDiffe;
    outputDiffe.reserve(scatterOp.getNumResults());
    for (int i = 0; i < scatterOp.getNumResults(); i++) {
      outputDiffe.push_back(gutils->diffe(scatterOp.getResult(i), builder));
      gutils->zeroDiffe(scatterOp.getResult(i), builder);
    }

    auto scatterIndices = gutils->popCache(caches[0], builder);

    SmallVector<Value> cachedOperands;
    SmallVector<Value> cachedUpdates;

    if (needsOperandsCached(checkCommonScatterOp)) {
      for (auto [i, opup] : llvm::enumerate(llvm::zip_equal(
               scatterOp.getInputs(), scatterOp.getUpdates()))) {
        auto [operand, update] = opup;
        if (!gutils->isConstantValue(operand)) {
          cachedOperands.push_back(gutils->popCache(caches[1 + i], builder));
        }
      }
    }

    if (needsUpdatesCached(checkCommonScatterOp)) {
      for (auto [i, opup] : llvm::enumerate(llvm::zip_equal(
               scatterOp.getInputs(), scatterOp.getUpdates()))) {
        auto [operand, update] = opup;
        if (!gutils->isConstantValue(operand)) {
          cachedUpdates.push_back(
              gutils->popCache(caches[1 + cachedOperands.size() + i], builder));
        }
      }
    }

    auto gatherDims = stablehlo::getGatherDims(
        scatterOp->getContext(), scatterOp.getScatterDimensionNumbers());

    auto gatherSliceSizes = builder.getDenseI64ArrayAttr(
        stablehlo::computeGatherSliceSizes(scatterOp));

    createScatterGradientInputs(scatterOp, gutils, scatterIndices, gatherDims,
                                gatherSliceSizes, outputDiffe, builder,
                                checkCommonScatterOp, cachedOperands,
                                cachedUpdates);
    createGradientUpdates(scatterOp, gutils, scatterIndices, gatherDims,
                          gatherSliceSizes, outputDiffe, builder,
                          checkCommonScatterOp, cachedOperands, cachedUpdates);
    return success();
  }

  void createScatterAddSubGradientInputs(
      stablehlo::ScatterOp scatterOp, MGradientUtilsReverse *gutils,
      Value scatterIndices,
      stablehlo::GatherDimensionNumbersAttr gatherDimNumbers,
      DenseI64ArrayAttr gatherSliceSizes, SmallVector<Value> outputDiffe,
      OpBuilder &builder) const {
    for (auto [i, operand] : llvm::enumerate(scatterOp.getInputs())) {
      if (!gutils->isConstantValue(operand)) {
        gutils->addToDiffe(operand, outputDiffe[i], builder);
      }
    }
    return;
  }

  void createScatterGradientInputs(
      stablehlo::ScatterOp scatterOp, MGradientUtilsReverse *gutils,
      Value scatterIndices,
      stablehlo::GatherDimensionNumbersAttr gatherDimNumbers,
      DenseI64ArrayAttr gatherSliceSizes, SmallVector<Value> outputDiffe,
      OpBuilder &builder, CheckCommonScatterOp &checkCommonScatterOp,
      SmallVectorImpl<Value> &cachedOperands,
      SmallVectorImpl<Value> &cachedUpdates) const {
    using ScatterOpKind = mlir::stablehlo::ScatterOpKind;
    if (checkCommonScatterOp.kind == ScatterOpKind::Add ||
        checkCommonScatterOp.kind == ScatterOpKind::AddConstantUpdate ||
        checkCommonScatterOp.kind == ScatterOpKind::Sub) {
      return createScatterAddSubGradientInputs(
          scatterOp, gutils, scatterIndices, gatherDimNumbers, gatherSliceSizes,
          outputDiffe, builder);
    }

    auto zeroUpdateType = scatterOp.getUpdates()[0].getType();
    auto elemType = cast<RankedTensorType>(zeroUpdateType).getElementType();
    Value zeroUpdate, zeroScalar;

    bool noInputDependencies =
        checkCommonScatterOp.kind == ScatterOpKind::Setindex ||
        checkCommonScatterOp.kind == ScatterOpKind::ConstantSetindex ||
        checkCommonScatterOp.kind == ScatterOpKind::AddConstantInput ||
        checkCommonScatterOp.kind == ScatterOpKind::MulConstantInput;
    if (noInputDependencies ||
        checkCommonScatterOp.kind == ScatterOpKind::MulConstantUpdate) {
      zeroUpdate = stablehlo::ConstantOp::create(
          builder, scatterOp.getLoc(), zeroUpdateType,
          cast<ElementsAttr>(makeAttr(zeroUpdateType, 0)));

      zeroScalar = stablehlo::ConstantOp::create(
          builder, scatterOp.getLoc(), RankedTensorType::get({}, elemType),
          cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));
    }

    // gradient of the inputs
    SmallVector<Value> selectedOutputDiffe, newScatterUpdates;
    SmallVector<Type> selectedOutputTypes;
    for (auto [i, operand] : llvm::enumerate(scatterOp.getInputs())) {
      if (!gutils->isConstantValue(operand)) {
        selectedOutputDiffe.push_back(outputDiffe[i]);
        if (noInputDependencies ||
            checkCommonScatterOp.kind == ScatterOpKind::MulConstantUpdate) {
          newScatterUpdates.push_back(zeroUpdate); // no update dependencies
        } else if (checkCommonScatterOp.kind == ScatterOpKind::Mul) {
          newScatterUpdates.push_back(cachedUpdates[i]);
        } else {
          llvm_unreachable("Unknown scatter type in generating updates");
        }
        selectedOutputTypes.push_back(
            cast<RankedTensorType>(outputDiffe[i].getType()));
      }
    }
    int64_t nNonConsts = selectedOutputDiffe.size();

    if (nNonConsts > 0) {
      auto argType = RankedTensorType::get({}, elemType);

      Value constMulUpdateScalar;
      if (checkCommonScatterOp.kind == ScatterOpKind::MulConstantUpdate) {
        constMulUpdateScalar = stablehlo::ConstantOp::create(
            builder, scatterOp.getLoc(),
            checkCommonScatterOp.constant.resizeSplat(argType));
      }

      auto newScatterOp = stablehlo::ScatterOp::create(
          builder, scatterOp.getLoc(), selectedOutputTypes, selectedOutputDiffe,
          scatterIndices, newScatterUpdates,
          scatterOp.getScatterDimensionNumbersAttr(),
          scatterOp.getIndicesAreSortedAttr(),
          scatterOp.getUniqueIndicesAttr());

      auto &updateRegion = newScatterOp.getUpdateComputation();
      auto *block = builder.createBlock(&updateRegion);

      for (int i = 0; i < 2 * nNonConsts; i++) {
        block->addArgument(argType, scatterOp.getLoc());
      }

      {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(block);

        SmallVector<Value> returnValues;
        if (noInputDependencies) {
          returnValues = SmallVector<Value>(nNonConsts, zeroScalar);
        } else if (checkCommonScatterOp.kind == ScatterOpKind::Mul) {
          for (int i = 0; i < nNonConsts; i++) {
            returnValues.push_back(stablehlo::MulOp::create(
                builder, scatterOp.getLoc(), block->getArgument(i),
                block->getArgument(i + nNonConsts)));
          }
        } else if (checkCommonScatterOp.kind ==
                   ScatterOpKind::MulConstantUpdate) {
          for (int i = 0; i < nNonConsts; i++) {
            returnValues.push_back(stablehlo::MulOp::create(
                builder, scatterOp.getLoc(), block->getArgument(i),
                constMulUpdateScalar));
          }
        } else {
          llvm_unreachable("Unknown scatter type in inner function");
        }
        stablehlo::ReturnOp::create(builder, scatterOp.getLoc(), returnValues);
      }

      builder.setInsertionPointAfter(newScatterOp);

      int64_t counter = 0;
      for (auto [i, operand] : llvm::enumerate(scatterOp.getInputs())) {
        if (!gutils->isConstantValue(operand)) {
          gutils->addToDiffe(operand, newScatterOp.getResult(counter++),
                             builder);
        }
      }
    }
    return;
  }

  void
  createGradientUpdates(stablehlo::ScatterOp scatterOp,
                        MGradientUtilsReverse *gutils, Value scatterIndices,
                        stablehlo::GatherDimensionNumbersAttr gatherDimNumbers,
                        DenseI64ArrayAttr gatherSliceSizes,
                        SmallVector<Value> outputDiffe, OpBuilder &builder,
                        CheckCommonScatterOp &checkCommonScatterOp,
                        SmallVectorImpl<Value> &cachedOperands,
                        SmallVectorImpl<Value> &cachedUpdates) const {
    using ScatterOpKind = mlir::stablehlo::ScatterOpKind;
    if (checkCommonScatterOp.kind == ScatterOpKind::MulConstantUpdate ||
        checkCommonScatterOp.kind == ScatterOpKind::AddConstantUpdate ||
        checkCommonScatterOp.kind == ScatterOpKind::ConstantSetindex) {
      return; // no dependence on the updates
    }

    Value constMulUpdate;

    for (auto [i, update] : llvm::enumerate(scatterOp.getUpdates())) {
      if (!gutils->isConstantValue(update)) {
        Value gatherOperand = outputDiffe[i];

        if (checkCommonScatterOp.kind == ScatterOpKind::Mul ||
            checkCommonScatterOp.kind == ScatterOpKind::MulConstantInput) {
          if (scatterOp.getUniqueIndices()) {
            if (checkCommonScatterOp.kind == ScatterOpKind::Mul) {
              gatherOperand =
                  stablehlo::MulOp::create(builder, scatterOp.getLoc(),
                                           gatherOperand, cachedOperands[i]);
            } else {
              if (!constMulUpdate) {
                constMulUpdate = stablehlo::ConstantOp::create(
                    builder, scatterOp.getLoc(),
                    checkCommonScatterOp.constant.resizeSplat(
                        cast<ShapedType>(gatherOperand.getType())));
              }
              gatherOperand = stablehlo::MulOp::create(
                  builder, scatterOp.getLoc(), gatherOperand, constMulUpdate);
            }
          } else {
            llvm_unreachable("Mul scatter with non-unique indices. This should "
                             "have been caught early.");
          }
        }

        Value updateDiffe = stablehlo::GatherOp::create(
            builder, scatterOp.getLoc(), gatherOperand, scatterIndices,
            gatherDimNumbers, gatherSliceSizes,
            scatterOp.getIndicesAreSortedAttr());

        switch (checkCommonScatterOp.kind) {
        case ScatterOpKind::Setindex:
        case ScatterOpKind::Add:
        case ScatterOpKind::AddConstantInput:
        case ScatterOpKind::Mul:
        case ScatterOpKind::MulConstantInput:
          // nothing to do here
          break;
        case ScatterOpKind::Sub:
          updateDiffe = stablehlo::NegOp::create(builder, scatterOp.getLoc(),
                                                 updateDiffe);
          break;
        default:
          llvm_unreachable("Unknown scatter type in generating update diffe");
        }

        gutils->addToDiffe(update, updateDiffe, builder);
      }
    }
    return;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto scatterOp = cast<ScatterOp>(orig);

    bool anyNonConst = false;

    for (auto input : scatterOp.getInputs()) {
      if (!gutils->isConstantValue(input)) {
        anyNonConst = true;
        break;
      }
    }

    for (auto update : scatterOp.getUpdates()) {
      if (!gutils->isConstantValue(update)) {
        anyNonConst = true;
        break;
      }
    }

    if (anyNonConst) {
      SmallVector<Value> caches;

      Operation *newOp = gutils->getNewFromOriginal(scatterOp);
      OpBuilder cacheBuilder(newOp);

      Value scatterIndicesCached = gutils->initAndPushCache(
          gutils->getNewFromOriginal(scatterOp.getScatterIndices()),
          cacheBuilder);
      caches.push_back(scatterIndicesCached);

      auto checkCommonScatterOp =
          mlir::stablehlo::CheckCommonScatterOp(scatterOp);

      bool needsOperandCached = needsOperandsCached(checkCommonScatterOp);
      bool needsUpdateCached = needsUpdatesCached(checkCommonScatterOp);

      if (needsOperandCached) {
        for (auto [input, update] :
             llvm::zip_equal(scatterOp.getInputs(), scatterOp.getUpdates())) {
          if (!gutils->isConstantValue(update)) {
            Value operandCached = gutils->initAndPushCache(
                gutils->getNewFromOriginal(input), cacheBuilder);
            caches.push_back(operandCached);
          }
        }
      }

      if (needsUpdateCached) {
        for (auto [input, update] :
             llvm::zip_equal(scatterOp.getInputs(), scatterOp.getUpdates())) {
          if (!gutils->isConstantValue(input)) {
            Value updateCached = gutils->initAndPushCache(
                gutils->getNewFromOriginal(update), cacheBuilder);
            caches.push_back(updateCached);
          }
        }
      }

      return caches;
    }

    return {};
  }

  bool needsOperandsCached(CheckCommonScatterOp &checkCommonScatterOp) const {
    return checkCommonScatterOp.kind == mlir::stablehlo::ScatterOpKind::Mul;
  }

  bool needsUpdatesCached(CheckCommonScatterOp &checkCommonScatterOp) const {
    return checkCommonScatterOp.kind == mlir::stablehlo::ScatterOpKind::Mul;
  }
};

class AutoDiffHLOReturn
    : public AutoDiffOpInterface::ExternalModel<AutoDiffHLOReturn, ReturnOp> {
public:
  LogicalResult createForwardModeTangent(Operation *origTerminator,
                                         OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto parentOp = origTerminator->getParentOp();

    llvm::SmallDenseSet<unsigned> operandsToPrimal;
    llvm::SmallDenseSet<unsigned> operandsToShadow;
    for (OpOperand &operand : origTerminator->getOpOperands()) {
      operandsToPrimal.insert(operand.getOperandNumber());
    }
    if (auto wop = dyn_cast<WhileOp>(parentOp)) {
      if (origTerminator->getParentRegion() ==
          &cast<WhileOp>(parentOp).getCond()) {
      } else {
        for (auto &&[res, arg] :
             llvm::zip(wop.getResults(), wop.getBody().front().getArguments()))
          if (!gutils->isConstantValue(res) || !gutils->isConstantValue(arg)) {
            operandsToShadow.insert(res.getResultNumber());
          }
      }
    } else if (isa<FunctionOpInterface>(parentOp)) {
      operandsToPrimal.clear();
      for (OpOperand &operand : origTerminator->getOpOperands()) {
        auto idx = operand.getOperandNumber();
        if (gutils->returnPrimals[idx])
          operandsToPrimal.insert(idx);
        if (gutils->returnShadows[idx])
          operandsToShadow.insert(idx);
      }
    } else {
      assert(parentOp->getNumResults() == origTerminator->getNumOperands());
      for (auto res : parentOp->getResults()) {
        if (!gutils->isConstantValue(res))
          operandsToShadow.insert(res.getResultNumber());
      }
    }

    SmallVector<Value> newOperands;
    newOperands.reserve(operandsToPrimal.size() + operandsToShadow.size());
    for (OpOperand &operand : origTerminator->getOpOperands()) {
      if (operandsToPrimal.contains(operand.getOperandNumber()))
        newOperands.push_back(gutils->getNewFromOriginal(operand.get()));
      if (operandsToShadow.contains(operand.getOperandNumber())) {
        if (!gutils->isConstantValue(operand.get())) {
          newOperands.push_back(gutils->invertPointerM(operand.get(), builder));
        } else {
          Type retTy = cast<AutoDiffTypeInterface>(operand.get().getType())
                           .getShadowType();
          newOperands.push_back(
              cast<AutoDiffTypeInterface>(retTy).createNullValue(
                  builder, origTerminator->getLoc()));
        }
      }
    }

    // Assuming shadows following the originals are fine.
    // TODO: consider extending to have a ShadowableTerminatorOpInterface
    Operation *replTerminator = gutils->getNewFromOriginal(origTerminator);
    replTerminator->setOperands(newOperands);
    return success();
  }
};

stablehlo::SortOp
constructSortOpWithExtraOperands(OpBuilder &builder, stablehlo::SortOp original,
                                 SmallVectorImpl<Value> &newOperands) {
  auto newSortOp = stablehlo::SortOp::create(
      builder, original.getLoc(), newOperands, original.getDimensionAttr(),
      original.getIsStableAttr());

  IRMapping regionMapper;
  auto &newComparator = newSortOp.getComparator();
  auto *newBlock = new Block();
  newComparator.push_back(newBlock);

  {
    SmallVector<Type> scalarArgTys;
    for (auto arg : newOperands) {
      auto elTy = RankedTensorType::get(
          {}, cast<TensorType>(arg.getType()).getElementType());
      scalarArgTys.push_back(elTy);
      scalarArgTys.push_back(elTy);
    }
    newBlock->addArguments(
        scalarArgTys,
        SmallVector<Location>(scalarArgTys.size(), original.getLoc()));
  }

  auto &origComparator = original.getComparator();
  auto &origBlock = origComparator.front();

  IRMapping mapper;
  for (int64_t i = 0; i < origBlock.getNumArguments(); i++)
    mapper.map(origBlock.getArgument(i), newBlock->getArgument(i));

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(newBlock);
    for (Operation &origOpInside : origBlock) {
      builder.clone(origOpInside, mapper);
    }
  }

  return newSortOp;
}

class AutoDiffSortFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffSortFwd, SortOp> {
public:
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    if (gutils->width > 1) {
      op->emitError(
          "TODO: AutoDiffSortFwd does not support batched forward mode");
      return failure();
    }

    auto sortOp = cast<stablehlo::SortOp>(op);

    DenseMap<int32_t, int32_t> gradMapping;

    SmallVector<Value> newOperands;
    for (auto operand : sortOp.getInputs()) {
      newOperands.push_back(gutils->getNewFromOriginal(operand));
    }
    for (auto [i, operand] : llvm::enumerate(sortOp.getInputs())) {
      if (!gutils->isConstantValue(operand)) {
        newOperands.push_back(gutils->invertPointerM(operand, builder));
        gradMapping[i] = newOperands.size() - 1;
      }
    }

    auto newSortOp =
        constructSortOpWithExtraOperands(builder, sortOp, newOperands);

    SmallVector<Value> replacementResults(sortOp.getNumResults());
    for (int32_t i = 0; i < sortOp.getNumResults(); i++) {
      replacementResults[i] = newSortOp.getResults()[i];
      auto origRes = sortOp.getResults()[i];
      if (!gutils->isConstantValue(origRes)) {
        int32_t j = gradMapping[i];
        gutils->setDiffe(origRes, newSortOp.getResults()[j], builder);
      }
    }

    gutils->replaceOrigOpWith(op, replacementResults);
    gutils->originalToNewFn.map(op, newSortOp.getOperation());
    gutils->eraseIfUnused(op);
    return success();
  }
};

class AutoDiffSortRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffSortRev,
                                                       stablehlo::SortOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto sortOp = cast<stablehlo::SortOp>(orig);

    if (gutils->width > 1) {
      orig->emitError(
          "TODO: AutoDiffSortRev does not support batched reverse mode");
      return failure();
    }

    auto indices = gutils->popCache(caches[0], builder);
    auto indicesTy = cast<RankedTensorType>(indices.getType());

    SmallVector<int64_t> newIndicesShape(indicesTy.getShape().begin(),
                                         indicesTy.getShape().end());
    newIndicesShape.push_back(1);

    indices = stablehlo::ReshapeOp::create(
        builder, orig->getLoc(),
        RankedTensorType::get(newIndicesShape, indicesTy.getElementType()),
        indices);

    auto inTy = cast<RankedTensorType>(orig->getOperand(0).getType());
    auto inRank = inTy.getRank();

    SmallVector<int64_t> batchingDims;
    for (int32_t d = 0; d < inRank; d++) {
      if (d != sortOp.getDimension()) {
        batchingDims.push_back(d);
      }
    }

    auto scatterDims = stablehlo::ScatterDimensionNumbersAttr::get(
        orig->getContext(), SmallVector<int64_t>(),
        SmallVector<int64_t>{static_cast<int64_t>(sortOp.getDimension())},
        batchingDims, batchingDims,
        SmallVector<int64_t>{static_cast<int64_t>(sortOp.getDimension())},
        indicesTy.getRank());

    for (size_t i = 0; i < orig->getNumResults(); i++) {
      if (gutils->isConstantValue(orig->getResult(i)) ||
          gutils->isConstantValue(orig->getOperand(i)))
        continue;

      // we compute the gradients with scatter_add and then set the original
      auto inDiffe = gutils->diffe(orig->getResult(i), builder);
      auto inDiffeTy = cast<RankedTensorType>(inDiffe.getType());
      gutils->zeroDiffe(orig->getResult(i), builder);

      auto outDiffe = gutils->diffe(orig->getOperand(i), builder);

      Region combiner;
      {
        Block *block = new Block();
        combiner.push_back(block);
        block->addArgument(
            RankedTensorType::get({}, inDiffeTy.getElementType()),
            orig->getLoc());
        block->addArgument(
            RankedTensorType::get({}, inDiffeTy.getElementType()),
            orig->getLoc());
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(block);
        stablehlo::ReturnOp::create(
            builder, orig->getLoc(),
            ValueRange{stablehlo::AddOp::create(builder, orig->getLoc(),
                                                block->getArgument(0),
                                                block->getArgument(1))});
      }

      auto scatterOp = stablehlo::ScatterOp::create(
          builder, orig->getLoc(), outDiffe, indices, inDiffe, scatterDims,
          builder.getBoolAttr(false), builder.getBoolAttr(true));
      scatterOp.getUpdateComputation().takeBody(combiner);

      gutils->setDiffe(orig->getOperand(i), scatterOp.getResults()[0], builder);
    }

    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto sortOp = cast<stablehlo::SortOp>(orig);

    if (gutils->width > 1)
      return {};

    bool allConstant = true;
    for (auto input : sortOp.getInputs()) {
      if (!gutils->isConstantValue(input)) {
        allConstant = false;
        break;
      }
    }

    if (allConstant)
      return {};

    auto newOp = gutils->getNewFromOriginal(orig);
    OpBuilder cacheBuilder(newOp);

    SmallVector<Value> newOperands(sortOp.getInputs().size() + 1);
    for (auto [i, operand] : llvm::enumerate(sortOp.getInputs())) {
      newOperands[i] = gutils->getNewFromOriginal(operand);
    }
    auto OpTy = cast<TensorType>(newOperands[0].getType());
    auto iotaOp = stablehlo::IotaOp::create(
        cacheBuilder, orig->getLoc(),
        RankedTensorType::get(OpTy.getShape(),
                              cacheBuilder.getIntegerType(32, false)),
        sortOp.getDimensionAttr());
    newOperands[newOperands.size() - 1] = iotaOp.getResult();

    auto newSortOp =
        constructSortOpWithExtraOperands(cacheBuilder, sortOp, newOperands);
    auto newResults = newSortOp.getResults();

    SmallVector<Value> caches;
    caches.push_back(gutils->initAndPushCache(newResults[newResults.size() - 1],
                                              cacheBuilder));

    SmallVector<Value> replacements;
    for (size_t i = 0; i < newResults.size() - 1; i++) {
      replacements.push_back(newResults[i]);
    }

    gutils->replaceOrigOpWith(orig, replacements);
    gutils->eraseIfUnused(orig);
    gutils->originalToNewFn.map(orig, newSortOp.getOperation());

    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

class AutoDiffBatchNormTrainingRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffBatchNormTrainingRev, BatchNormTrainingOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<BatchNormTrainingOp>(orig);

    if (!gutils->isConstantValue(op->getResult(0)) ||
        !gutils->isConstantValue(op->getResult(1)) ||
        !gutils->isConstantValue(op->getResult(2))) {
      auto inDiffe = gutils->diffe(op->getResult(0), builder);
      gutils->zeroDiffe(op->getResult(0), builder);

      auto opOperand0 = gutils->popCache(caches[0], builder);
      auto opOperand1 = gutils->popCache(caches[1], builder);
      auto opResult1 = gutils->popCache(caches[2], builder);
      auto opResult2 = gutils->popCache(caches[3], builder);

      auto gradOp = BatchNormGradOp::create(
          builder, op->getLoc(), opOperand0, opOperand1, opResult1, opResult2,
          inDiffe, op.getEpsilonAttr(), op.getFeatureIndexAttr());

      if (!gutils->isConstantValue(op->getOperand(0))) {
        gutils->addToDiffe(op->getOperand(0), gradOp.getResult(0), builder);
      }
      if (!gutils->isConstantValue(op->getOperand(1))) {
        gutils->addToDiffe(op->getOperand(1), gradOp.getResult(1), builder);
      }
      if (!gutils->isConstantValue(op->getOperand(2))) {
        gutils->addToDiffe(op->getOperand(2), gradOp.getResult(2), builder);
      }
    }

    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<BatchNormTrainingOp>(orig);

    if (!gutils->isConstantValue(op->getOperand(0)) ||
        !gutils->isConstantValue(op->getOperand(1)) ||
        !gutils->isConstantValue(op->getOperand(2))) {
      SmallVector<Value> caches;

      Operation *newOp = gutils->getNewFromOriginal(op);
      OpBuilder cacheBuilder(newOp);

      auto initCacheOperand0 = gutils->initAndPushCache(
          gutils->getNewFromOriginal(op->getOperand(0)), cacheBuilder);
      caches.push_back(initCacheOperand0);

      auto initCacheOperand1 = gutils->initAndPushCache(
          gutils->getNewFromOriginal(op->getOperand(1)), cacheBuilder);
      caches.push_back(initCacheOperand1);

      cacheBuilder.setInsertionPointAfter(newOp);
      caches.push_back(gutils->initAndPushCache(
          gutils->getNewFromOriginal(op->getResult(1)), cacheBuilder));
      caches.push_back(gutils->initAndPushCache(
          gutils->getNewFromOriginal(op->getResult(2)), cacheBuilder));

      return caches;
    }

    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct ADDataFlowOptimizationBarrierOp
    : public ADDataFlowOpInterface::ExternalModel<
          ADDataFlowOptimizationBarrierOp, OptimizationBarrierOp> {
  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   mlir::OpResult v) const {
    return {op->getOperand(v.getResultNumber())};
  }
  SmallVector<Value>
  getPotentialIncomingValuesArg(Operation *op, mlir::BlockArgument v) const {
    return {};
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *op, Operation *term,
                                                 Value v) const {
    return {};
  }
};

class AutoDiffOptimizationBarrierFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffOptimizationBarrierFwd,
                                                OptimizationBarrierOp> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<OptimizationBarrierOp>(orig);
    gutils->eraseIfUnused(orig);
    if (gutils->isConstantInstruction(orig))
      return success();

    SmallVector<Value> shadowOperands;
    SmallVector<Value> activeResults;
    for (auto [res, operand] : llvm::zip(op.getResults(), op.getOperands())) {
      if (gutils->isConstantValue(res))
        continue;
      if (!gutils->isConstantValue(operand)) {
        shadowOperands.push_back(gutils->invertPointerM(operand, builder));
      } else {
        Type retTy = cast<AutoDiffTypeInterface>(res.getType())
                         .getShadowType(gutils->width);
        shadowOperands.push_back(
            cast<AutoDiffTypeInterface>(retTy).createNullValue(builder,
                                                               op.getLoc()));
      }
      activeResults.push_back(res);
    }

    if (!shadowOperands.empty()) {
      auto shadowOp =
          OptimizationBarrierOp::create(builder, op.getLoc(), shadowOperands);
      for (auto [res, shadowRes] :
           llvm::zip(activeResults, shadowOp.getResults())) {
        gutils->setDiffe(res, shadowRes, builder);
      }
    }
    return success();
  }
};

class AutoDiffOptimizationBarrierRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffOptimizationBarrierRev, OptimizationBarrierOp> {
public:
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<OptimizationBarrierOp>(orig);

    SmallVector<Value> inDiffes;
    SmallVector<Value> activeOperands;
    for (auto [res, operand] : llvm::zip(op.getResults(), op.getOperands())) {
      if (gutils->isConstantValue(res))
        continue;
      Value inDiffe = gutils->diffe(res, builder);
      gutils->zeroDiffe(res, builder);
      if (!gutils->isConstantValue(operand)) {
        inDiffes.push_back(inDiffe);
        activeOperands.push_back(operand);
      }
    }

    if (!inDiffes.empty()) {
      auto barrierOp =
          OptimizationBarrierOp::create(builder, op.getLoc(), inDiffes);
      for (auto [operand, outDiffe] :
           llvm::zip(activeOperands, barrierOp.getResults())) {
        gutils->addToDiffe(operand, outDiffe, builder);
      }
    }
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct WhileOpEnzymeOpsRemover
    : public EnzymeOpsRemoverOpInterface::ExternalModel<WhileOpEnzymeOpsRemover,
                                                        stablehlo::WhileOp> {
public:
  LogicalResult removeEnzymeOps(Operation *op,
                                PatternRewriter &rewriter) const {
    auto whileOp = cast<stablehlo::WhileOp>(op);
    stablehlo::WhileOp otherWhileOp; // where cache pops are

    Block *body = &whileOp.getBody().front();
    Block *cond = &whileOp.getCond().front();

    // Gradients whose values need to be passed as iteration variables.
    llvm::SetVector<Value> updatedGradients;

    llvm::MapVector<Value, CacheInfo> cachesMap;

    // A gradient created inside the loop lives for one iteration only: it is
    // neither carried across iterations nor readable before the loop.
    auto isLoopLocal = [&](Value grad) {
      return whileOp.getBody().isAncestor(grad.getParentRegion());
    };

    for (auto &it : *body) {
      Operation *op = &it;

      if (auto setOp = dyn_cast<enzyme::SetOp>(op)) {
        if (isLoopLocal(setOp.getGradient()))
          continue;
        updatedGradients.insert(setOp.getGradient());
      }

      if (auto pushOp = dyn_cast<enzyme::PushOp>(op)) {
        CacheInfo info(pushOp.getCache());

        // Forward push to pop
        if (info.pushOp->getBlock() == info.popOp->getBlock()) {
          assert(info.pushOp->isBeforeInBlock(info.popOp));
          info.popOp.getResult().replaceAllUsesWith(info.pushOp.getValue());
          continue;
        }

        Value pushedValue = info.pushedValue();
        if (cachesMap.contains(pushedValue)) {
          info = info.merge(cachesMap.lookup(pushedValue), rewriter);
        }
        cachesMap[pushedValue] = info;

        otherWhileOp = cast<stablehlo::WhileOp>(info.popOp->getParentOp());
      }
    }

    // nothing to do
    if (updatedGradients.empty() && cachesMap.empty())
      return success();

    SmallVector<CacheInfo> caches;
    caches.reserve(cachesMap.size());
    for (auto &&[_, info] : cachesMap) {
      caches.push_back(info);
    }

    WhileLoopInfo info(whileOp);

    if (info.computeInfo().failed() || !info.isValid()) {
      return rewriter.notifyMatchFailure(
          op, "WhileOp does not have known iteration count for cache removal");
    }

    DenseMap<Value, SmallVector<Operation *>> updatedGradientUsers;

    // 1. Move enzyme.get outside the body if the variable is not used outside
    // the loop
    for (auto &it : *body) {
      Operation *op = &it;

      auto getOp = dyn_cast<enzyme::GetOp>(op);
      if (getOp && updatedGradients.contains(getOp.getGradient())) {
        updatedGradientUsers[getOp.getGradient()].push_back(getOp);
      } else if (auto setOp = dyn_cast<enzyme::SetOp>(op)) {
        updatedGradientUsers[setOp.getGradient()].push_back(setOp);
      }

      if (!getOp || updatedGradients.contains(getOp.getGradient()) ||
          isLoopLocal(getOp.getGradient()))
        continue;

      auto outerGet = enzyme::GetOp::create(
          rewriter, getOp->getLoc(),
          cast<enzyme::GradientType>(getOp.getResult().getType()).getBasetype(),
          getOp.getGradient());

      rewriter.replaceAllUsesWith(getOp.getResult(), outerGet.getResult());
      rewriter.eraseOp(getOp);
    }

    auto term = body->getTerminator();

    // 2. For gradients whose value are updated during the iterations, the new
    // values need to be passed as arguments to the body and gets should be
    // replaced with the corresponding new argument.
    SmallVector<Value> newOperands(whileOp.getOperands());
    for (auto grad : updatedGradients) {
      auto Ty = cast<enzyme::GradientType>(grad.getType()).getBasetype();
      auto outerGet = enzyme::GetOp::create(rewriter, grad.getLoc(), Ty, grad);

      newOperands.push_back(outerGet.getResult());
      auto newArg = body->addArgument(Ty, grad.getLoc());
      cond->addArgument(Ty, grad.getLoc());

      {
        OpBuilder::InsertionGuard guard(rewriter);
        // here we do a primitive form of mem2reg within the loop. We have a
        // sorted (by instruction number) list of all users of the instruction.
        Value val = newArg;
        for (auto user : updatedGradientUsers[grad]) {
          if (auto getOp = dyn_cast<enzyme::GetOp>(user)) {
            rewriter.replaceOp(getOp, val);
          } else {
            auto setOp = cast<enzyme::SetOp>(user);
            val = setOp.getValue();
            rewriter.eraseOp(setOp);
          }
        }

        term->insertOperands(term->getNumOperands(), ValueRange(val));
      }
    }

    // 3. For enzyme.cache, the iteration number needs to be known. Given a
    // while loop with N iterations. For each of these cache, generate a
    // batched tensor with N prepended. Cache pushes become
    // dynamic_update_slice and cache pops become dynamic_slice.
    //
    // When the limit is a runtime SSA value but its defining op carries an
    // `enzymexla.bounds` attribute (e.g. `min(constN, X)` annotated by the
    // checkpointing rewrite), use the upper bound as a static worst-case
    // trip count so the cache buffer can be statically shaped. Otherwise
    // the buffer would be `tensor<?x...>`, which XLA cannot translate.
    // Slots beyond the actual trip count are never read on the reverse
    // path, so over-allocation is safe.
    int64_t numIters;
    if (info.isConstant()) {
      numIters = info.getConstantNumIters();
    } else {
      numIters = ShapedType::kDynamic;
      if (info.isConstantStart() && info.isConstantStep() &&
          info.getConstantStep().value() > 0) {
        if (auto limitBounds = getBoundsFromIR(info.getLimit(), 64)) {
          int64_t startVal = info.getConstantStart().value();
          int64_t stepVal = info.getConstantStep().value();
          int64_t limitMax = limitBounds->second.getSExtValue();
          if (limitMax > startVal) {
            int64_t span = limitMax - startVal;
            numIters = (span + stepVal - 1) / stepVal; // ceil
          }
        }
      }
    }

    Value inductionVariable; // [0,..., N - 1] counter from within the loop

    if (matchPattern(info.getStart(), m_Zero()) && info.isStepOne()) {
      inductionVariable = body->getArgument(0);
    }

    // Stand-in for the reverse loop's counter while the min cut runs. The
    // counter itself can only be built in step 4 (the loop is rebuilt there),
    // but the min cut needs to know *now* that the forward induction variable
    // is available in reverse.
    //
    // Without this the induction variable is a block argument with no defining
    // op, so `minCutValues` makes it a flow source that some cut must separate
    // from the required ops. That is not merely an identity tape `tape[i] = i`:
    // the solver is handed an extra source, so the cut it returns is optimal
    // for the wrong graph, and values recomputable from the counter (indexed
    // reads, affine index arithmetic) look cuttable rather than free.
    //
    // enzyme.placeholder rather than a constant: it is Pure but opaque, so
    // nothing folds, CSEs or constant-propagates through it while the min cut
    // and its cloning run.
    enzyme::PlaceholderOp reverseIVPlaceholder = nullptr;

    // Run min cut partitioning to limit the amount of values to be cached.
    if (hasMinCut(whileOp) && caches.size()) {
      Block *forward = &whileOp.getBody().front();
      Block *reverse = &otherWhileOp.getBody().front();
      Operation *lastFwd = nullptr;
      IRMapping fwdrevmap;
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(reverse);
      if (inductionVariable) {
        reverseIVPlaceholder = enzyme::PlaceholderOp::create(
            rewriter, whileOp->getLoc(), inductionVariable.getType());
        fwdrevmap.map(inductionVariable, reverseIVPlaceholder.getResult());
      }
      mlir::enzyme::minCutCache(forward, reverse, caches, rewriter, fwdrevmap,
                                lastFwd);
    }

    Value itersV = nullptr;
    Value pushZero = nullptr;

    for (auto &cinfo : caches) {
      Value cache = cinfo.initOp.getResult();

      // push does not depend on a value inside the loop, we can hoist the
      // push/pop before the for loops.
      if (cinfo.pushedValue().getParentRegion() != &whileOp.getBody()) {
        auto newPush = enzyme::PushOp::create(rewriter, cache.getLoc(), cache,
                                              cinfo.pushedValue());
        rewriter.eraseOp(cinfo.pushOp);
        cinfo.pushOp = newPush;

        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPoint(cinfo.popOp->getParentOp());

          auto popVal = cinfo.popOp.getResult();
          auto newPop = enzyme::PopOp::create(rewriter, cache.getLoc(),
                                              popVal.getType(), cache);
          rewriter.replaceAllUsesWith(popVal, newPop.getResult());
          rewriter.eraseOp(cinfo.popOp);
          cinfo.popOp = newPop;
        }

        continue;
      }

      if (!inductionVariable) {
        return rewriter.notifyMatchFailure(
            op, "WhileOp does not have induction variable for cache removal");
      }

      if (!pushZero)
        pushZero =
            makeZero(rewriter, whileOp->getLoc(), inductionVariable.getType());

      ShapedType newType;

      if (auto TT = dyn_cast<TensorType>(cinfo.cachedType())) {
        SmallVector<int64_t> newShape;
        newShape.push_back(numIters);
        newShape.append(TT.getShape().begin(), TT.getShape().end());
        newType = TT.clone(newShape);
      } else {
        newType = RankedTensorType::get({numIters}, cinfo.cachedType());
      }

      Value initValue;
      // Use a static null value whenever the cache buffer is fully shaped
      // (either because the loop is constant, or because bounds analysis
      // recovered a static `numIters` above). Only fall back to
      // `tensor.empty + dynamic_pad` when the shape genuinely has dynamic
      // dims — XLA cannot translate `dynamic_pad`.
      if (numIters != ShapedType::kDynamic) {
        initValue = makeZero(rewriter, cinfo.initOp->getLoc(), newType);
      } else {
        if (!itersV)
          itersV = info.getNumIters(rewriter);
        SmallVector<int64_t> zeros = llvm::to_vector(newType.getShape());
        for (auto &v : zeros) {
          if (v == ShapedType::kDynamic)
            v = 0;
        }
        auto op =
            makeZero(rewriter, cinfo.initOp->getLoc(),
                     RankedTensorType::get(zeros, newType.getElementType()));

        auto zeroOp = makeZero(rewriter, cinfo.initOp->getLoc(),
                               RankedTensorType::get(ArrayRef<int64_t>(),
                                                     newType.getElementType()));

        auto zeroInt = stablehlo::ConstantOp::create(
            rewriter, cinfo.initOp->getLoc(), itersV.getType(),
            cast<ElementsAttr>(makeAttr(itersV.getType(), 0)));

        auto ST = RankedTensorType::get(
            zeros.size(),
            cast<RankedTensorType>(itersV.getType()).getElementType());
        auto starts =
            stablehlo::ConstantOp::create(rewriter, cinfo.initOp->getLoc(), ST,
                                          cast<ElementsAttr>(makeAttr(ST, 0)));
        auto ints = starts;

        int64_t padStart[] = {0};
        int64_t padEnd[] = {(int64_t)zeros.size() - 1};
        auto iterRS = stablehlo::ReshapeOp::create(
            rewriter, cinfo.initOp->getLoc(),
            RankedTensorType::get(
                {1}, cast<TensorType>(itersV.getType()).getElementType()),
            itersV);
        Value ends = stablehlo::PadOp::create(rewriter, cinfo.initOp->getLoc(),
                                              starts.getType(), iterRS, zeroInt,
                                              padStart, padEnd, padStart);

        initValue = stablehlo::DynamicPadOp::create(
            rewriter, cinfo.initOp->getLoc(), newType, op, zeroOp, starts, ends,
            ints);
      }

      newOperands.push_back(initValue);

      auto cacheValue = body->addArgument(newType, cinfo.pushOp->getLoc());
      cond->addArgument(newType, cinfo.pushOp->getLoc());

      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(cinfo.pushOp);

        Value newCacheValue;
        if (auto TT = dyn_cast<TensorType>(cinfo.cachedType())) {
          auto shape = TT.getShape();

          SmallVector<Value> startIndices(shape.size() + 1, pushZero);
          startIndices[0] = inductionVariable;

          SmallVector<int64_t> updateShape;
          updateShape.push_back(1);
          updateShape.append(shape.begin(), shape.end());
          Value reshapedUpdate = stablehlo::ReshapeOp::create(
              rewriter, cinfo.pushOp->getLoc(), TT.clone(updateShape),
              cinfo.pushOp.getValue());

          newCacheValue = stablehlo::DynamicUpdateSliceOp::create(
              rewriter, cinfo.pushOp->getLoc(), cacheValue, reshapedUpdate,
              startIndices);
        } else {
          assert(false && "todo");
          // newCacheValue = tensor::InsertOp::create(rewriter,
          //     info.pushOp->getLoc(), info.pushOp.getValue(), cacheValue,
          //     inductionVariable);
        }

        term->insertOperands(term->getNumOperands(), ValueRange(newCacheValue));
      }
    }

    auto numInitArgs = whileOp->getNumOperands();
    auto newWhile =
        stablehlo::WhileOp::create(rewriter, op->getLoc(), newOperands);

    newWhile.getCond().takeBody(whileOp.getCond());
    newWhile.getBody().takeBody(whileOp.getBody());

    unsigned resultIdx = numInitArgs;
    for (auto grad : updatedGradients) {
      // set the updated gradient after the new for op.
      OpBuilder::InsertionGuard guard(rewriter);
      enzyme::SetOp::create(rewriter, grad.getLoc(), grad,
                            newWhile->getResult(resultIdx));
      ++resultIdx;
    }

    for (auto &&[res, newRes] :
         llvm::zip(whileOp->getResults(), newWhile->getResults())) {
      rewriter.replaceAllUsesWith(res, newRes);
    }

    // 4. On the other while op (the one containing the pops), we add an
    // induction variable and replace pops with slice from the tensor version
    // of the cache.
    // The counter is needed either to index the caches, or because the min cut
    // recomputed something from the induction variable and left uses of the
    // placeholder behind. `minCutCache` clears `caches` when every push was
    // hoisted out of the loop, so the second condition is not implied by the
    // first.
    if (inductionVariable &&
        (caches.size() != 0 ||
         (reverseIVPlaceholder && !reverseIVPlaceholder->use_empty()))) {
      if (isa<BlockArgument>(inductionVariable) &&
          cast<BlockArgument>(inductionVariable).getArgNumber() != 0)
        resultIdx++;

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(otherWhileOp);
      SmallVector<Value> operands(otherWhileOp->getOperands().begin(),
                                  otherWhileOp->getOperands().end());
      if (info.isConstant()) {
        operands.push_back(
            makeI64Constant(otherWhileOp->getLoc(), rewriter, numIters - 1));
      } else {
        if (!itersV)
          itersV = info.getNumIters(rewriter);
        auto one = stablehlo::ConstantOp::create(
            rewriter, otherWhileOp->getLoc(), itersV.getType(),
            cast<ElementsAttr>(makeAttr(itersV.getType(), 1)));
        auto sub = stablehlo::SubtractOp::create(
            rewriter, otherWhileOp->getLoc(), itersV, one);
        operands.push_back(sub);
      }

      Block *otherBody = &otherWhileOp.getBody().front();
      Block *otherCond = &otherWhileOp.getCond().front();
      Value otherInductionVariable = otherBody->addArgument(
          operands.back().getType(), otherWhileOp->getLoc());
      otherCond->addArgument(otherInductionVariable.getType(),
                             otherWhileOp->getLoc());
      auto otherTerm = otherBody->getTerminator();

      // Now that the real counter exists, retire the placeholder the min cut
      // was seeded with.
      if (reverseIVPlaceholder) {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(otherBody);
        Value real = otherInductionVariable;
        if (real.getType() != reverseIVPlaceholder.getType())
          real = stablehlo::ConvertOp::create(rewriter, otherWhileOp->getLoc(),
                                              reverseIVPlaceholder.getType(),
                                              real);
        rewriter.replaceOp(reverseIVPlaceholder, real);
        reverseIVPlaceholder = nullptr;
      }

      rewriter.setInsertionPoint(otherTerm);

      otherInductionVariable =
          stablehlo::SubtractOp::create(
              rewriter, otherWhileOp->getLoc(), otherInductionVariable,
              stablehlo::ConstantOp::create(
                  rewriter, otherWhileOp->getLoc(),
                  otherInductionVariable.getType(),
                  cast<ElementsAttr>(
                      makeAttr(otherInductionVariable.getType(), 1))))
              .getResult();
      otherTerm->insertOperands(otherTerm->getNumOperands(),
                                ValueRange(otherInductionVariable));

      rewriter.setInsertionPoint(otherWhileOp);
      auto newOtherWhileOp = stablehlo::WhileOp::create(
          rewriter, otherWhileOp->getLoc(), operands);

      for (auto &&[res, newRes] : llvm::zip(otherWhileOp->getResults(),
                                            newOtherWhileOp->getResults())) {
        rewriter.replaceAllUsesWith(res, newRes);
      }
      newOtherWhileOp.getCond().takeBody(otherWhileOp.getCond());
      newOtherWhileOp.getBody().takeBody(otherWhileOp.getBody());

      rewriter.eraseOp(otherWhileOp);
      otherWhileOp = newOtherWhileOp;
    } else if (reverseIVPlaceholder) {
      // No counter was built, so nothing may still refer to the stand-in.
      assert(reverseIVPlaceholder->use_empty() &&
             "reverse induction placeholder outlived the counter that would "
             "have replaced it");
      rewriter.eraseOp(reverseIVPlaceholder);
      reverseIVPlaceholder = nullptr;
    }

    // 5. Finally, replace pops with slices.
    Value popZero = nullptr;
    for (auto &info : caches) {
      if (info.pushedValue().getParentRegion() != &newWhile.getBody())
        continue;

      Value cache = info.initOp.getResult();

      auto newType =
          cast<ShapedType>(cast<AutoDiffTypeInterface>(info.cachedType())
                               .getShadowType(numIters));
      // Must match step 3: use 1D cache type for scalar so dynamic_update_slice
      // is valid.
      if (newType.getRank() == 0) {
        newType = RankedTensorType::get({numIters}, newType.getElementType());
      }
      enzyme::InitOp newInit = ({
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(info.initOp);

        enzyme::InitOp::create(
            rewriter, info.initOp->getLoc(),
            enzyme::CacheType::get(cache.getContext(), newType));
      });
      info.pushOp = ({
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfter(newWhile);
        auto newPush = enzyme::PushOp::create(rewriter, cache.getLoc(),
                                              newInit.getResult(),
                                              newWhile->getResult(resultIdx));
        rewriter.eraseOp(info.pushOp);
        newPush;
      });

      resultIdx++;

      {
        OpBuilder::InsertionGuard guard(rewriter);

        rewriter.setInsertionPoint(otherWhileOp);

        auto popNewValue = enzyme::PopOp::create(rewriter, info.popOp->getLoc(),
                                                 newType, newInit.getResult());

        Block *popBody = &otherWhileOp.getBody().front();
        Value newInductionVariable =
            popBody->getArgument(popBody->getNumArguments() - 1);
        if (!popZero)
          popZero = makeZero(rewriter, otherWhileOp->getLoc(),
                             newInductionVariable.getType());

        rewriter.setInsertionPoint(info.popOp);

        Value popValue;
        if (auto TT = dyn_cast<TensorType>(info.cachedType())) {
          auto shape = TT.getShape();
          SmallVector<Value> startIndices(shape.size() + 1, popZero);
          startIndices[0] = newInductionVariable;
          SmallVector<int64_t> sliceSizes;
          sliceSizes.reserve(shape.size() + 1);
          sliceSizes.push_back(1);
          sliceSizes.append(shape.begin(), shape.end());

          popValue = stablehlo::DynamicSliceOp::create(
              rewriter, info.popOp->getLoc(), TT.clone(sliceSizes), popNewValue,
              startIndices, sliceSizes);
          popValue = stablehlo::ReshapeOp::create(
              rewriter, info.popOp->getLoc(), TT, popValue);
        } else {
          assert(false && "todo");
          // popValue = tensor.extract(%popNewValue)
        }

        rewriter.replaceAllUsesWith(info.popOp, popValue);
        rewriter.eraseOp(info.popOp);
      }
    }

    rewriter.eraseOp(whileOp);

    return success();
  }
};

struct IfOpEnzymeOpsRemover
    : public EnzymeOpsRemoverOpInterface::ExternalModel<IfOpEnzymeOpsRemover,
                                                        stablehlo::IfOp> {
  LogicalResult removeEnzymeOps(Operation *op,
                                PatternRewriter &rewriter) const {
    // Gradients:
    //
    //  For each set in a branch, we instead set after the if by using the
    //  return value.
    //
    //  if %pred {
    //    enzyme.set %grad, %2
    //  } else {
    //  }
    //
    //  %0 = enzyme.get %grad
    //  %1 = if %pred {
    //    return %2
    //  } else {
    //    return %0
    //  }
    //  enzyme.set %grad, %1
    //
    //  For each get in a branch, we get before and use that instead of the
    //  get.

    // Caches:
    //
    // For each push, push after the if instead add a dummy value in the other
    // branch.
    //
    // For each pop in the reverse if, pop before the if instead of inside a
    // branch.

    auto ifOp = cast<stablehlo::IfOp>(op);

    Block *trueBlock = &ifOp.getTrueBranch().front(),
          *falseBlock = &ifOp.getFalseBranch().front();

    // Gradients whose value is set in either branches.
    llvm::SetVector<Value> gradients;

    // We assume pushes are exclusive.
    llvm::MapVector<Value, CacheInfo> pushedCaches;

    // Grad to value
    IRMapping trueMapping, falseMapping;

    removalBlockExplore(trueBlock, trueMapping, rewriter, gradients,
                        pushedCaches);
    removalBlockExplore(falseBlock, falseMapping, rewriter, gradients,
                        pushedCaches);

    if (gradients.empty() && pushedCaches.empty())
      return success();

    Operation *trueTerm = trueBlock->getTerminator();
    Operation *falseTerm = falseBlock->getTerminator();

    for (auto grad : gradients) {
      auto trueValue = trueMapping.lookupOrNull(grad);
      if (!trueValue) {
        trueValue = enzyme::GetOp::create(
            rewriter, grad.getLoc(),
            cast<enzyme::GradientType>(grad.getType()).getBasetype(), grad);
      }
      trueTerm->insertOperands(trueTerm->getNumOperands(),
                               ValueRange(trueValue));

      auto falseValue = falseMapping.lookupOrNull(grad);
      if (!falseValue) {
        falseValue = enzyme::GetOp::create(
            rewriter, grad.getLoc(),
            cast<enzyme::GradientType>(grad.getType()).getBasetype(), grad);
      }
      falseTerm->insertOperands(falseTerm->getNumOperands(),
                                ValueRange(falseValue));
    }

    for (auto &[pushedValue, info] : pushedCaches) {
      Value dummy =
          makeZero(rewriter, pushedValue.getLoc(), pushedValue.getType());

      Value trueValue =
          pushedValue.getParentBlock() == trueBlock ? pushedValue : dummy;
      Value falseValue =
          pushedValue.getParentBlock() == falseBlock ? pushedValue : dummy;

      trueTerm->insertOperands(trueTerm->getNumOperands(),
                               ValueRange(trueValue));
      falseTerm->insertOperands(falseTerm->getNumOperands(),
                                ValueRange(falseValue));
    }

    auto newIf = stablehlo::IfOp::create(
        rewriter, ifOp->getLoc(), trueTerm->getOperandTypes(), ifOp.getPred());
    newIf.getTrueBranch().takeBody(ifOp.getTrueBranch());
    newIf.getFalseBranch().takeBody(ifOp.getFalseBranch());

    size_t idx = ifOp->getNumResults();
    for (auto grad : gradients) {
      enzyme::SetOp::create(rewriter, grad.getLoc(), grad,
                            newIf->getResult(idx));
      idx++;
    }

    for (auto &[pushedValue, info] : pushedCaches) {
      enzyme::PushOp::create(rewriter, info.pushOp->getLoc(),
                             info.initOp.getResult(), newIf->getResult(idx));
      rewriter.eraseOp(info.pushOp);

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(info.popOp->getParentOp());

      auto newPop = enzyme::PopOp::create(rewriter, info.popOp->getLoc(),
                                          info.popOp.getResult().getType(),
                                          info.popOp.getCache());
      rewriter.replaceAllUsesWith(info.popOp.getResult(), newPop);
      rewriter.eraseOp(info.popOp);

      idx++;
    }

    rewriter.replaceAllUsesWith(
        ifOp->getResults(),
        newIf->getResults().slice(0, ifOp->getNumResults()));
    rewriter.eraseOp(ifOp);

    return success();
  }
};

struct CaseOpEnzymeOpsRemover
    : public EnzymeOpsRemoverOpInterface::ExternalModel<CaseOpEnzymeOpsRemover,
                                                        stablehlo::CaseOp> {
  LogicalResult removeEnzymeOps(Operation *op,
                                PatternRewriter &rewriter) const {

    auto caseOp = cast<stablehlo::CaseOp>(op);

    llvm::SetVector<Value> gradients;
    llvm::MapVector<Value, CacheInfo> pushedCaches;

    SmallVector<Block *> blocks;
    SmallVector<IRMapping> mappings;
    for (auto &reg : caseOp->getRegions()) {
      blocks.push_back(&reg.front());
      mappings.emplace_back();
      removalBlockExplore(blocks.back(), mappings.back(), rewriter, gradients,
                          pushedCaches);
    }

    if (gradients.empty() && pushedCaches.empty())
      return success();

    SmallVector<Operation *> terminators;
    for (Block *bb : blocks) {
      terminators.push_back(bb->getTerminator());
    }

    for (auto grad : gradients) {
      for (auto &&[mapping, term] : llvm::zip(mappings, terminators)) {
        auto mappingValue = mapping.lookupOrNull(grad);
        if (!mappingValue) {
          mappingValue = enzyme::GetOp::create(
              rewriter, grad.getLoc(),
              cast<enzyme::GradientType>(grad.getType()).getBasetype(), grad);
        }
        term->insertOperands(term->getNumOperands(), ValueRange(mappingValue));
      }
    }

    for (auto &[pushedValue, info] : pushedCaches) {
      Value dummy =
          makeZero(rewriter, pushedValue.getLoc(), pushedValue.getType());
      for (auto &&[bb, term] : llvm::zip(blocks, terminators)) {
        Value branchValue =
            pushedValue.getParentBlock() == bb ? pushedValue : dummy;
        term->insertOperands(term->getNumOperands(), ValueRange(branchValue));
      }
    }

    auto newCase = stablehlo::CaseOp::create(rewriter, caseOp->getLoc(),
                                             terminators[0]->getOperandTypes(),
                                             caseOp.getIndex(), blocks.size());
    for (auto &&[oldReg, newReg] :
         llvm::zip(caseOp->getRegions(), newCase->getRegions()))
      newReg.takeBody(oldReg);

    size_t idx = caseOp->getNumResults();
    for (auto grad : gradients) {
      enzyme::SetOp::create(rewriter, grad.getLoc(), grad,
                            newCase->getResult(idx));
      idx++;
    }

    for (auto &[pushedValue, info] : pushedCaches) {
      enzyme::PushOp::create(rewriter, info.pushOp->getLoc(),
                             info.initOp.getResult(), newCase->getResult(idx));
      rewriter.eraseOp(info.pushOp);

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(info.popOp->getParentOp());

      auto newPop = enzyme::PopOp::create(rewriter, info.popOp->getLoc(),
                                          info.popOp.getResult().getType(),
                                          info.popOp.getCache());
      rewriter.replaceAllUsesWith(info.popOp.getResult(), newPop);
      rewriter.eraseOp(info.popOp);

      idx++;
    }

    rewriter.replaceAllUsesWith(
        caseOp->getResults(),
        newCase->getResults().slice(0, caseOp->getNumResults()));
    rewriter.eraseOp(caseOp);

    return success();
  }
};

class TokenTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<TokenTypeInterface,
                                                  stablehlo::TokenType> {
public:
  Attribute createNullAttr(Type self) const { return {}; }

  Value createNullValue(Type self, OpBuilder &builder, Location loc) const {
    return stablehlo::AfterAllOp::create(builder, loc, ValueRange());
  }

  Value createAddOp(Type self, OpBuilder &builder, Location loc, Value a,
                    Value b) const {
    llvm_unreachable("tokens are never accumulated");
  }

  Value createConjOp(Type self, OpBuilder &builder, Location loc,
                     Value a) const {
    return a;
  }

  Type getShadowType(Type self, int64_t width) const {
    assert(width == 1 && "tokens cannot be batched");
    return self;
  }

  bool isMutable(Type self) const { return false; }

  LogicalResult zeroInPlace(Type self, OpBuilder &builder, Location loc,
                            Value val) const {
    return failure();
  }

  bool isZero(Type self, Value val) const { return false; }
  bool isZeroAttr(Type self, Attribute attr) const { return false; }
};

static bool isHLOValueType(Type type) {
  return isa<RankedTensorType, stablehlo::TokenType>(type);
}

struct WhileOpPromotableRegion
    : public PromotableRegionOpInterface::ExternalModel<WhileOpPromotableRegion,
                                                        WhileOp> {
  bool isRegionPromotable(Operation *op, const MemorySlot &slot, Region *region,
                          bool hasValueStores) const {
    if (!hasValueStores)
      return true;

    return region == &cast<WhileOp>(op).getBody() &&
           isHLOValueType(slot.valueType);
  }

  void setupPromotion(
      Operation *op, const MemorySlot &slot, Value reachingDef,
      bool hasValueStores,
      llvm::SmallMapVector<Region *, Value, 2> &regionsToProcess) const {
    auto whileOp = cast<WhileOp>(op);
    Region &condRegion = whileOp.getCond();
    Region &bodyRegion = whileOp.getBody();
    if (!hasValueStores) {
      regionsToProcess.insert({&condRegion, reachingDef});
      regionsToProcess.insert({&bodyRegion, reachingDef});
      return;
    }

    whileOp.getOperandMutable().append(reachingDef);

    condRegion.addArgument(slot.valueType, slot.ptr.getLoc());
    regionsToProcess.insert({&condRegion, condRegion.getArguments().back()});

    bodyRegion.addArgument(slot.valueType, slot.ptr.getLoc());
    regionsToProcess.insert({&bodyRegion, bodyRegion.getArguments().back()});
  }

  Value
  finalizePromotion(Operation *op, const MemorySlot &slot, Value reachingDef,
                    bool hasValueStores,
                    const llvm::DenseMap<Block *, Value> &reachingAtBlockEnd,
                    OpBuilder &builder) const {
    if (!hasValueStores)
      return reachingDef;

    auto whileOp = cast<WhileOp>(op);
    Region &bodyRegion = whileOp.getBody();
    memoryslot::updateTerminator(&bodyRegion.front(),
                                 bodyRegion.getArguments().back(),
                                 reachingAtBlockEnd);

    SmallVector<Type> resultTypes(op->getResultTypes());
    resultTypes.push_back(slot.valueType);

    IRRewriter rewriter(builder);
    Operation *newOp =
        memoryslot::replaceWithNewResults(rewriter, op, resultTypes);
    return newOp->getResults().back();
  }
};

template <typename OpTy>
struct BranchOpPromotableRegion
    : public PromotableRegionOpInterface::ExternalModel<
          BranchOpPromotableRegion<OpTy>, OpTy> {
  bool isRegionPromotable(Operation *op, const MemorySlot &slot, Region *region,
                          bool hasValueStores) const {
    return !hasValueStores || isHLOValueType(slot.valueType);
  }

  void setupPromotion(
      Operation *op, const MemorySlot &slot, Value reachingDef,
      bool hasValueStores,
      llvm::SmallMapVector<Region *, Value, 2> &regionsToProcess) const {
    for (Region &region : op->getRegions())
      regionsToProcess.insert({&region, reachingDef});
  }

  Value
  finalizePromotion(Operation *op, const MemorySlot &slot, Value reachingDef,
                    bool hasValueStores,
                    const llvm::DenseMap<Block *, Value> &reachingAtBlockEnd,
                    OpBuilder &builder) const {
    if (!hasValueStores)
      return reachingDef;

    for (Region &region : op->getRegions())
      memoryslot::updateTerminator(&region.front(), reachingDef,
                                   reachingAtBlockEnd);

    SmallVector<Type> resultTypes(op->getResultTypes());
    resultTypes.push_back(slot.valueType);

    IRRewriter rewriter(builder);
    Operation *newOp =
        memoryslot::replaceWithNewResults(rewriter, op, resultTypes);
    return newOp->getResults().back();
  }
};

struct SHLOReduceOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOReduceOpBatchInterface,
                                             ReduceOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    SmallVector<Type> resultTypes(src->getResultTypes().begin(),
                                  src->getResultTypes().end());
    for (auto &Ty : resultTypes) {
      auto T = cast<TensorType>(Ty);
      SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
      shape.append(T.getShape().begin(), T.getShape().end());
      Ty = T.clone(shape);
    }

    stablehlo::ReduceOp reduceOp = cast<stablehlo::ReduceOp>(src);
    if (!reduceOp)
      return failure();

    // Remap the operands
    SmallVector<Value, 8> newReduceInputs;
    newReduceInputs.reserve(reduceOp.getInputs().size());
    for (auto opValue : reduceOp.getInputs())
      newReduceInputs.push_back(mapper.lookup(opValue));

    SmallVector<Value, 8> newReduceInits;
    newReduceInits.reserve(reduceOp.getInitValues().size());
    for (auto opValue : reduceOp.getInitValues()) {
      auto batchedInit = mapper.lookup(opValue);
      auto scalarInit = getScalarValue(batchedInit.getDefiningOp(), builder);
      if (!scalarInit) {
        // TODO: we need to support broadcasting inits, or do we?
        src->emitError("Unsupported reduce init for batched reduce");
        return failure();
      }
      newReduceInits.push_back(scalarInit);
    }

    SmallVector<int64_t> reduceDims = llvm::to_vector(reduceOp.getDimensions());
    for (int i = 0; i < reduceDims.size(); i++) {
      reduceDims[i] += batchSizes.size();
    }

    auto newReduceOp = stablehlo::ReduceOp::create(builder, src->getLoc(),
                                                   resultTypes, newReduceInputs,
                                                   newReduceInits, reduceDims);

    IRMapping regionMapper;
    Block &oldBlock = reduceOp.getRegion().front();
    for (Operation &op : oldBlock.getOperations()) {
      for (Value operand : op.getOperands()) {
        // If operand is defined outside the region and not yet mapped
        if (operand.getParentRegion() != &reduceOp.getRegion() &&
            !regionMapper.contains(operand)) {
          if (matchPattern(operand, m_Constant())) {
            Operation *definingOp = operand.getDefiningOp();
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPoint(newReduceOp);
            auto clonedOp = builder.clone(*definingOp);
            regionMapper.map(operand, clonedOp->getResult(0));
          } else {
            src->emitError("Currently we don't support non-constants in reduce "
                           "body that are external to the region");
            return failure();
          }
        }
      }
    }
    reduceOp.getRegion().cloneInto(&newReduceOp.getRegion(), regionMapper);

    for (int i = 0; i < reduceOp.getResults().size(); i++) {
      mapper.map(src->getResult(i), newReduceOp.getResult(i));
    }
    return success();
  }
};

struct SHLOReduceWindowOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOReduceWindowOpBatchInterface,
                                             ReduceWindowOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    SmallVector<Type> resultTypes(src->getResultTypes().begin(),
                                  src->getResultTypes().end());
    for (auto &Ty : resultTypes) {
      auto T = cast<TensorType>(Ty);
      SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
      shape.append(T.getShape().begin(), T.getShape().end());
      Ty = T.clone(shape);
    }

    stablehlo::ReduceWindowOp reduceWindowOp =
        cast<stablehlo::ReduceWindowOp>(src);
    if (!reduceWindowOp)
      return failure();

    // Remap the operands
    SmallVector<Value, 8> newReduceWindowInputs;
    newReduceWindowInputs.reserve(reduceWindowOp.getInputs().size());
    for (auto opValue : reduceWindowOp.getInputs())
      newReduceWindowInputs.push_back(mapper.lookup(opValue));

    // The init value would have been batched already, we need to slice it.
    // Constant Folding will fix it up later.
    SmallVector<Value, 8> newReduceWindowInits;
    newReduceWindowInits.reserve(reduceWindowOp.getInitValues().size());
    for (auto opValue : reduceWindowOp.getInitValues()) {
      auto batchedInit = mapper.lookup(opValue);
      auto scalarInit = getScalarValue(batchedInit.getDefiningOp(), builder);
      if (!scalarInit) {
        src->emitError(
            "Unsupported reduce window init for batched reduce window");
        // TODO: we need to support broadcasting inits, or do we?
        return failure();
      }
      newReduceWindowInits.push_back(scalarInit);
    }

    SmallVector<int64_t> windowDims(batchSizes.size(), 1);
    windowDims.append(reduceWindowOp.getWindowDimensions().begin(),
                      reduceWindowOp.getWindowDimensions().end());

    DenseI64ArrayAttr windowStridesAttr;
    if (reduceWindowOp.getWindowStrides()) {
      SmallVector<int64_t> windowStrides(batchSizes.size(), 1);
      windowStrides.append(reduceWindowOp.getWindowStrides()->begin(),
                           reduceWindowOp.getWindowStrides()->end());
      windowStridesAttr = builder.getDenseI64ArrayAttr(windowStrides);
    }

    DenseI64ArrayAttr baseDilationsAttr;
    if (reduceWindowOp.getBaseDilations()) {
      SmallVector<int64_t> baseDilations(batchSizes.size(), 1);
      baseDilations.append(reduceWindowOp.getBaseDilations()->begin(),
                           reduceWindowOp.getBaseDilations()->end());
      baseDilationsAttr = builder.getDenseI64ArrayAttr(baseDilations);
    }

    DenseI64ArrayAttr windowDilationsAttr;
    if (reduceWindowOp.getWindowDilations()) {
      SmallVector<int64_t> windowDilations(batchSizes.size(), 1);
      windowDilations.append(reduceWindowOp.getWindowDilations()->begin(),
                             reduceWindowOp.getWindowDilations()->end());
      windowDilationsAttr = builder.getDenseI64ArrayAttr(windowDilations);
    }

    DenseIntElementsAttr newPaddingAttr;
    if (reduceWindowOp.getPadding()) {
      auto paddingOriginal =
          llvm::to_vector(reduceWindowOp.getPadding()->getValues<int64_t>());
      auto paddingType = RankedTensorType::get(
          {static_cast<int64_t>(batchSizes.size() + paddingOriginal.size() / 2),
           2},
          builder.getI64Type());

      SmallVector<int64_t> newPadding(2 * batchSizes.size(), 0);
      newPadding.append(paddingOriginal.begin(), paddingOriginal.end());
      newPaddingAttr = mlir::DenseIntElementsAttr::get(paddingType, newPadding);
    }

    auto newReduceWindowOp = stablehlo::ReduceWindowOp::create(
        builder, src->getLoc(), resultTypes, newReduceWindowInputs,
        newReduceWindowInits, windowDims, windowStridesAttr, baseDilationsAttr,
        windowDilationsAttr, newPaddingAttr);

    IRMapping regionMapper;
    reduceWindowOp.getRegion().cloneInto(&newReduceWindowOp.getRegion(),
                                         regionMapper);

    for (int i = 0; i < reduceWindowOp.getResults().size(); i++) {
      mapper.map(src->getResult(i), newReduceWindowOp.getResult(i));
    }
    return success();
  }
};

struct SHLODotGeneralOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLODotGeneralOpBatchInterface,
                                             DotGeneralOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<DotGeneralOp>(src);
    auto dimensionNumbers = op.getDotDimensionNumbers();

    SmallVector<int64_t> lhsBatchingDimensions, rhsBatchingDimensions,
        lhsContractingDimensions, rhsContractingDimensions;

    for (int i = 0; i < batchSizes.size(); i++) {
      lhsBatchingDimensions.push_back(i);
      rhsBatchingDimensions.push_back(i);
    }
    for (auto &dim : dimensionNumbers.getLhsBatchingDimensions()) {
      lhsBatchingDimensions.push_back(dim + batchSizes.size());
    }
    for (auto &dim : dimensionNumbers.getRhsBatchingDimensions()) {
      rhsBatchingDimensions.push_back(dim + batchSizes.size());
    }

    for (auto &dim : dimensionNumbers.getLhsContractingDimensions()) {
      lhsContractingDimensions.push_back(dim + batchSizes.size());
    }
    for (auto &dim : dimensionNumbers.getRhsContractingDimensions()) {
      rhsContractingDimensions.push_back(dim + batchSizes.size());
    }

    auto dotDimsAttr = stablehlo::DotDimensionNumbersAttr::get(
        op.getContext(), lhsBatchingDimensions, rhsBatchingDimensions,
        lhsContractingDimensions, rhsContractingDimensions);

    SmallVector<int64_t> resultShape;
    resultShape.reserve(op.getType().getShape().size() + batchSizes.size());
    for (auto &dim : batchSizes) {
      resultShape.push_back(dim);
    }
    for (auto &dim : op.getType().getShape()) {
      resultShape.push_back(dim);
    }

    auto dotOp = stablehlo::DotGeneralOp::create(
        builder, op.getLoc(),
        RankedTensorType::get(resultShape, op.getType().getElementType()),
        mapper.lookup(op.getLhs()), mapper.lookup(op.getRhs()), dotDimsAttr,
        op.getPrecisionConfigAttr(), op.getAlgorithmAttr());

    mapper.map(src->getResult(0), dotOp->getResult(0));
    return success();
  }
};

struct SHLOBroadcastInDimOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOBroadcastInDimOpBatchInterface,
                                             BroadcastInDimOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<BroadcastInDimOp>(src);
    auto resultType = op.getType();

    SmallVector<int64_t> bcastDims;
    for (int i = 0; i < batchSizes.size(); i++) {
      bcastDims.push_back(i);
    }
    for (auto &dim : op.getBroadcastDimensions()) {
      bcastDims.push_back(dim + batchSizes.size());
    }

    SmallVector<int64_t> resultShape;
    resultShape.reserve(resultType.getShape().size() + batchSizes.size());
    for (auto &dim : batchSizes) {
      resultShape.push_back(dim);
    }
    for (auto &dim : resultType.getShape()) {
      resultShape.push_back(dim);
    }

    auto bcastOp = stablehlo::BroadcastInDimOp::create(
        builder, op.getLoc(),
        RankedTensorType::get(resultShape, resultType.getElementType()),
        mapper.lookup(op.getOperand()),
        builder.getDenseI64ArrayAttr(bcastDims));

    mapper.map(src->getResult(0), bcastOp->getResult(0));
    return success();
  }
};

struct SHLOConcatenateOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOConcatenateOpBatchInterface,
                                             stablehlo::ConcatenateOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::ConcatenateOp>(src);

    SmallVector<Value> newInputs;
    for (auto input : op.getInputs()) {
      newInputs.push_back(mapper.lookup(input));
    }

    auto newConcatOp = stablehlo::ConcatenateOp::create(
        builder, op.getLoc(), ValueRange(newInputs),
        op.getDimension() + batchSizes.size());

    mapper.map(src->getResult(0), newConcatOp->getResult(0));
    return success();
  }
};

struct SHLOGatherOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOGatherOpBatchInterface,
                                             stablehlo::GatherOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::GatherOp>(src);

    auto newOperand = mapper.lookup(op.getOperand());
    auto newStartIndices = mapper.lookup(op.getStartIndices());

    SmallVector<int64_t> newOffsetDims, newCollapsedSliceDims,
        newOperandBatchingDims, newStartIndicesBatchingDims, newStartIndexMap,
        newSliceSizes;
    int64_t nBatch = batchSizes.size();

    auto oldGatherDimensionNumbers = op.getDimensionNumbers();

    for (auto offsetDim : oldGatherDimensionNumbers.getOffsetDims())
      newOffsetDims.push_back(offsetDim + nBatch);
    for (auto collapsedSliceDim :
         oldGatherDimensionNumbers.getCollapsedSliceDims())
      newCollapsedSliceDims.push_back(collapsedSliceDim + nBatch);

    for (int64_t i = 0; i < nBatch; i++) {
      newOperandBatchingDims.push_back(i);
      newStartIndicesBatchingDims.push_back(i);
    }
    for (auto operandBatchingDim :
         oldGatherDimensionNumbers.getOperandBatchingDims())
      newOperandBatchingDims.push_back(operandBatchingDim + nBatch);
    for (auto startIndicesBatchingDim :
         oldGatherDimensionNumbers.getStartIndicesBatchingDims())
      newStartIndicesBatchingDims.push_back(startIndicesBatchingDim + nBatch);
    for (auto startIndexMap : oldGatherDimensionNumbers.getStartIndexMap())
      newStartIndexMap.push_back(startIndexMap + nBatch);

    auto newIndexVectorDim =
        oldGatherDimensionNumbers.getIndexVectorDim() + nBatch;

    auto gatherDims = stablehlo::GatherDimensionNumbersAttr::get(
        op.getContext(), newOffsetDims, newCollapsedSliceDims,
        newOperandBatchingDims, newStartIndicesBatchingDims, newStartIndexMap,
        newIndexVectorDim);

    for (int64_t i = 0; i < nBatch; i++)
      newSliceSizes.push_back(1);
    for (auto sliceSize : op.getSliceSizes())
      newSliceSizes.push_back(sliceSize);

    auto newGatherOp =
        stablehlo::GatherOp::create(builder, op.getLoc(), newOperand,
                                    newStartIndices, gatherDims, newSliceSizes);

    mapper.map(src->getResult(0), newGatherOp->getResult(0));
    return success();
  }
};

struct SHLOSliceOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOSliceOpBatchInterface,
                                             stablehlo::SliceOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::SliceOp>(src);

    auto newOperand = mapper.lookup(op.getOperand());

    SmallVector<int64_t> newStartIndices, newLimitIndices, newStrides;
    for (int64_t i = 0; i < batchSizes.size(); i++) {
      newStartIndices.push_back(0);
      newLimitIndices.push_back(batchSizes[i]);
      newStrides.push_back(1);
    }
    for (auto [sIndex, lIndex, stride] : llvm::zip(
             op.getStartIndices(), op.getLimitIndices(), op.getStrides())) {
      newStartIndices.push_back(sIndex);
      newLimitIndices.push_back(lIndex);
      newStrides.push_back(stride);
    }

    auto newSliceOp = stablehlo::SliceOp::create(builder, op.getLoc(),
                                                 newOperand, newStartIndices,
                                                 newLimitIndices, newStrides);

    mapper.map(src->getResult(0), newSliceOp->getResult(0));
    return success();
  }
};

static bool allStartIndicesBatchInvariant(Operation::operand_range startIndices,
                                          IRMapping &mapper,
                                          ArrayRef<int64_t> batchSizes) {
  return llvm::all_of(startIndices, [&](Value sIndex) {
    return isBatchInvariant(mapper.lookup(sIndex), batchSizes);
  });
}

// Assembles the index tensor shared by the gather/scatter lowerings of a
// batched dynamic_slice/dynamic_update_slice: the batched (scalar) start index
// of each original dimension becomes one column of a
// [batchSizes..., numOrigDims] tensor whose trailing dimension is the index
// vector dimension.
//
// `clampLimits`, when provided, holds the largest in-bounds start index per
// original dimension. dynamic_slice/dynamic_update_slice clamp out-of-bounds
// start indices, and gather clamps too, but scatter instead silently drops
// out-of-bounds updates - so the clamp must be materialized for the scatter
// lowering.
static Value
buildBatchedStartIndexTensor(Operation *op, OpBuilder &builder,
                             Operation::operand_range startIndices,
                             IRMapping &mapper, ArrayRef<int64_t> batchSizes,
                             std::optional<ArrayRef<int64_t>> clampLimits) {
  Location loc = op->getLoc();
  auto elemTy =
      cast<RankedTensorType>(startIndices[0].getType()).getElementType();
  auto intTy = cast<IntegerType>(elemTy);

  SmallVector<int64_t> columnShape(batchSizes.begin(), batchSizes.end());
  columnShape.push_back(1);
  auto columnTy = RankedTensorType::get(columnShape, elemTy);

  SmallVector<Value> columns;
  for (auto [i, sIndex] : llvm::enumerate(startIndices)) {
    Value column = mapper.lookup(sIndex);

    if (clampLimits) {
      // An index type too narrow to hold the limit cannot represent an
      // out-of-bounds-above index either, so the upper clamp is a no-op there.
      int64_t limit = (*clampLimits)[i];
      int64_t typeMax =
          intTy.isUnsigned()
              ? (int64_t)APInt::getMaxValue(intTy.getWidth()).getZExtValue()
              : APInt::getSignedMaxValue(intTy.getWidth()).getSExtValue();
      limit = std::min(limit, typeMax);

      Value lowerBound = makeIntegerConstant(loc, builder, elemTy, 0);
      Value upperBound = makeIntegerConstant(loc, builder, elemTy, limit);
      column = stablehlo::ClampOp::create(builder, loc, lowerBound, column,
                                          upperBound);
    }

    columns.push_back(
        stablehlo::ReshapeOp::create(builder, loc, columnTy, column)
            .getResult());
  }

  if (columns.size() == 1)
    return columns.front();

  SmallVector<int64_t> indicesShape(batchSizes.begin(), batchSizes.end());
  indicesShape.push_back(columns.size());
  return stablehlo::ConcatenateOp::create(
             builder, loc, RankedTensorType::get(indicesShape, elemTy), columns,
             /*dimension=*/batchSizes.size())
      .getResult();
}

} // namespace

// Lowers a batched dynamic_slice whose start indices vary across the batch to
// a gather, which can apply a distinct offset per batch element.
LogicalResult mlir::stablehlo::batchDynamicSliceAsGather(
    stablehlo::DynamicSliceOp op, OpBuilder &builder, IRMapping &mapper,
    ArrayRef<int64_t> batchSizes, bool operandIsBatched) {
  Location loc = op.getLoc();
  int64_t numBatchDims = batchSizes.size();
  // The leading dimensions of the operand that are batch dimensions.
  int64_t operandBatchDims = operandIsBatched ? numBatchDims : 0;

  Value operand = mapper.lookup(op.getOperand());
  auto operandTy = cast<RankedTensorType>(operand.getType());
  int64_t origRank = operandTy.getRank() - operandBatchDims;

  // gather clamps its start indices exactly like dynamic_slice does, so no
  // explicit clamp is needed here.
  Value startIndices = buildBatchedStartIndexTensor(
      op, builder, op.getStartIndices(), mapper, batchSizes, std::nullopt);

  SmallVector<int64_t> batchDims(operandBatchDims);
  std::iota(batchDims.begin(), batchDims.end(), 0);

  SmallVector<int64_t> offsetDims(origRank);
  std::iota(offsetDims.begin(), offsetDims.end(), numBatchDims);

  SmallVector<int64_t> startIndexMap(origRank);
  std::iota(startIndexMap.begin(), startIndexMap.end(), operandBatchDims);

  SmallVector<int64_t> sliceSizes(operandBatchDims, 1);
  llvm::append_range(sliceSizes, op.getSliceSizes());

  auto gatherOp = stablehlo::GatherOp::create(
      builder, loc, operand, startIndices,
      stablehlo::GatherDimensionNumbersAttr::get(
          op.getContext(), offsetDims, /*collapsedSliceDims=*/{},
          /*operandBatchingDims=*/batchDims,
          /*startIndicesBatchingDims=*/batchDims, startIndexMap,
          /*indexVectorDim=*/numBatchDims),
      sliceSizes, /*indicesAreSorted=*/false);

  mapper.map(op.getResult(), gatherOp.getResult());
  return success();
}

// Lowers a batched dynamic_update_slice whose start indices vary across the
// batch to a scatter, which can apply a distinct offset per batch element.
LogicalResult mlir::stablehlo::batchDynamicUpdateSliceAsScatter(
    stablehlo::DynamicUpdateSliceOp op, OpBuilder &builder, IRMapping &mapper,
    ArrayRef<int64_t> batchSizes, bool operandIsBatched) {
  Location loc = op.getLoc();
  int64_t numBatchDims = batchSizes.size();
  // The leading dimensions of the operand that are batch dimensions.
  int64_t operandBatchDims = operandIsBatched ? numBatchDims : 0;

  Value operand = mapper.lookup(op.getOperand());
  Value update = mapper.lookup(op.getUpdate());
  auto operandTy = cast<RankedTensorType>(operand.getType());
  auto updateTy = cast<RankedTensorType>(update.getType());
  int64_t origRank = operandTy.getRank() - operandBatchDims;

  // Largest in-bounds start index for each original dimension.
  SmallVector<int64_t> clampLimits;
  for (int64_t i = 0; i < origRank; i++)
    clampLimits.push_back(operandTy.getShape()[operandBatchDims + i] -
                          updateTy.getShape()[numBatchDims + i]);

  Value scatterIndices =
      buildBatchedStartIndexTensor(op, builder, op.getStartIndices(), mapper,
                                   batchSizes, ArrayRef<int64_t>(clampLimits));

  SmallVector<int64_t> batchDims(operandBatchDims);
  std::iota(batchDims.begin(), batchDims.end(), 0);

  // The update window covers the original (non-batch) dimensions.
  SmallVector<int64_t> updateWindowDims(origRank);
  std::iota(updateWindowDims.begin(), updateWindowDims.end(), numBatchDims);

  SmallVector<int64_t> scatterDimsToOperandDims(origRank);
  std::iota(scatterDimsToOperandDims.begin(), scatterDimsToOperandDims.end(),
            operandBatchDims);

  // Batch elements writing into one shared operand may hit the same window.
  auto scatterOp = stablehlo::ScatterOp::create(
      builder, loc, ValueRange{operand}, scatterIndices, ValueRange{update},
      stablehlo::ScatterDimensionNumbersAttr::get(
          op.getContext(), updateWindowDims,
          /*insertedWindowDims=*/{}, /*inputBatchingDims=*/batchDims,
          /*scatterIndicesBatchingDims=*/batchDims, scatterDimsToOperandDims,
          /*indexVectorDim=*/numBatchDims),
      /*indicesAreSorted=*/false, /*uniqueIndices=*/operandIsBatched);

  {
    Block *updateBody = new Block();
    scatterOp.getUpdateComputation().push_back(updateBody);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(updateBody);
    auto scalarTy = RankedTensorType::get({}, operandTy.getElementType());
    updateBody->addArgument(scalarTy, loc);
    Value newValue = updateBody->addArgument(scalarTy, loc);
    stablehlo::ReturnOp::create(builder, loc, newValue);
  }

  mapper.map(op.getResult(), scatterOp.getResult(0));
  return success();
}

namespace {

SmallVector<Value> computeBatchedStartIndices(Operation *op, OpBuilder &builder,
                                              SmallVector<Value> startIndices,
                                              IRMapping &mapper,
                                              ArrayRef<int64_t> batchSizes) {
  if (startIndices.empty())
    return SmallVector<Value>(batchSizes.size(),
                              makeI64Constant(op->getLoc(), builder, 0));

  auto startIndicesType = cast<RankedTensorType>(startIndices[0].getType());
  auto startIndicesElemType = startIndicesType.getElementType();
  auto zeroStart =
      makeIntegerConstant(op->getLoc(), builder, startIndicesElemType, 0);

  SmallVector<Value> newStartIndices;
  for (int64_t i = 0; i < batchSizes.size(); i++)
    newStartIndices.push_back(zeroStart);

  for (auto sIndex : startIndices)
    newStartIndices.push_back(getFirstBatchElement(
        builder, op->getLoc(), mapper.lookup(sIndex),
        RankedTensorType::get({}, startIndicesElemType), batchSizes));

  return newStartIndices;
}

struct SHLODynamicSliceOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLODynamicSliceOpBatchInterface,
                                             stablehlo::DynamicSliceOp> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::DynamicSliceOp>(src);

    // A single dynamic_slice has one start index per dimension, so it can only
    // represent the batched op when the indices do not vary across the batch.
    if (!allStartIndicesBatchInvariant(op.getStartIndices(), mapper,
                                       batchSizes))
      return batchDynamicSliceAsGather(op, builder, mapper, batchSizes);

    SmallVector<Value> startIndices = computeBatchedStartIndices(
        op, builder, op.getStartIndices(), mapper, batchSizes);

    SmallVector<int64_t> sliceSizes;
    for (int64_t i = 0; i < batchSizes.size(); i++)
      sliceSizes.push_back(batchSizes[i]);
    for (auto sIndex : op.getSliceSizes())
      sliceSizes.push_back(sIndex);

    auto newSliceOp = stablehlo::DynamicSliceOp::create(
        builder, op.getLoc(), mapper.lookup(op.getOperand()), startIndices,
        sliceSizes);

    mapper.map(src->getResult(0), newSliceOp.getResult());
    return success();
  }
};

struct SHLODynamicUpdateSliceOpBatchInterface
    : public BatchOpInterface::ExternalModel<
          SHLODynamicUpdateSliceOpBatchInterface,
          stablehlo::DynamicUpdateSliceOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::DynamicUpdateSliceOp>(src);

    // A single dynamic_update_slice has one start index per dimension, so it
    // can only represent the batched op when the indices do not vary across
    // the batch.
    if (!allStartIndicesBatchInvariant(op.getStartIndices(), mapper,
                                       batchSizes))
      return batchDynamicUpdateSliceAsScatter(op, builder, mapper, batchSizes);

    SmallVector<Value> startIndices = computeBatchedStartIndices(
        op, builder, op.getStartIndices(), mapper, batchSizes);

    auto newDUS = stablehlo::DynamicUpdateSliceOp::create(
        builder, op.getLoc(), mapper.lookup(op.getOperand()),
        mapper.lookup(op.getUpdate()), startIndices);

    mapper.map(src->getResult(0), newDUS.getResult());
    return success();
  }
};

struct SHLORngBitGeneratorOpBatchInterface
    : public BatchOpInterface::ExternalModel<
          SHLORngBitGeneratorOpBatchInterface, RngBitGeneratorOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<RngBitGeneratorOp>(src);

    auto batchedSeed = mapper.lookup(op.getInitialState());
    auto batchedSeedType = cast<RankedTensorType>(batchedSeed.getType());

    // Slice the first element along the batch dimensions.
    // E.g., if batchSizes is [10], shape is [10, 2].
    // We slice from [0, 0] to [1, 2].
    SmallVector<int64_t> startIndices(batchSizes.size() + 1, 0);
    SmallVector<int64_t> limitIndices(batchSizes.begin(), batchSizes.end());
    for (size_t i = 0; i < batchSizes.size(); ++i) {
      limitIndices[i] = 1;
    }
    limitIndices.push_back(batchedSeedType.getShape().back());
    SmallVector<int64_t> strides(batchSizes.size() + 1, 1);

    auto slicedSeedType =
        RankedTensorType::get(limitIndices, batchedSeedType.getElementType());
    auto slicedSeed =
        builder.create<SliceOp>(op.getLoc(), slicedSeedType, batchedSeed,
                                builder.getDenseI64ArrayAttr(startIndices),
                                builder.getDenseI64ArrayAttr(limitIndices),
                                builder.getDenseI64ArrayAttr(strides));

    auto unbatchedSeedType =
        cast<RankedTensorType>(op.getInitialState().getType());
    auto seed =
        builder.create<ReshapeOp>(op.getLoc(), unbatchedSeedType, slicedSeed);

    auto origOutputType = cast<RankedTensorType>(op.getOutput().getType());
    SmallVector<int64_t> batchedOutputShape(batchSizes.begin(),
                                            batchSizes.end());
    batchedOutputShape.append(origOutputType.getShape().begin(),
                              origOutputType.getShape().end());
    auto batchedOutputType = RankedTensorType::get(
        batchedOutputShape, origOutputType.getElementType());

    auto newRngOp = builder.create<RngBitGeneratorOp>(
        op.getLoc(), unbatchedSeedType, batchedOutputType, op.getRngAlgorithm(),
        seed);

    SmallVector<int64_t> broadcastDims = {
        static_cast<int64_t>(batchSizes.size())};
    auto broadcastedState = builder.create<BroadcastInDimOp>(
        op.getLoc(), batchedSeedType, newRngOp.getOutputState(),
        builder.getDenseI64ArrayAttr(broadcastDims));

    mapper.map(op.getOutputState(), broadcastedState);
    mapper.map(op.getOutput(), newRngOp.getOutput());
    return success();
  }
};

struct SHLOIotaOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOIotaOpBatchInterface,
                                             stablehlo::IotaOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::IotaOp>(src);

    auto origResult = cast<RankedTensorType>(op.getResult().getType());

    SmallVector<int64_t> newShape;
    newShape.append(batchSizes.begin(), batchSizes.end());
    newShape.append(origResult.getShape().begin(), origResult.getShape().end());

    auto newIotaOp = stablehlo::IotaOp::create(
        builder, op.getLoc(),
        RankedTensorType::get(newShape, origResult.getElementType()),
        op.getIotaDimension() + batchSizes.size());

    mapper.map(src->getResult(0), newIotaOp.getResult());
    return success();
  }
};

struct SHLOSortOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOSortOpBatchInterface,
                                             stablehlo::SortOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::SortOp>(src);

    SmallVector<Value> newOperands;
    newOperands.reserve(op.getNumOperands());
    for (auto operand : op.getOperands()) {
      newOperands.push_back(mapper.lookup(operand));
    }

    auto newSortOp = stablehlo::SortOp::create(
        builder, op.getLoc(), ValueRange(newOperands),
        builder.getI64IntegerAttr(op.getDimension() + batchSizes.size()),
        op.getIsStableAttr());

    IRMapping regionMapper;
    op.getComparator().cloneInto(&newSortOp.getComparator(), regionMapper);

    for (int i = 0; i < newSortOp.getNumResults(); i++) {
      mapper.map(src->getResult(i), newSortOp.getResult(i));
    }
    return success();
  }
};

struct SHLOSelectOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOSelectOpBatchInterface,
                                             stablehlo::SelectOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::SelectOp>(src);

    auto opPredOld = op.getPred();
    auto opPredType = cast<RankedTensorType>(opPredOld.getType());
    auto opResultShape =
        cast<RankedTensorType>(op.getResult().getType()).getShape();

    stablehlo::SelectOp newSelectOp;

    if (opPredType.getRank() == 0) {
      // Need a broadcast_in_dim to make the predicate into proper shape
      SmallVector<int64_t> newShape;
      newShape.append(batchSizes.begin(), batchSizes.end());
      newShape.append(opResultShape.begin(), opResultShape.end());

      SmallVector<int64_t> broadcastDims;
      for (int64_t i = 0; i < batchSizes.size(); i++)
        broadcastDims.push_back(i);

      auto newPred = stablehlo::BroadcastInDimOp::create(
          builder, op.getLoc(),
          RankedTensorType::get(newShape, opPredType.getElementType()),
          mapper.lookup(opPredOld),
          builder.getDenseI64ArrayAttr(broadcastDims));

      newSelectOp = stablehlo::SelectOp::create(builder, op.getLoc(), newPred,
                                                mapper.lookup(op.getOnTrue()),
                                                mapper.lookup(op.getOnFalse()));
    } else {
      newSelectOp = stablehlo::SelectOp::create(
          builder, op.getLoc(), mapper.lookup(opPredOld),
          mapper.lookup(op.getOnTrue()), mapper.lookup(op.getOnFalse()));
    }

    mapper.map(src->getResult(0), newSelectOp.getResult());
    return success();
  }
};

struct SHLOReverseOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOReverseOpBatchInterface,
                                             stablehlo::ReverseOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::ReverseOp>(src);

    int64_t nBatches = batchSizes.size();
    SmallVector<int64_t> newDims;
    for (auto dim : op.getDimensions())
      newDims.push_back(dim + nBatches);

    auto newReverseOp = stablehlo::ReverseOp::create(
        builder, op.getLoc(), mapper.lookup(op.getOperand()),
        builder.getDenseI64ArrayAttr(newDims));

    mapper.map(src->getResult(0), newReverseOp.getResult());
    return success();
  }
};

struct SHLOPadOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOPadOpBatchInterface,
                                             stablehlo::PadOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::PadOp>(src);

    int64_t nBatches = batchSizes.size();
    SmallVector<int64_t> newLow(nBatches, 0);
    newLow.append(op.getEdgePaddingLow().begin(), op.getEdgePaddingLow().end());
    SmallVector<int64_t> newHigh(nBatches, 0);
    newHigh.append(op.getEdgePaddingHigh().begin(),
                   op.getEdgePaddingHigh().end());
    SmallVector<int64_t> newInterior(nBatches, 0);
    newInterior.append(op.getInteriorPadding().begin(),
                       op.getInteriorPadding().end());

    auto lowAttr = builder.getDenseI64ArrayAttr(newLow);
    auto highAttr = builder.getDenseI64ArrayAttr(newHigh);
    auto interiorAttr = builder.getDenseI64ArrayAttr(newInterior);

    Location loc = op.getLoc();
    Value batchedOperand = mapper.lookup(op.getOperand());
    Value batchedPadValue = mapper.lookup(op.getPaddingValue());
    if (Value scalarPadValue =
            getScalarValue(batchedPadValue.getDefiningOp(), builder)) {
      auto newPadOp =
          stablehlo::PadOp::create(builder, loc, batchedOperand, scalarPadValue,
                                   lowAttr, highAttr, interiorAttr);
      mapper.map(src->getResult(0), newPadOp.getResult());
      return success();
    }

    auto batchedOperandTy = cast<RankedTensorType>(batchedOperand.getType());
    auto batchedResTy =
        cast<RankedTensorType>(applyBatchSizes(op.getType(), batchSizes));
    Type elemTy = batchedResTy.getElementType();
    if (!batchedOperandTy.hasStaticShape() || !batchedResTy.hasStaticShape() ||
        (!elemTy.isIntOrFloat() && !isa<ComplexType>(elemTy)))
      return failure();

    auto scalarTy = RankedTensorType::get({}, elemTy);
    Value zero = stablehlo::ConstantOp::create(
        builder, loc,
        cast<ElementsAttr>(
            cast<AutoDiffTypeInterface>(scalarTy).createNullAttr()));
    Value padded = stablehlo::PadOp::create(builder, loc, batchedOperand, zero,
                                            lowAttr, highAttr, interiorAttr);

    SmallVector<int64_t> padBcastDims(nBatches);
    std::iota(padBcastDims.begin(), padBcastDims.end(), 0);
    Value bcastPadVal = stablehlo::BroadcastInDimOp::create(
        builder, loc, batchedResTy, batchedPadValue,
        builder.getDenseI64ArrayAttr(padBcastDims));

    Type i1Ty = builder.getI1Type();
    auto maskInTy = RankedTensorType::get(batchedOperandTy.getShape(), i1Ty);
    Value trueMask = stablehlo::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(maskInTy, true));
    Value falseScalar = stablehlo::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(RankedTensorType::get({}, i1Ty), false));
    Value batchedMask = stablehlo::PadOp::create(
        builder, loc, trueMask, falseScalar, lowAttr, highAttr, interiorAttr);
    Value selected = stablehlo::SelectOp::create(builder, loc, batchedMask,
                                                 padded, bcastPadVal);
    mapper.map(src->getResult(0), selected);
    return success();
  }
};

// https://github.com/jax-ml/jax/blob/2a8cb54b82f1b0d17181d43f9be78d2b349df333/jax/_src/lax/convolution.py#L613-L629
struct SHLOConvolutionOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOConvolutionOpBatchInterface,
                                             stablehlo::ConvolutionOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto convolution = cast<stablehlo::ConvolutionOp>(src);
    auto convDimNumbers = convolution.getDimensionNumbers();
    int64_t inputBatchDim = convDimNumbers.getInputBatchDimension();
    int64_t inputFeatureDim = convDimNumbers.getInputFeatureDimension();
    int64_t kernelOutputFeatureDim =
        convDimNumbers.getKernelOutputFeatureDimension();
    int64_t outputFeatureDim = convDimNumbers.getOutputFeatureDimension();

    int64_t batchSize = std::accumulate(batchSizes.begin(), batchSizes.end(), 1,
                                        std::multiplies<int64_t>());

    auto lhs = mapper.lookup(convolution.getLhs());
    auto rhs = mapper.lookup(convolution.getRhs());

    int64_t batchGroupCount = convolution.getBatchGroupCount();
    int64_t featureGroupCount = convolution.getFeatureGroupCount();

    int64_t inputBatchingDimFromGroupCount;
    if (batchGroupCount > 1) {
      inputBatchingDimFromGroupCount = inputBatchDim;
      batchGroupCount *= batchSize;
    } else {
      inputBatchingDimFromGroupCount = inputFeatureDim;
      featureGroupCount *= batchSize;
    }
    auto batchedLhs = reshapeAxisInto(builder, lhs, batchSizes,
                                      inputBatchingDimFromGroupCount);

    auto batchedRhs =
        reshapeAxisInto(builder, rhs, batchSizes, kernelOutputFeatureDim);

    auto outTy = cast<RankedTensorType>(convolution.getResult().getType());
    auto outShape = llvm::to_vector(outTy.getShape());
    outShape[outputFeatureDim] = outShape[outputFeatureDim] * batchSize;
    auto outElemTy = outTy.getElementType();

    auto batchedConvolution = stablehlo::ConvolutionOp::create(
        builder, src->getLoc(), RankedTensorType::get(outShape, outElemTy),
        batchedLhs, batchedRhs, convolution.getWindowStridesAttr(),
        convolution.getPaddingAttr(), convolution.getLhsDilationAttr(),
        convolution.getRhsDilationAttr(), convolution.getWindowReversalAttr(),
        convolution.getDimensionNumbersAttr(),
        builder.getI64IntegerAttr(featureGroupCount),
        builder.getI64IntegerAttr(batchGroupCount),
        convolution.getPrecisionConfigAttr());

    auto transposedOut = reshapeAxisOutOf(builder, batchedConvolution,
                                          batchSizes, outputFeatureDim);
    mapper.map(src->getResult(0), transposedOut);
    return success();
  }
};

struct SHLOScatterOpBatchInterface
    : public BatchOpInterface::ExternalModel<SHLOScatterOpBatchInterface,
                                             stablehlo::ScatterOp> {
  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto op = cast<stablehlo::ScatterOp>(src);

    SmallVector<Value> newInputs;
    newInputs.reserve(op.getInputs().size());
    for (auto input : op.getInputs()) {
      newInputs.push_back(mapper.lookup(input));
    }

    auto newScatterIndices = mapper.lookup(op.getScatterIndices());

    SmallVector<Value> newUpdates;
    newUpdates.reserve(op.getUpdates().size());
    for (auto update : op.getUpdates()) {
      newUpdates.push_back(mapper.lookup(update));
    }

    auto dimNumbers = op.getScatterDimensionNumbers();
    int64_t nBatch = batchSizes.size();

    SmallVector<int64_t> newUpdateWindowDims;
    for (auto dim : dimNumbers.getUpdateWindowDims()) {
      newUpdateWindowDims.push_back(dim + nBatch);
    }

    SmallVector<int64_t> newInsertedWindowDims;
    for (auto dim : dimNumbers.getInsertedWindowDims()) {
      newInsertedWindowDims.push_back(dim + nBatch);
    }

    SmallVector<int64_t> newInputBatchingDims, newScatterIndicesBatchingDims;
    for (int64_t i = 0; i < nBatch; ++i) {
      newInputBatchingDims.push_back(i);
      newScatterIndicesBatchingDims.push_back(i);
    }
    for (auto dim : dimNumbers.getInputBatchingDims()) {
      newInputBatchingDims.push_back(dim + nBatch);
    }
    for (auto dim : dimNumbers.getScatterIndicesBatchingDims()) {
      newScatterIndicesBatchingDims.push_back(dim + nBatch);
    }

    SmallVector<int64_t> newScatterDimsToOperandDims;
    for (auto dim : dimNumbers.getScatterDimsToOperandDims()) {
      newScatterDimsToOperandDims.push_back(dim + nBatch);
    }

    auto newIndexVectorDim = dimNumbers.getIndexVectorDim() + nBatch;

    auto newDimNumbers = stablehlo::ScatterDimensionNumbersAttr::get(
        builder.getContext(), newUpdateWindowDims, newInsertedWindowDims,
        newInputBatchingDims, newScatterIndicesBatchingDims,
        newScatterDimsToOperandDims, newIndexVectorDim);

    auto newScatterOp = stablehlo::ScatterOp::create(
        builder, op.getLoc(), newInputs, newScatterIndices, newUpdates,
        newDimNumbers, op.getIndicesAreSortedAttr(), op.getUniqueIndicesAttr());

    IRMapping regionMapper;
    op.getUpdateComputation().cloneInto(&newScatterOp.getUpdateComputation(),
                                        regionMapper);

    for (int i = 0; i < op.getNumResults(); ++i) {
      mapper.map(op.getResult(i), newScatterOp.getResult(i));
    }

    return success();
  }
};

struct StablehloAddSimplifyMathInterface
    : public MathSimplifyInterface::ExternalModel<
          StablehloAddSimplifyMathInterface, stablehlo::AddOp> {
  mlir::LogicalResult simplifyMath(Operation *src,
                                   PatternRewriter &rewriter) const {
    auto op = cast<stablehlo::AddOp>(src);

    if (matchPattern(op.getLhs(), m_AnyZeroFloat()) ||
        matchPattern(op.getLhs(), m_Zero())) {
      rewriter.replaceOp(op, op.getRhs());
      return success();
    }

    if (matchPattern(op.getRhs(), m_AnyZeroFloat()) ||
        matchPattern(op.getRhs(), m_Zero())) {
      rewriter.replaceOp(op, op.getLhs());
      return success();
    }

    return failure();
  }
};

struct StablehloSubSimplifyMathInterface
    : public MathSimplifyInterface::ExternalModel<
          StablehloSubSimplifyMathInterface, stablehlo::SubtractOp> {
  mlir::LogicalResult simplifyMath(Operation *src,
                                   PatternRewriter &rewriter) const {
    auto op = cast<stablehlo::SubtractOp>(src);

    if (matchPattern(op.getRhs(), m_AnyZeroFloat()) ||
        matchPattern(op.getRhs(), m_Zero())) {
      rewriter.replaceOp(op, op.getLhs());
      return success();
    }

    if (matchPattern(op.getLhs(), m_AnyZeroFloat()) ||
        matchPattern(op.getLhs(), m_Zero())) {
      rewriter.replaceOpWithNewOp<stablehlo::NegOp>(op, op.getRhs());
      return success();
    }

    return failure();
  }
};

} // namespace

void mlir::enzyme::registerStableHLODialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context,
                            stablehlo::StablehloDialect *) {
    registerInterfaces(context);

    WhileOp::attachInterface<WhileOpEnzymeOpsRemover>(*context);
    stablehlo::IfOp::attachInterface<IfOpEnzymeOpsRemover>(*context);
    stablehlo::CaseOp::attachInterface<CaseOpEnzymeOpsRemover>(*context);

    stablehlo::TokenType::attachInterface<TokenTypeInterface>(*context);
    WhileOp::attachInterface<WhileOpPromotableRegion>(*context);
    stablehlo::IfOp::attachInterface<BranchOpPromotableRegion<stablehlo::IfOp>>(
        *context);
    stablehlo::CaseOp::attachInterface<
        BranchOpPromotableRegion<stablehlo::CaseOp>>(*context);

    WhileOp::attachInterface<ADDataFlowWhileOp>(*context);
    SortOp::attachInterface<ADDataFlowSortOp>(*context);
    ScatterOp::attachInterface<ADDataFlowScatterOp>(*context);
    ReduceOp::attachInterface<ADDataFlowReduceOp<ReduceOp>>(*context);
    ReduceWindowOp::attachInterface<ADDataFlowReduceOp<ReduceWindowOp>>(
        *context);
    OptimizationBarrierOp::attachInterface<ADDataFlowOptimizationBarrierOp>(
        *context);

    ScatterOp::attachInterface<ScatterActivity>(*context);
    ConvertOp::attachInterface<ConvertActivity>(*context);
    ScatterOp::attachInterface<AutoDiffScatterFwd>(*context);
    ScatterOp::attachInterface<AutoDiffScatterRev>(*context);
    OptimizationBarrierOp::attachInterface<AutoDiffOptimizationBarrierFwd>(
        *context);
    OptimizationBarrierOp::attachInterface<AutoDiffOptimizationBarrierRev>(
        *context);

    ReturnOp::attachInterface<AutoDiffHLOReturn>(*context);

    ReduceOp::attachInterface<AutoDiffReduceFwd<ReduceOp>>(*context);
    ReduceWindowOp::attachInterface<AutoDiffReduceFwd<ReduceWindowOp>>(
        *context);
    stablehlo::IfOp::attachInterface<AutoDiffIfRev>(*context);
    stablehlo::IfOp::attachInterface<AutoDiffIfFwd>(*context);
    stablehlo::IfOp::attachInterface<AutoDiffIfCF>(*context);

    stablehlo::CaseOp::attachInterface<AutoDiffCaseFwd>(*context);
    stablehlo::CaseOp::attachInterface<AutoDiffCaseCF>(*context);
    stablehlo::CaseOp::attachInterface<AutoDiffCaseRev>(*context);

    SortOp::attachInterface<AutoDiffSortFwd>(*context);
    SortOp::attachInterface<AutoDiffSortRev>(*context);
    WhileOp::attachInterface<AutoDiffWhileFwd>(*context);
    WhileOp::attachInterface<AutoDiffWhileRev>(*context);
    ReduceOp::attachInterface<AutoDiffReduceCF<ReduceOp>>(*context);
    ReduceWindowOp::attachInterface<AutoDiffReduceCF<ReduceWindowOp>>(*context);
    WhileOp::attachInterface<AutoDiffReduceCF<WhileOp>>(*context);
    BroadcastInDimOp::attachInterface<AutoDiffBroadcastInDimRev>(*context);
    stablehlo::SliceOp::attachInterface<AutoDiffSliceRev>(*context);
    ReduceOp::attachInterface<AutoDiffReduceRev>(*context);
    ReduceWindowOp::attachInterface<AutoDiffReduceWindowRev>(*context);
    ConcatenateOp::attachInterface<AutoDiffConcatenateRev>(*context);
    BatchNormTrainingOp::attachInterface<AutoDiffBatchNormTrainingRev>(
        *context);

    ConstantOp::attachInterface<
        HLOConstantOpBatchInterface<stablehlo::ConstantOp>>(*context);
    stablehlo::TransposeOp::attachInterface<SHLOTransposeOpBatchInterface>(
        *context);
    stablehlo::IfOp::attachInterface<
        SHLOGenericBatchOpInterface<stablehlo::IfOp>>(*context);
    WhileOp::attachInterface<SHLOGenericBatchOpInterface<WhileOp>>(*context);
    ReduceOp::attachInterface<SHLOReduceOpBatchInterface>(*context);
    ReduceWindowOp::attachInterface<SHLOReduceWindowOpBatchInterface>(*context);
    DotGeneralOp::attachInterface<SHLODotGeneralOpBatchInterface>(*context);
    BroadcastInDimOp::attachInterface<SHLOBroadcastInDimOpBatchInterface>(
        *context);
    ConcatenateOp::attachInterface<SHLOConcatenateOpBatchInterface>(*context);
    GatherOp::attachInterface<SHLOGatherOpBatchInterface>(*context);
    stablehlo::SliceOp::attachInterface<SHLOSliceOpBatchInterface>(*context);
    stablehlo::DynamicSliceOp::attachInterface<
        SHLODynamicSliceOpBatchInterface>(*context);
    stablehlo::DynamicUpdateSliceOp::attachInterface<
        SHLODynamicUpdateSliceOpBatchInterface>(*context);
    CustomCallOp::attachInterface<SHLOGenericBatchOpInterface<CustomCallOp>>(
        *context);
    RngBitGeneratorOp::attachInterface<SHLORngBitGeneratorOpBatchInterface>(
        *context);
    IotaOp::attachInterface<SHLOIotaOpBatchInterface>(*context);
    stablehlo::SelectOp::attachInterface<SHLOSelectOpBatchInterface>(*context);
    SortOp::attachInterface<SHLOSortOpBatchInterface>(*context);
    GetDimensionSizeOp::attachInterface<SHLOGetDimensionSizeOpBatchInterface>(
        *context);
    ReverseOp::attachInterface<SHLOReverseOpBatchInterface>(*context);
    ConvolutionOp::attachInterface<SHLOConvolutionOpBatchInterface>(*context);
    PadOp::attachInterface<SHLOPadOpBatchInterface>(*context);

    ScatterOp::attachInterface<SHLOScatterOpBatchInterface>(*context);
    TriangularSolveOp::attachInterface<
        LeadingBatchOpInterface<TriangularSolveOp>>(*context);
    CholeskyOp::attachInterface<LeadingBatchOpInterface<CholeskyOp>>(*context);

    AddOp::attachInterface<StablehloAddSimplifyMathInterface>(*context);
    SubtractOp::attachInterface<StablehloSubSimplifyMathInterface>(*context);
  });
}
