#include "mhlo/IR/hlo_ops.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-braces"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-braces"
#endif
#include "shardy/dialect/sdy/ir/dialect.h"
#ifdef __clang__
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif
#include "shardy/dialect/sdy/ir/utils.h"

#include "src/enzyme_ad/jax/BlockOpOrder.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/EnzymeHLOPatterns.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Utils.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TinyPtrVector.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#define DEBUG_TYPE "optimize-communication"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_OPTIMIZECOMMUNICATION
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::sdy;

// From
// https://github.com/openxla/shardy/blob/0d88b5d25971bd66272195ceeb2288cde72997d0/shardy/dialect/sdy/ir/verifiers.cc#L765C1-L782C2
// Returns the accumulated axes size of a tensor sharding with respect to manual
// axes.
// If an axis in dimShardingAxes belongs to manualAxes, it's an axis
// the user is doing a manual computation on, thus the ManualComputationOp's
// body will have tensors smaller wrt this manual axis.
template <typename T>
int64_t accumulatedManualAxesSize(ArrayRef<AxisRefAttr> dimShardingAxes,
                                  const T &manualAxes, MeshAttr mesh) {
  int64_t axesFactor = 1;
  for (AxisRefAttr axisRef : dimShardingAxes) {
    if (llvm::is_contained(manualAxes, axisRef.getName())) {
      axesFactor *= axisRef.getSize(mesh);
    }
  }

  return axesFactor;
}

// From
// https://github.com/openxla/shardy/blob/0d88b5d25971bd66272195ceeb2288cde72997d0/shardy/dialect/sdy/ir/verifiers.cc#L869
template <typename T>
RankedTensorType getLocalType(RankedTensorType globalType,
                              TensorShardingAttr sharding,
                              const T &manualAxesSet, Operation *op) {
  SymbolTable symbolTable(op->getParentOfType<ModuleOp>());
  SmallVector<int64_t> newDimSizes;
  auto globalRankedType = mlir::cast<RankedTensorType>(globalType);
  for (auto [dimensionSize, dimSharding] : llvm::zip_equal(
           globalRankedType.getShape(), sharding.getDimShardings())) {
    if (dimensionSize == ShapedType::kDynamic) {
      newDimSizes.push_back(ShapedType::kDynamic);
    } else {
      // Safe to call `getMesh` because the sharding was already verified.
      newDimSizes.push_back(
          dimensionSize /
          accumulatedManualAxesSize(dimSharding.getAxes(), manualAxesSet,
                                    sharding.getMesh(symbolTable)));
    }
  }
  return RankedTensorType::get(newDimSizes, globalRankedType.getElementType());
}

using Index = SmallVector<int64_t, 6>;
using Pair = std::pair<int64_t, int64_t>;
using PairVec = SmallVector<Pair, 64>;

SmallVector<int64_t, 6>
computeMeshStrides(const SmallVector<int64_t, 6> &shape) {
  int rank = shape.size();
  SmallVector<int64_t, 6> strides(rank);
  strides[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * shape[i + 1];
  return strides;
}

int64_t getNumDevicesAlongDimension(const sdy::TensorShardingAttr &shardingAttr,
                                    int dimension, Operation *op) {
  // A single-device sharding has no dimension shardings.
  if (shardingAttr.getDimShardings().empty())
    return 1;

  TensorShardingAttr op_shardings[] = {shardingAttr};

  auto meshAttr = mlir::sdy::getCommonMesh(op_shardings, op_shardings, op);
  int64_t numDevices = 1;
  for (auto meshAxis : shardingAttr.getDimShardings()[dimension].getAxes()) {
    numDevices *= meshAttr.getAxisSize(meshAxis.getName());
  }
  return numDevices;
}

SmallVector<int64_t, 16>
generateShiftPairs(const sdy::TensorShardingAttr &shardingAttr, int dimension,
                   Operation *op, bool leftToRight, bool onlyEdges,
                   bool splitHalfComm = false) {
  TensorShardingAttr op_shardings[] = {shardingAttr};

  auto meshAttr = mlir::sdy::getCommonMesh(op_shardings, op_shardings, op);

  SmallVector<sdy::MeshAxisAttr> meshAxisAttrs =
      llvm::to_vector(meshAttr.getAxes());
  SmallVector<StringRef> meshAxisNames;
  SmallVector<int64_t, 6> meshShape;
  for (const auto &axis : meshAxisAttrs) {
    meshAxisNames.push_back(axis.getName());
    meshShape.push_back(axis.getSize());
  }

  SmallVector<int64_t, 6> strides = computeMeshStrides(meshShape);

  auto meshAxes = shardingAttr.getDimShardings()[dimension].getAxes();
  assert(meshAxes.size() == 1); // TODO: support multiple mesh axes
  DenseMap<StringRef, int64_t> meshAxisToIndex;
  for (size_t i = 0; i < meshAxisNames.size(); ++i)
    meshAxisToIndex[meshAxisNames[i]] = i;
  int64_t axisIndex = meshAxisToIndex[meshAxes[0].getName()];

  SmallVector<int64_t, 16> flatPairs;
  for (int64_t srcId = 0; srcId < meshAttr.getTotalSize(); ++srcId) {
    SmallVector<int64_t, 6> idx(meshShape.size());
    int64_t tmp = srcId;
    for (size_t i = 0; i < meshShape.size(); ++i) {
      idx[i] = tmp / strides[i];
      tmp %= strides[i];
    }

    // Get current position along the axis we're shifting on
    int64_t axisSize = meshShape[axisIndex];
    int64_t srcCoord = idx[axisIndex];
    int64_t midPoint = axisSize / 2;

    // Calculate destination coordinate
    int64_t dstCoord;

    if (splitHalfComm) {
      // For split half communication:
      // - Left half (srcCoord < midPoint) communicates to the left
      // - Right half (srcCoord >= midPoint) communicates to the right
      // - No communication across the boundary

      if (srcCoord < midPoint) {
        // Left half always communicates to the left
        dstCoord = (srcCoord - 1 + axisSize) % axisSize;

        // Skip if this would cross the boundary to right half
        if (dstCoord >= midPoint)
          continue;
      } else {
        // Right half always communicates to the right
        dstCoord = (srcCoord + 1) % axisSize;

        // Skip if this would cross the boundary to left half
        if (dstCoord < midPoint)
          continue;
      }
    } else {
      if (leftToRight) {
        dstCoord = (srcCoord + 1) % axisSize;
      } else {
        dstCoord = (srcCoord - 1 + axisSize) % axisSize;
      }

      if (onlyEdges) {
        if (leftToRight) {
          if (!(srcCoord == axisSize - 1 && dstCoord == 0))
            continue;
        } else {
          if (!(srcCoord == 0 && dstCoord == axisSize - 1))
            continue;
        }
      }
    }

    // Calculate the full destination ID
    int64_t dstId = 0;
    for (size_t i = 0; i < meshShape.size(); ++i) {
      int64_t coord = (i == axisIndex) ? dstCoord : idx[i];
      dstId += coord * strides[i];
    }

    // Add the pair in the correct order based on leftToRight
    flatPairs.emplace_back(dstId);
    flatPairs.emplace_back(srcId);
  }

  return flatPairs;
}

void updateManualComputationAxesShape(TensorShardingAttr shardingAttr,
                                      PatternRewriter &rewriter, Operation *op,
                                      SmallVector<StringAttr> &manualAxes,
                                      SmallVectorImpl<int64_t> &localShape,
                                      int64_t dimension) {
  TensorShardingAttr op_shardings[] = {shardingAttr};

  auto meshAttr = mlir::sdy::getCommonMesh(op_shardings, op_shardings, op);
  assert(meshAttr);

  for (auto meshAxis : meshAttr.getAxes()) {
    manualAxes.push_back(rewriter.getStringAttr(meshAxis.getName()));
  }

  for (int i = 0; i < localShape.size(); i++) {
    localShape[i] /= getNumDevicesAlongDimension(shardingAttr, i, op);
  }
}

void generateCommPatternForNonEdges(
    PatternRewriter &rewriter, Operation *op,
    stablehlo::PartitionIdOp partitionId, stablehlo::ConstantOp zero,
    Value superSliceInnerArg, Value midOpInnerArg,
    TensorShardingAttr opSharding, int concatDim, int paddedBoundarySize,
    int numDevicesAlongDimension, int ndims, ArrayRef<int64_t> localRetShape,
    Value leftSide, int &channel_id) {
  auto sourceTargetPairsVec =
      generateShiftPairs(opSharding, concatDim, op, /*leftToRight*/ true,
                         /*onlyEdges*/ false, /*splitHalfComm*/ true);
  auto sourceTargetPairs = DenseIntElementsAttr::get(
      RankedTensorType::get(
          {(int64_t)(sourceTargetPairsVec.size() / 2), (int64_t)2},
          rewriter.getI64Type()),
      sourceTargetPairsVec);

  SmallVector<int64_t> innerStrides(ndims, 1);

  auto partitionIdType = partitionId.getType();
  auto alpha = stablehlo::ConstantOp::create(
      rewriter, op->getLoc(), partitionIdType,
      cast<ElementsAttr>(makeAttr(
          partitionIdType, 2 * paddedBoundarySize / numDevicesAlongDimension)));

  // pId % numDevicesAlongDimension
  auto pidRem = stablehlo::RemOp::create(
      rewriter, op->getLoc(), partitionId,
      stablehlo::ConstantOp::create(
          rewriter, op->getLoc(), partitionIdType,
          cast<ElementsAttr>(
              makeAttr(partitionIdType, numDevicesAlongDimension))));

  auto numDevicesAlongDimension_2 = stablehlo::ConstantOp::create(
      rewriter, op->getLoc(), partitionIdType,
      cast<ElementsAttr>(
          makeAttr(partitionIdType, numDevicesAlongDimension / 2)));
  auto isLeftBlock = stablehlo::CompareOp::create(
      rewriter, op->getLoc(), leftSide, numDevicesAlongDimension_2,
      stablehlo::ComparisonDirection::LT);

  auto commShape = llvm::to_vector(
      cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
  commShape[concatDim] = paddedBoundarySize;
  Type ifTypesCommSelect[] = {RankedTensorType::get(
      commShape,
      cast<RankedTensorType>(superSliceInnerArg.getType()).getElementType())};
  auto ifCondCommSelect = stablehlo::IfOp::create(
      rewriter, op->getLoc(), ifTypesCommSelect, isLeftBlock);

  {
    rewriter.createBlock(&ifCondCommSelect.getTrueBranch(),
                         ifCondCommSelect.getTrueBranch().begin());

    SmallVector<int64_t> innerStarts(ndims, 0);
    SmallVector<int64_t> innerLimits = llvm::to_vector(
        cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
    innerStarts[concatDim] = innerLimits[concatDim] - paddedBoundarySize;

    auto leftSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), superSliceInnerArg,
                                   innerStarts, innerLimits, innerStrides);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                leftSlice->getResults());
  }

  {
    rewriter.createBlock(&ifCondCommSelect.getFalseBranch(),
                         ifCondCommSelect.getFalseBranch().begin());

    SmallVector<int64_t> innerStarts(ndims, 0);
    SmallVector<int64_t> innerLimits = llvm::to_vector(
        cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
    innerLimits[concatDim] = paddedBoundarySize;

    auto rightSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), superSliceInnerArg,
                                   innerStarts, innerLimits, innerStrides);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                rightSlice->getResults());
  }

  rewriter.setInsertionPointAfter(ifCondCommSelect);

  auto cperm = stablehlo::CollectivePermuteOp::create(
      rewriter, op->getLoc(), ifCondCommSelect.getResults()[0],
      sourceTargetPairs,
      stablehlo::ChannelHandleAttr::get(op->getContext(), /*handle*/ channel_id,
                                        /*type*/ 0));
  channel_id++;

  Type ifTypes[] = {RankedTensorType::get(
      localRetShape,
      cast<RankedTensorType>(superSliceInnerArg.getType()).getElementType())};
  auto ifCond =
      stablehlo::IfOp::create(rewriter, op->getLoc(), ifTypes, isLeftBlock);
  stablehlo::ReturnOp::create(rewriter, op->getLoc(), ifCond->getResults());

  // we start with               [ superSliceInnerArg ].           : Length SS
  // [superslice] and       we want. [ left  ][                    ][ right ].
  // : Length RS [retshape == superslice + 2 * paddedBounarySize]

  // We assume left and right both fit in < 1 shard for simplicity
  // The result indexes into [i*RS : (i+1):RS], right input indexes [i*SS :
  // (i+1):SS] Consider the case where we are in the middle region, we know i !=
  // 0 and i != N-1, where N is total number of shards in this dimension

  // Let us now ask the question of which data we need for our result (assuming
  // not left/right), and size of pad is nonzero Since we want to store
  // result[i*RS : (i+1):RS], we want to load from input[(i-1)*RS : i:RS] Let's
  // solve for the boundaries. What is the left node L containing the start of
  // our data, and at what offset
  //.   L*SS + offset == (i-1) * RS, where offset < SS
  //   -> L = [ (i-1) * RS ] / SS;  offset = [ (i-1) * RS ] % SS

  // Now consider the fact that we have a symmetric node count. Combined with
  // the fact we have a left/right within a node, means we only need to look to
  // ourselves or our leftmost neighbor (if on left), or rightmost neighbor (if
  // on the right).

  // The leftmost node (not handled in this function), will get data from <left
  // source> and the first (RS / numDevicesAlongDimension - left) elements from
  // itself The second node will get the last [SS / numDevicesAlongDimension -
  // (RS / numDevicesAlongDimension - left)] elems from the leftmost node,
  //.   and keep the first RS / numDevicesAlongDimension - [SS /
  // numDevicesAlongDimension - (RS / numDevicesAlongDimension - left)] elems
  // from itself .                       = left -

  // Case I: for the left part of the comm
  {
    rewriter.createBlock(&ifCond.getTrueBranch(),
                         ifCond.getTrueBranch().begin());

    Value concatArgs[] = {cperm, midOpInnerArg};
    auto innerConcat = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);

    SmallVector<Value> dynamicSliceStartSlices(ndims, zero);

    dynamicSliceStartSlices[concatDim] =
        stablehlo::MulOp::create(rewriter, op->getLoc(), pidRem, alpha);

    auto slicedPart = stablehlo::DynamicSliceOp::create(
        rewriter, op->getLoc(), innerConcat, dynamicSliceStartSlices,
        localRetShape);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                slicedPart->getResults());
  }

  // Case II: for the right part of the comm
  {
    rewriter.createBlock(&ifCond.getFalseBranch(),
                         ifCond.getFalseBranch().begin());

    Value concatArgs[] = {midOpInnerArg, cperm};
    auto innerConcat = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);

    SmallVector<Value> dynamicSliceStartSlices(ndims, zero);
    auto limitIndex =
        stablehlo::MulOp::create(rewriter, op->getLoc(), pidRem, alpha);
    auto constVal = stablehlo::ConstantOp::create(
        rewriter, op->getLoc(), partitionIdType,
        cast<ElementsAttr>(makeAttr(
            partitionIdType, cast<RankedTensorType>(innerConcat.getType())
                                     .getShape()[concatDim] -
                                 localRetShape[concatDim])));

    dynamicSliceStartSlices[concatDim] = stablehlo::SubtractOp::create(
        rewriter, op->getLoc(), constVal, limitIndex);

    auto slicedPart = stablehlo::DynamicSliceOp::create(
        rewriter, op->getLoc(), innerConcat, dynamicSliceStartSlices,
        localRetShape);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                slicedPart->getResults());
  }

  rewriter.setInsertionPointAfter(ifCond);
  return;
}

mlir::ResultRange
wrapCommPatternForEdges(PatternRewriter &rewriter, Operation *op,
                        stablehlo::PartitionIdOp partitionId,
                        stablehlo::ConstantOp zero, Value superSliceInnerArg,
                        Value midOpInnerArg, TensorShardingAttr opSharding,
                        int concatDim, int N, int numDevicesAlongDimension,
                        int ndims, int T, ArrayRef<int64_t> localRetShape,
                        Value isLeftSide, int &channel_id,
                        bool returnResults = true) {
  auto elemType =
      cast<RankedTensorType>(superSliceInnerArg.getType()).getElementType();

  auto commResultShape = llvm::to_vector(
      cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
  commResultShape[concatDim] = N;

  Type ifTypesCommSelect[] = {RankedTensorType::get(commResultShape, elemType)};
  auto ifCondCommSelect = stablehlo::IfOp::create(
      rewriter, op->getLoc(), ifTypesCommSelect, isLeftSide);

  SmallVector<int64_t> innerStrides(ndims, 1);

  {
    rewriter.createBlock(&ifCondCommSelect.getTrueBranch(),
                         ifCondCommSelect.getTrueBranch().begin());

    SmallVector<int64_t> innerStarts1(ndims, 0);
    SmallVector<int64_t> innerLimits1 = llvm::to_vector(
        cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
    innerLimits1[concatDim] = N;
    auto endSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), superSliceInnerArg,
                                   innerStarts1, innerLimits1, innerStrides);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(), endSlice->getResults());
  }

  {
    rewriter.createBlock(&ifCondCommSelect.getFalseBranch(),
                         ifCondCommSelect.getFalseBranch().begin());

    SmallVector<int64_t> innerStarts2(ndims, 0);
    SmallVector<int64_t> innerLimits2 = llvm::to_vector(
        cast<RankedTensorType>(superSliceInnerArg.getType()).getShape());
    innerStarts2[concatDim] = innerLimits2[concatDim] - N;
    auto startSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), superSliceInnerArg,
                                   innerStarts2, innerLimits2, innerStrides);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                startSlice->getResults());
  }

  rewriter.setInsertionPointAfter(ifCondCommSelect);

  auto sourceTargetIdxs =
      generateShiftPairs(opSharding, concatDim, op, true, true);
  auto sourceTargetIdxsTmp =
      generateShiftPairs(opSharding, concatDim, op, false, true);
  sourceTargetIdxs.append(sourceTargetIdxsTmp.begin(),
                          sourceTargetIdxsTmp.end());

  auto commResult = stablehlo::CollectivePermuteOp::create(
      rewriter, op->getLoc(), ifCondCommSelect.getResults()[0],
      DenseIntElementsAttr::get(
          RankedTensorType::get(
              {(int64_t)(sourceTargetIdxs.size() / 2), (int64_t)2},
              rewriter.getI64Type()),
          sourceTargetIdxs),
      stablehlo::ChannelHandleAttr::get(op->getContext(), /*handle*/ channel_id,
                                        /*type*/ 0));
  channel_id++;

  Type ifTypes[] = {RankedTensorType::get(localRetShape, elemType)};
  auto ifCondInner =
      stablehlo::IfOp::create(rewriter, op->getLoc(), ifTypes, isLeftSide);

  if (returnResults)
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                ifCondInner->getResults());

  {
    rewriter.createBlock(&ifCondInner.getTrueBranch(),
                         ifCondInner.getTrueBranch().begin());

    Value concatArgs[2];
    concatArgs[0] = commResult;

    if ((T / numDevicesAlongDimension) - N ==
        cast<RankedTensorType>(midOpInnerArg.getType()).getShape()[concatDim]) {
      concatArgs[1] = midOpInnerArg;
    } else {
      SmallVector<int64_t> innerStarts3(ndims, 0);
      SmallVector<int64_t> innerLimits3 = llvm::to_vector(
          cast<RankedTensorType>(midOpInnerArg.getType()).getShape());
      innerLimits3[concatDim] = (T / numDevicesAlongDimension) - N;

      auto lhsRightSlice =
          stablehlo::SliceOp::create(rewriter, op->getLoc(), midOpInnerArg,
                                     innerStarts3, innerLimits3, innerStrides);
      concatArgs[1] = lhsRightSlice;
    }

    auto finalResult = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                finalResult->getResults());
  }

  {
    rewriter.createBlock(&ifCondInner.getFalseBranch(),
                         ifCondInner.getFalseBranch().begin());

    Value concatArgs[2];
    concatArgs[1] = commResult;

    if (N - 2 * N / numDevicesAlongDimension == 0) {
      concatArgs[0] = midOpInnerArg;
    } else {
      SmallVector<int64_t> innerStarts4(ndims, 0);
      SmallVector<int64_t> innerLimits4 = llvm::to_vector(
          cast<RankedTensorType>(midOpInnerArg.getType()).getShape());
      innerStarts4[concatDim] = N - (2 * N / numDevicesAlongDimension);

      auto rhsLeftSlice =
          stablehlo::SliceOp::create(rewriter, op->getLoc(), midOpInnerArg,
                                     innerStarts4, innerLimits4, innerStrides);
      concatArgs[0] = rhsLeftSlice;
    }

    auto finalResult = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                finalResult->getResults());
  }

  rewriter.setInsertionPointAfter(ifCondInner);
  return ifCondInner->getResults();
}

mlir::ResultRange
extendCommPatternForEdges(PatternRewriter &rewriter, Operation *op,
                          stablehlo::PartitionIdOp partitionId,
                          stablehlo::ConstantOp zero, Value innerArg,
                          TensorShardingAttr opSharding, int concatDim, int N,
                          int numDevicesAlongDimension, int ndims, int T,
                          ArrayRef<int64_t> localRetShape, Value isLeftSide,
                          bool returnResults = true) {
  auto elemType = cast<RankedTensorType>(innerArg.getType()).getElementType();

  SmallVector<int64_t> innerStrides(ndims, 1);

  Type ifTypes[] = {RankedTensorType::get(localRetShape, elemType)};
  auto ifCondInner =
      stablehlo::IfOp::create(rewriter, op->getLoc(), ifTypes, isLeftSide);
  if (returnResults)
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                ifCondInner->getResults());

  {
    rewriter.createBlock(&ifCondInner.getTrueBranch(),
                         ifCondInner.getTrueBranch().begin());

    SmallVector<int64_t> innerStarts1(ndims, 0);
    SmallVector<int64_t> innerLimits1 =
        llvm::to_vector(cast<RankedTensorType>(innerArg.getType()).getShape());
    innerLimits1[concatDim] = N;
    auto startSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), innerArg,
                                   innerStarts1, innerLimits1, innerStrides);

    Value concatArgs[2];
    concatArgs[0] = startSlice;
    if ((T / numDevicesAlongDimension) - N ==
        cast<RankedTensorType>(innerArg.getType()).getShape()[concatDim]) {
      concatArgs[1] = innerArg;
    } else {
      SmallVector<int64_t> innerStarts3(ndims, 0);
      SmallVector<int64_t> innerLimits3 = llvm::to_vector(
          cast<RankedTensorType>(innerArg.getType()).getShape());
      innerLimits3[concatDim] = (T / numDevicesAlongDimension) - N;

      auto lhsRightSlice =
          stablehlo::SliceOp::create(rewriter, op->getLoc(), innerArg,
                                     innerStarts3, innerLimits3, innerStrides);
      concatArgs[1] = lhsRightSlice;
    }

    auto finalResult = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                finalResult->getResults());
  }

  {
    rewriter.createBlock(&ifCondInner.getFalseBranch(),
                         ifCondInner.getFalseBranch().begin());

    SmallVector<int64_t> innerStarts2(ndims, 0);
    SmallVector<int64_t> innerLimits2 =
        llvm::to_vector(cast<RankedTensorType>(innerArg.getType()).getShape());
    innerStarts2[concatDim] = innerLimits2[concatDim] - N;
    auto endSlice =
        stablehlo::SliceOp::create(rewriter, op->getLoc(), innerArg,
                                   innerStarts2, innerLimits2, innerStrides);

    Value concatArgs[2];
    concatArgs[1] = endSlice;

    if (N - 2 * N / numDevicesAlongDimension == 0) {
      concatArgs[0] = innerArg;
    } else {
      SmallVector<int64_t> innerStarts4(ndims, 0);
      SmallVector<int64_t> innerLimits4 = llvm::to_vector(
          cast<RankedTensorType>(innerArg.getType()).getShape());
      innerStarts4[concatDim] = N - (2 * N / numDevicesAlongDimension);

      auto rhsLeftSlice =
          stablehlo::SliceOp::create(rewriter, op->getLoc(), innerArg,
                                     innerStarts4, innerLimits4, innerStrides);
      concatArgs[0] = rhsLeftSlice;
    }

    auto finalResult = stablehlo::ConcatenateOp::create(rewriter, op->getLoc(),
                                                        concatArgs, concatDim);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(),
                                finalResult->getResults());
  }

  rewriter.setInsertionPointAfter(ifCondInner);
  return ifCondInner->getResults();
}

Value padWithUndefinedValueInDim(PatternRewriter &rewriter, Location loc,
                                 Value val,
                                 mlir::sdy::TensorShardingAttr sharding,
                                 int64_t dim, int64_t leftPad,
                                 int64_t rightPad) {

  if (leftPad == 0 && rightPad == 0)
    return val;

  auto RT0 = cast<RankedTensorType>(val.getType());
  auto ndims = RT0.getShape().size();

  if (auto sl = val.getDefiningOp<stablehlo::SliceOp>()) {
    auto RTOp = sl.getOperand().getType();
    if (sl.getStrides()[dim] == 1 && sl.getStartIndices()[dim] <= leftPad &&
        RTOp.getShape()[dim] - sl.getLimitIndices()[dim] <= rightPad &&
        (leftPad - sl.getStartIndices()[dim] > 0 ||
         rightPad - (RTOp.getShape()[dim] - sl.getLimitIndices()[dim]) > 0)) {
      SmallVector<int64_t> newStart = llvm::to_vector(sl.getStartIndices());
      SmallVector<int64_t> newLimit = llvm::to_vector(sl.getLimitIndices());
      SmallVector<int64_t> newStrides = llvm::to_vector(sl.getStrides());
      newStart[dim] = 0;
      newLimit[dim] = RTOp.getShape()[dim];
      bool needsSlice = false;
      leftPad -= sl.getStartIndices()[dim];
      rightPad -= RTOp.getShape()[dim] - sl.getLimitIndices()[dim];
      for (int i = 0; i < newStart.size(); i++) {
        if (newStart[i] != 0 || newLimit[i] != RTOp.getShape()[i] ||
            newStrides[i] != 1) {
          needsSlice = true;
          break;
        }
      }
      if (needsSlice) {
        auto newSlice = stablehlo::SliceOp::create(
            rewriter, loc, sl.getOperand(), newStart, newLimit, newStrides);
        sdy::setSharding(newSlice, sharding);
        val = newSlice;
      } else {
        val = sl.getOperand();
      }
    }
  }

  if (leftPad == 0 && rightPad == 0)
    return val;

  RT0 = cast<RankedTensorType>(val.getType());
  SmallVector<int64_t> newShape = llvm::to_vector(RT0.getShape());
  newShape[dim] += leftPad + rightPad;
  auto RT1 = RankedTensorType::get(newShape, RT0.getElementType());

  DenseElementsAttr elem;
  if (matchPattern(val, m_Constant(&elem))) {
    if (elem.isSplat()) {
      auto newCst = stablehlo::ConstantOp::create(rewriter, loc, RT1,
                                                  elem.resizeSplat(RT1));
      if (sharding)
        sdy::setSharding(newCst, sharding);
      return newCst;
    }
  }

  if (auto sdyConstant = val.getDefiningOp<sdy::ConstantOp>()) {
    auto elem = sdyConstant.getValue();
    if (elem.isSplat()) {
      auto newCst = stablehlo::ConstantOp::create(
          rewriter, loc, RT1, cast<DenseElementsAttr>(elem).resizeSplat(RT1));
      if (sharding)
        sdy::setSharding(newCst, sharding);
      return newCst;
    }
  }

  SmallVector<int64_t> padLow(ndims, 0);
  SmallVector<int64_t> padHigh(ndims, 0);
  SmallVector<int64_t> padInner(ndims, 0);

  padLow[dim] = leftPad;
  padHigh[dim] = rightPad;

  auto zero = stablehlo::ConstantOp::create(
      rewriter, loc,
      cast<ElementsAttr>(
          makeAttr(RankedTensorType::get({}, RT0.getElementType()), 0)));

  auto pad = stablehlo::PadOp::create(rewriter, loc, val, zero, padLow, padHigh,
                                      padInner);
  if (sharding)
    sdy::setSharding(pad, sharding);
  assert(RT1 == pad.getType());
  return pad;
}

// TODO: we might need to update this to use the generalized version for the
// generateShiftPairs function
std::tuple<Value, Value, Value, Value, Value, Value>
getChecksForBoundaries(PatternRewriter &rewriter, Operation *op,
                       stablehlo::PartitionIdOp partitionId,
                       int64_t numDevicesAlongDimension,
                       stablehlo::ConstantOp zero) {
  Value leftSide = stablehlo::RemOp::create(
      rewriter, op->getLoc(), partitionId,
      stablehlo::ConstantOp::create(
          rewriter, op->getLoc(), partitionId.getType(),
          cast<ElementsAttr>(
              makeAttr(partitionId.getType(), numDevicesAlongDimension))));
  Value isLeftSide =
      stablehlo::CompareOp::create(rewriter, op->getLoc(), leftSide, zero,
                                   stablehlo::ComparisonDirection::EQ);

  Value rightSide = stablehlo::AddOp::create(
      rewriter, op->getLoc(), partitionId,
      stablehlo::ConstantOp::create(
          rewriter, op->getLoc(),
          cast<ElementsAttr>(makeAttr(partitionId.getType(), 1))));
  rightSide = stablehlo::RemOp::create(
      rewriter, op->getLoc(), rightSide,
      stablehlo::ConstantOp::create(
          rewriter, op->getLoc(), partitionId.getType(),
          cast<ElementsAttr>(
              makeAttr(partitionId.getType(), numDevicesAlongDimension))));
  Value isRightSide =
      stablehlo::CompareOp::create(rewriter, op->getLoc(), rightSide, zero,
                                   stablehlo::ComparisonDirection::EQ);

  Value isNotLeftSide =
      stablehlo::NotOp::create(rewriter, op->getLoc(), isLeftSide);
  Value isNotRightSide =
      stablehlo::NotOp::create(rewriter, op->getLoc(), isRightSide);

  return {isLeftSide,     isRightSide, isNotLeftSide,
          isNotRightSide, leftSide,    rightSide};
}

//   auto [leftPadding, rightPadding, N, T] =
//      getWrapExtendConfiguration(wrapOperandShape[wrapDimension], lhsValue,
//                                 rhsValue, numDevicesAlongDimension);
std::tuple<int, int, int, int>
getWrapExtendConfiguration(int middleSize, int lhsSize, int rhsSize,
                           int numDevicesAlongDimension) {
  int leftPadding = 0;
  int rightPadding = 0;
  int paddedBoundarySize = lhsSize;

  if (lhsSize != rhsSize) {
    if (lhsSize > rhsSize) {
      rightPadding = lhsSize - rhsSize;
      paddedBoundarySize = lhsSize;
    } else {
      leftPadding = rhsSize - lhsSize;
      paddedBoundarySize = rhsSize;
    }
  }

  auto paddedResultSize = middleSize + 2 * paddedBoundarySize;

  if (paddedResultSize % numDevicesAlongDimension != 0) {
    int extra = ((paddedResultSize / numDevicesAlongDimension) + 1) *
                    numDevicesAlongDimension -
                paddedResultSize;

    if (extra % 2 == 0) {
      leftPadding += extra / 2;
      rightPadding += extra / 2;
      paddedBoundarySize += extra / 2;
      paddedResultSize += extra;
    } else {
      // TODO: handle this if we ever need it. basically we find the nearest
      //       multiple of 2 & numDevicesAlongDimension that is larger than T
      return {-1, -1, -1, -1};
    }
  }

  return {leftPadding, rightPadding, paddedBoundarySize, paddedResultSize};
}

// TODO: check mesh attr and ensure only applied to iota tile
// concat(slice2, op, slice1)
struct PeriodicConcatSimplify
    : public OpRewritePattern<stablehlo::ConcatenateOp> {

  int &channel_id;
  PeriodicConcatSimplify(int &channel_id, MLIRContext *context,
                         PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {
    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    if (concat.getNumOperands() != 3) {
      return failure();
    }

    auto elemType = concat.getType().getElementType();
    auto ndims = concat.getType().getRank();
    auto concatShape = concat.getType().getShape();
    auto concatDim = concat.getDimension();

    auto concatSharding = mlir::sdy::getSharding(concat);
    if (!concatSharding)
      return failure();
    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(concatSharding, concatDim, concat);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    auto allOperands = llvm::to_vector(concat.getOperands());

    auto leftSliceOp = allOperands[0].getDefiningOp<stablehlo::SliceOp>();
    if (!leftSliceOp)
      return failure();
    if (!leftSliceOp->hasOneUse())
      return failure();

    auto midOp = allOperands[1];
    if (!midOp.hasOneUse())
      return failure();

    auto rightSliceOp = allOperands[2].getDefiningOp<stablehlo::SliceOp>();
    if (!rightSliceOp)
      return failure();
    if (!rightSliceOp->hasOneUse())
      return failure();

    if (leftSliceOp.getOperand() != rightSliceOp.getOperand())
      return failure();

    for (int i = 0; i < ndims; i++) {
      if (leftSliceOp.getStrides()[i] != 1)
        return failure();
      if (rightSliceOp.getStrides()[i] != 1)
        return failure();
      if (i == concatDim) {
        if (leftSliceOp.getStartIndices()[i] <
            rightSliceOp.getStartIndices()[i]) {
          return failure();
        }
      } else {
        if (leftSliceOp.getStartIndices()[i] !=
            rightSliceOp.getStartIndices()[i]) {
          return failure();
        }
      }
    }

    Value superSliceOp;

    auto midSliceOp = midOp.getDefiningOp<stablehlo::SliceOp>();
    if (!midSliceOp) {
      superSliceOp = stablehlo::SliceOp::create(
          rewriter, concat.getLoc(), leftSliceOp.getOperand(),
          rightSliceOp.getStartIndices(), leftSliceOp.getLimitIndices(),
          leftSliceOp.getStrides());
    } else {
      if ((leftSliceOp.getOperand() != midSliceOp.getOperand()) ||
          (rightSliceOp.getStartIndices()[concatDim] !=
           midSliceOp.getStartIndices()[concatDim]) ||
          (leftSliceOp.getLimitIndices()[concatDim] !=
           midSliceOp.getLimitIndices()[concatDim])) {
        // We need to compute the global slice
        superSliceOp = stablehlo::SliceOp::create(
            rewriter, concat.getLoc(), leftSliceOp.getOperand(),
            rightSliceOp.getStartIndices(), leftSliceOp.getLimitIndices(),
            leftSliceOp.getStrides());

        if (cast<RankedTensorType>(superSliceOp.getType()).getShape() !=
            cast<RankedTensorType>(midSliceOp.getType()).getShape()) {
          return failure();
        }
      } else {
        superSliceOp = midSliceOp;
      }
    }

    for (int i = 0; i < ndims; i++) {
      if (leftSliceOp.getStrides()[i] != 1 || rightSliceOp.getStrides()[i] != 1)
        return failure();
    }

    for (int i = 0; i < ndims; i++) {
      if (i == concatDim) {
        continue;
      }
      if (rightSliceOp.getStartIndices()[i] !=
          leftSliceOp.getStartIndices()[i]) {
        return failure();
      }
      if (rightSliceOp.getLimitIndices()[i] !=
          leftSliceOp.getLimitIndices()[i]) {
        return failure();
      }
    }

    auto leftSliceSharding = mlir::sdy::getSharding(leftSliceOp);
    if (!leftSliceSharding)
      return failure();
    auto rightSliceSharding = mlir::sdy::getSharding(rightSliceOp);
    if (!rightSliceSharding)
      return failure();
    if (leftSliceSharding != rightSliceSharding) {
      return failure();
    }

    auto midOpSharding = mlir::sdy::getSharding(midOp);
    if (!midOpSharding)
      return failure();
    if (leftSliceSharding != midOpSharding) {
      return failure();
    }

    TensorShardingAttr op_shardings[] = {concatSharding};
    TensorShardingAttr op_shardings_in[] = {concatSharding, concatSharding};
    TensorShardingPerValueAttr in_shardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), op_shardings_in);
    TensorShardingPerValueAttr out_shardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), op_shardings);

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> localShape =
        llvm::to_vector(cast<RankedTensorType>(midOp.getType()).getShape());

    updateManualComputationAxesShape(concatSharding, rewriter, concat,
                                     manualAxes, localShape, concatDim);

    if (numDevicesAlongDimension % 2 != 0) {
      return failure();
    }

    auto [leftPadding, rightPadding, N, T] = getWrapExtendConfiguration(
        cast<RankedTensorType>(midOp.getType()).getShape()[concatDim],
        leftSliceOp.getType().getShape()[concatDim],
        rightSliceOp.getType().getShape()[concatDim], numDevicesAlongDimension);

    if (leftPadding == -1 || rightPadding == -1 || N == -1 || T == -1) {
      return failure();
    }

    SmallVector<int64_t> manualOpRetShape = llvm::to_vector(concatShape);

    bool needsSlice = false;
    SmallVector<int64_t> lowPads(ndims, 0);
    SmallVector<int64_t> highPads(ndims, 0);
    SmallVector<int64_t> interior(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto numDevicesAlongDimension =
          getNumDevicesAlongDimension(concatSharding, i, concat);
      if (i == concatDim)
        continue;
      auto shape_i = cast<RankedTensorType>(midOp.getType()).getShape()[i];
      if (shape_i % numDevicesAlongDimension == 0)
        continue;
      highPads[i] =
          numDevicesAlongDimension - (shape_i % numDevicesAlongDimension);
      manualOpRetShape[i] += highPads[i];
      needsSlice = true;
    }
    if (needsSlice) {
      auto cst = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(),
          cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

      superSliceOp =
          stablehlo::PadOp::create(rewriter, concat.getLoc(), superSliceOp, cst,
                                   lowPads, highPads, interior);

      midOp = stablehlo::PadOp::create(rewriter, concat.getLoc(), midOp, cst,
                                       lowPads, highPads, interior);
    }

    manualOpRetShape[concatDim] = T;

    mlir::Type in_tys[2]{
        getLocalType(cast<RankedTensorType>(superSliceOp.getType()),
                     concatSharding, manualAxes, concat),
        getLocalType(cast<RankedTensorType>(midOp.getType()), concatSharding,
                     manualAxes, concat)};
    mlir::Location in_locs[] = {superSliceOp.getLoc(), midOp.getLoc()};

    auto globalResultType = RankedTensorType::get(manualOpRetShape, elemType);
    auto localResultType =
        getLocalType(globalResultType, concatSharding, manualAxes, concat);

    Value manual_ops[] = {superSliceOp, midOp};
    Type manual_types[] = {globalResultType};
    auto manual = sdy::ManualComputationOp::create(
        rewriter, concat.getLoc(), manual_types, manual_ops, in_shardings,
        out_shardings, manualAxes);

    auto blk = rewriter.createBlock(&manual.getBody(), manual.getBody().begin(),
                                    in_tys, in_locs);
    auto superSliceInnerArg = blk->getArgument(0);
    auto midOpInnerArg = blk->getArgument(1);
    auto partitionId =
        stablehlo::PartitionIdOp::create(rewriter, concat.getLoc());

    auto zero = stablehlo::ConstantOp::create(
        rewriter, concat.getLoc(), rewriter.getZeroAttr(partitionId.getType()));

    auto [isLeftSide, isRightSide, isNotLeftSide, isNotRightSide, leftSide,
          rightSide] = getChecksForBoundaries(rewriter, concat, partitionId,
                                              numDevicesAlongDimension, zero);

    SmallVector<int64_t> innerStrides(ndims, 1);

    if (numDevicesAlongDimension != 2) {
      Type ifTypes[] = {localResultType};
      auto if1 = stablehlo::IfOp::create(
          rewriter, concat.getLoc(), ifTypes,
          stablehlo::AndOp::create(rewriter, concat.getLoc(), isNotLeftSide,
                                   isNotRightSide));

      // if ..... !leftSide  && !rightSide
      {
        rewriter.createBlock(&if1.getTrueBranch(), if1.getTrueBranch().begin());

        generateCommPatternForNonEdges(
            rewriter, concat, partitionId, zero, superSliceInnerArg,
            midOpInnerArg, concatSharding, concatDim, N,
            numDevicesAlongDimension, ndims, localResultType.getShape(),
            leftSide, channel_id);
      }

      // else
      {
        rewriter.createBlock(&if1.getFalseBranch(),
                             if1.getFalseBranch().begin());

        wrapCommPatternForEdges(
            rewriter, concat, partitionId, zero, superSliceInnerArg,
            midOpInnerArg, concatSharding, concatDim, N,
            numDevicesAlongDimension, ndims, T, localResultType.getShape(),
            isLeftSide, channel_id);
      }

      rewriter.setInsertionPointAfter(if1);
      sdy::ReturnOp::create(rewriter, concat.getLoc(), if1->getResults());
    } else {
      auto results = wrapCommPatternForEdges(
          rewriter, concat, partitionId, zero, superSliceInnerArg,
          midOpInnerArg, concatSharding, concatDim, N, numDevicesAlongDimension,
          ndims, T, localResultType.getShape(), isLeftSide, channel_id,
          /*returnResults=*/false);
      sdy::ReturnOp::create(rewriter, concat.getLoc(), results);
    }

    if (concat.getType() != manual->getResult(0).getType()) {
      SmallVector<int64_t> sliceStartIndices(ndims, 0);
      SmallVector<int64_t> sliceLimits =
          llvm::to_vector(concat.getType().getShape());
      if (leftPadding > 0) {
        sliceStartIndices[concatDim] += leftPadding;
        sliceLimits[concatDim] += leftPadding;
      }

      rewriter.setInsertionPointAfter(manual);
      rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          concat, manual->getResults()[0], sliceStartIndices, sliceLimits,
          innerStrides);
    } else {
      rewriter.replaceOp(concat, manual);
    }

    return success();
  }
};

// TODO: check mesh attr and ensure only applied to iota tile
struct WrapCommOptimize : public OpRewritePattern<enzymexla::WrapOp> {

  int &channel_id;
  WrapCommOptimize(int &channel_id, MLIRContext *context,
                   PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(enzymexla::WrapOp wrap,
                                PatternRewriter &rewriter) const override {
    if (wrap->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto elemType = wrap.getType().getElementType();
    auto ndims = wrap.getType().getRank();
    auto wrapOperandShape = wrap.getOperand().getType().getShape();
    auto wrapShape = wrap.getType().getShape();
    auto wrapDimension = wrap.getDimension();
    auto lhsValue = wrap.getLhs();
    auto rhsValue = wrap.getRhs();

    auto wrapSharding = mlir::sdy::getSharding(wrap);
    if (!wrapSharding)
      return failure();

    TensorShardingAttr opShardings[] = {wrapSharding};
    TensorShardingPerValueAttr inShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);
    TensorShardingPerValueAttr outShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> localShape = llvm::to_vector(wrapOperandShape);

    updateManualComputationAxesShape(wrapSharding, rewriter, wrap, manualAxes,
                                     localShape, wrapDimension);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(wrapSharding, wrapDimension, wrap);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          wrap,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    if (numDevicesAlongDimension % 2 != 0) {
      return failure();
    }

    auto [leftPadding, rightPadding, paddedBoundarySize, paddedResultSize] =
        getWrapExtendConfiguration(wrapOperandShape[wrapDimension], lhsValue,
                                   rhsValue, numDevicesAlongDimension);

    if (leftPadding == -1 || rightPadding == -1 || paddedBoundarySize == -1 ||
        paddedResultSize == -1) {
      return failure();
    }

    if (paddedBoundarySize >
        wrapOperandShape[wrapDimension] / numDevicesAlongDimension)
      return rewriter.notifyMatchFailure(
          wrap, "Amount of shift extends past a shard boundary.");

    SmallVector<int64_t> manualOpRetShape = llvm::to_vector(wrapShape);
    Value inputArg = wrap.getOperand();

    bool needsSlice = false;
    SmallVector<int64_t> lowPads(ndims, 0);
    SmallVector<int64_t> highPads(ndims, 0);
    SmallVector<int64_t> interior(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto numDevicesAlongDimension =
          getNumDevicesAlongDimension(wrapSharding, i, wrap);
      if (i == wrapDimension)
        continue;
      if (wrap.getType().getShape()[i] % numDevicesAlongDimension == 0)
        continue;
      highPads[i] = numDevicesAlongDimension -
                    (wrap.getType().getShape()[i] % numDevicesAlongDimension);
      manualOpRetShape[i] += highPads[i];
      needsSlice = true;
    }
    if (needsSlice) {
      inputArg = stablehlo::PadOp::create(
          rewriter, wrap.getLoc(), inputArg,
          stablehlo::ConstantOp::create(
              rewriter, wrap.getLoc(),
              cast<ElementsAttr>(
                  makeAttr(RankedTensorType::get({}, elemType), 0))),
          lowPads, highPads, interior);
    }
    manualOpRetShape[wrapDimension] = paddedResultSize;

    mlir::Type inTys[1]{getLocalType(cast<RankedTensorType>(inputArg.getType()),
                                     wrapSharding, manualAxes, wrap)};
    mlir::Location inLocs[] = {wrap.getLoc()};

    auto globalResultType = RankedTensorType::get(manualOpRetShape, elemType);
    auto localResultType =
        getLocalType(globalResultType, wrapSharding, manualAxes, wrap);

    Value manualOps[] = {inputArg};
    Type manualTypes[] = {globalResultType};
    auto manual = sdy::ManualComputationOp::create(
        rewriter, wrap.getLoc(), manualTypes, manualOps, inShardings,
        outShardings, manualAxes);

    auto blk = rewriter.createBlock(&manual.getBody(), manual.getBody().begin(),
                                    inTys, inLocs);
    auto innerArg = blk->getArgument(0);

    auto partitionId =
        stablehlo::PartitionIdOp::create(rewriter, wrap.getLoc());

    auto zero = stablehlo::ConstantOp::create(
        rewriter, wrap.getLoc(), rewriter.getZeroAttr(partitionId.getType()));

    auto [isLeftSide, isRightSide, isNotLeftSide, isNotRightSide, leftSide,
          rightSide] = getChecksForBoundaries(rewriter, wrap, partitionId,
                                              numDevicesAlongDimension, zero);

    if (numDevicesAlongDimension != 2) {
      Type ifTypes[] = {localResultType};
      auto ifCond = stablehlo::IfOp::create(
          rewriter, wrap.getLoc(), ifTypes,
          stablehlo::AndOp::create(rewriter, wrap.getLoc(), isNotLeftSide,
                                   isNotRightSide));

      {
        rewriter.createBlock(&ifCond.getTrueBranch(),
                             ifCond.getTrueBranch().begin());

        generateCommPatternForNonEdges(
            rewriter, wrap, partitionId, zero, innerArg, innerArg, wrapSharding,
            wrapDimension, paddedBoundarySize, numDevicesAlongDimension, ndims,
            localResultType.getShape(), leftSide, channel_id);
      }

      {
        rewriter.createBlock(&ifCond.getFalseBranch(),
                             ifCond.getFalseBranch().begin());

        wrapCommPatternForEdges(
            rewriter, wrap, partitionId, zero, innerArg, innerArg, wrapSharding,
            wrapDimension, paddedBoundarySize, numDevicesAlongDimension, ndims,
            paddedResultSize, localResultType.getShape(), isLeftSide,
            channel_id);
      }

      rewriter.setInsertionPointAfter(ifCond);
      sdy::ReturnOp::create(rewriter, wrap.getLoc(), ifCond->getResults());
    } else {
      // There are no edges in this case
      auto results = wrapCommPatternForEdges(
          rewriter, wrap, partitionId, zero, innerArg, innerArg, wrapSharding,
          wrapDimension, paddedBoundarySize, numDevicesAlongDimension, ndims,
          paddedResultSize, localResultType.getShape(), isLeftSide, channel_id,
          /*returnResults=*/false);
      sdy::ReturnOp::create(rewriter, wrap.getLoc(), results);
    }

    if (wrap.getType() != manual->getResult(0).getType()) {
      SmallVector<int64_t> sliceStartIndices(ndims, 0);
      SmallVector<int64_t> sliceLimits =
          llvm::to_vector(wrap.getType().getShape());
      SmallVector<int64_t> innerStrides(ndims, 1);

      if (leftPadding > 0) {
        sliceStartIndices[wrapDimension] += leftPadding;
        sliceLimits[wrapDimension] += leftPadding;
      }

      rewriter.setInsertionPointAfter(manual);
      rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          wrap, manual->getResults()[0], sliceStartIndices, sliceLimits,
          innerStrides);
    } else {
      rewriter.replaceOp(wrap, manual);
    }

    return success();
  }
};

struct WrapToPadCommOptimize : public OpRewritePattern<enzymexla::WrapOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::WrapOp wrap,
                                PatternRewriter &rewriter) const override {
    if (wrap->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto elemType = wrap.getType().getElementType();
    auto ndims = wrap.getType().getRank();
    auto wrapOperandShape = wrap.getOperand().getType().getShape();
    auto wrapShape = wrap.getType().getShape();
    auto wrapDimension = wrap.getDimension();

    auto wrapSharding = mlir::sdy::getSharding(wrap);
    if (!wrapSharding)
      return failure();

    auto operandSharding = mlir::sdy::getSharding(wrap.getOperand());
    if (!operandSharding)
      return failure();

    if (operandSharding != wrapSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(wrapSharding, wrapDimension, wrap);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          wrap,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    SmallVector<int64_t> strides(ndims, 1);

    SmallVector<int64_t> leftStarts(ndims, 0);
    SmallVector<int64_t> leftLimits = llvm::to_vector(wrapOperandShape);
    leftLimits[wrapDimension] = wrap.getRhs();

    auto leftSliceOp =
        stablehlo::SliceOp::create(rewriter, wrap.getLoc(), wrap.getOperand(),
                                   leftStarts, leftLimits, strides);
    sdy::setSharding(leftSliceOp, wrapSharding);

    SmallVector<int64_t> rightStarts(ndims, 0);
    SmallVector<int64_t> rightLimits = llvm::to_vector(wrapOperandShape);
    rightStarts[wrapDimension] = rightLimits[wrapDimension] - wrap.getLhs();

    auto rightSliceOp =
        stablehlo::SliceOp::create(rewriter, wrap.getLoc(), wrap.getOperand(),
                                   rightStarts, rightLimits, strides);
    sdy::setSharding(rightSliceOp, wrapSharding);

    auto zero = stablehlo::ConstantOp::create(
        rewriter, wrap.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

    SmallVector<int64_t> padLow(ndims, 0);
    SmallVector<int64_t> padHigh(ndims, 0);
    SmallVector<int64_t> padInner(ndims, 0);

    padLow[wrapDimension] = wrapShape[wrapDimension] - wrap.getRhs();
    padHigh[wrapDimension] = 0;
    auto paddedLeftSliceOp = stablehlo::PadOp::create(
        rewriter, wrap.getLoc(), leftSliceOp, zero, padLow, padHigh, padInner);
    sdy::setSharding(paddedLeftSliceOp, wrapSharding);

    padLow[wrapDimension] = 0;
    padHigh[wrapDimension] = wrapShape[wrapDimension] - wrap.getLhs();
    auto paddedRightSliceOp = stablehlo::PadOp::create(
        rewriter, wrap.getLoc(), rightSliceOp, zero, padLow, padHigh, padInner);
    sdy::setSharding(paddedRightSliceOp, wrapSharding);

    padLow[wrapDimension] = wrap.getLhs();
    padHigh[wrapDimension] = wrap.getRhs();
    auto paddedWrapOp =
        stablehlo::PadOp::create(rewriter, wrap.getLoc(), wrap.getOperand(),
                                 zero, padLow, padHigh, padInner);
    sdy::setSharding(paddedWrapOp, wrapSharding);

    auto addOp = stablehlo::AddOp::create(rewriter, wrap.getLoc(),
                                          paddedRightSliceOp, paddedWrapOp);
    mlir::sdy::setSharding(addOp, wrapSharding);

    addOp = stablehlo::AddOp::create(rewriter, wrap.getLoc(), addOp,
                                     paddedLeftSliceOp);
    sdy::setSharding(addOp, wrapSharding);

    rewriter.replaceOp(wrap, addOp);
    return success();
  }
};

// Communication optimization pattern to rewrite wrap operations in terms of
// pad and rotate operations. This can enable better optimization of the
// resulting operations in distributed/sharded contexts.
//
// Pattern: wrap(x, lhs=L, rhs=R) =>
//   p0 = pad(x, lhs=L, rhs=R)
//   p1 = rotate(p0, L)
//   p2 = rotate(p0, -R)
//   result = select based on iota to choose between p1 (left), p0 (middle), p2
//   (right)
//
// Note: Only applied when no sharding is present, to be conservative.
// This pattern is intended to work in conjunction with other communication
// optimization patterns for pad and rotate operations.
struct WrapToRotateOptimize : public OpRewritePattern<enzymexla::WrapOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::WrapOp wrap,
                                PatternRewriter &rewriter) const override {
    // Check if already inside a manual computation
    if (wrap->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto wrapDimension = wrap.getDimension();

    auto wrapSharding = mlir::sdy::getSharding(wrap);
    int64_t numDevicesAlongDimension = -1;
    if (wrapSharding) {
      numDevicesAlongDimension =
          getNumDevicesAlongDimension(wrapSharding, wrapDimension, wrap);
    }

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          wrap,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    auto lhs = wrap.getLhs();
    auto rhs = wrap.getRhs();
    auto wrapShape = wrap.getType().getShape();
    auto operandShape = wrap.getOperand().getType().getShape();

    auto paddedOp =
        padWithUndefinedValueInDim(rewriter, wrap.getLoc(), wrap.getOperand(),
                                   wrapSharding, wrapDimension, lhs, rhs);

    // Create two rotate operations
    auto rotateRhsPart = enzymexla::RotateOp::create(
        rewriter, wrap.getLoc(), paddedOp, static_cast<int32_t>(rhs + lhs),
        static_cast<int32_t>(wrapDimension));
    if (wrapSharding) {
      mlir::sdy::setSharding(rotateRhsPart, wrapSharding);
    }

    auto rotateLhsPart = enzymexla::RotateOp::create(
        rewriter, wrap.getLoc(), paddedOp,
        static_cast<int32_t>(wrapShape[wrapDimension] - lhs - rhs),
        static_cast<int32_t>(wrapDimension));
    if (wrapSharding) {
      mlir::sdy::setSharding(rotateLhsPart, wrapSharding);
    }

    // Create iota along the wrap dimension
    auto iota = stablehlo::IotaOp::create(
        rewriter, wrap.getLoc(),
        RankedTensorType::get(wrapShape, rewriter.getI32Type()), wrapDimension);
    if (wrapSharding) {
      mlir::sdy::setSharding(iota, wrapSharding);
    }

    // Use select to choose between the three parts:
    // - left part (iota < lhs): use rotateLhsPart
    // - middle part (lhs <= iota < lhs + operandShape[dim]): use paddedOp
    // - right part (iota >= lhs + operandShape[dim]): use rotateRhsPart
    auto lhsCheckConstOp = stablehlo::ConstantOp::create(
        rewriter, wrap.getLoc(),
        SplatElementsAttr::get(iota.getType(),
                               rewriter.getI32IntegerAttr(lhs)));
    if (wrapSharding) {
      mlir::sdy::setSharding(lhsCheckConstOp, wrapSharding);
    }

    auto rhsCheckConstOp = stablehlo::ConstantOp::create(
        rewriter, wrap.getLoc(),
        SplatElementsAttr::get(
            iota.getType(),
            rewriter.getI32IntegerAttr(lhs + operandShape[wrapDimension])));
    if (wrapSharding) {
      mlir::sdy::setSharding(rhsCheckConstOp, wrapSharding);
    }

    auto lhsCondOp = stablehlo::CompareOp::create(
        rewriter, wrap.getLoc(), iota, lhsCheckConstOp,
        stablehlo::ComparisonDirection::LT);
    if (wrapSharding) {
      mlir::sdy::setSharding(lhsCondOp, wrapSharding);
    }

    auto midAndLhsCondOp = stablehlo::CompareOp::create(
        rewriter, wrap.getLoc(), iota, rhsCheckConstOp,
        stablehlo::ComparisonDirection::LT);
    if (wrapSharding) {
      mlir::sdy::setSharding(midAndLhsCondOp, wrapSharding);
    }

    auto midAndLhs = stablehlo::SelectOp::create(
        rewriter, wrap.getLoc(), lhsCondOp, rotateLhsPart, paddedOp);
    if (wrapSharding) {
      mlir::sdy::setSharding(midAndLhs, wrapSharding);
    }

    auto result = stablehlo::SelectOp::create(
        rewriter, wrap.getLoc(), midAndLhsCondOp, midAndLhs, rotateRhsPart);
    if (wrapSharding) {
      mlir::sdy::setSharding(result, wrapSharding);
    }

    // Replace the wrap with the select
    rewriter.replaceOp(wrap, result);
    return success();
  }
};

// TODO: check mesh attr and ensure only applied to iota tile
struct ExtendCommOptimize : public OpRewritePattern<enzymexla::ExtendOp> {
  int &channel_id;
  ExtendCommOptimize(int &channel_id, MLIRContext *context,
                     PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}
  LogicalResult matchAndRewrite(enzymexla::ExtendOp extend,
                                PatternRewriter &rewriter) const override {
    if (extend->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto elemType = extend.getType().getElementType();
    auto ndims = extend.getType().getRank();
    auto extendOperandShape = extend.getOperand().getType().getShape();
    auto extendShape = extend.getType().getShape();
    auto extendDimension = extend.getDimension();
    auto lhsValue = extend.getLhs();
    auto rhsValue = extend.getRhs();

    auto extendSharding = mlir::sdy::getSharding(extend);
    if (!extendSharding)
      return failure();

    TensorShardingAttr opShardings[] = {extendSharding};
    TensorShardingPerValueAttr inShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);
    TensorShardingPerValueAttr outShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> localShape = llvm::to_vector(extendOperandShape);

    updateManualComputationAxesShape(extendSharding, rewriter, extend,
                                     manualAxes, localShape, extendDimension);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(extendSharding, extendDimension, extend);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          extend,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    if (numDevicesAlongDimension % 2 != 0) {
      return failure();
    }

    auto [leftPadding, rightPadding, paddedBoundarySize, paddedResultSize] =
        getWrapExtendConfiguration(extendOperandShape[extendDimension],
                                   rhsValue, lhsValue,
                                   numDevicesAlongDimension);

    if (leftPadding == -1 || rightPadding == -1 || paddedBoundarySize == -1 ||
        paddedResultSize == -1) {
      return failure();
    }

    if (paddedBoundarySize >
        extendOperandShape[extendDimension] / numDevicesAlongDimension)
      return rewriter.notifyMatchFailure(
          extend, "Amount of shift extends past a shard boundary.");

    SmallVector<int64_t> manualOpRetShape = llvm::to_vector(extendShape);
    Value inputArg = extend.getOperand();

    bool needsSlice = false;
    SmallVector<int64_t> lowPads(ndims, 0);
    SmallVector<int64_t> highPads(ndims, 0);
    SmallVector<int64_t> interior(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto numDevicesAlongDimension =
          getNumDevicesAlongDimension(extendSharding, i, extend);
      if (i == extendDimension)
        continue;
      if (extend.getType().getShape()[i] % numDevicesAlongDimension == 0)
        continue;
      highPads[i] = numDevicesAlongDimension -
                    (extend.getType().getShape()[i] % numDevicesAlongDimension);
      manualOpRetShape[i] += highPads[i];
      needsSlice = true;
    }
    if (needsSlice) {
      inputArg = stablehlo::PadOp::create(
          rewriter, extend.getLoc(), inputArg,
          stablehlo::ConstantOp::create(
              rewriter, extend.getLoc(),
              cast<ElementsAttr>(
                  makeAttr(RankedTensorType::get({}, elemType), 0))),
          lowPads, highPads, interior);
    }
    manualOpRetShape[extendDimension] = paddedResultSize;

    mlir::Type inTys[1]{getLocalType(cast<RankedTensorType>(inputArg.getType()),
                                     extendSharding, manualAxes, extend)};
    mlir::Location inLocs[] = {extend.getLoc()};

    auto globalResultType = RankedTensorType::get(manualOpRetShape, elemType);
    auto localResultType =
        getLocalType(globalResultType, extendSharding, manualAxes, extend);

    Value manualOps[] = {inputArg};
    Type manualTypes[] = {globalResultType};
    auto manual = sdy::ManualComputationOp::create(
        rewriter, extend.getLoc(), manualTypes, manualOps, inShardings,
        outShardings, manualAxes);

    auto blk = rewriter.createBlock(&manual.getBody(), manual.getBody().begin(),
                                    inTys, inLocs);
    auto innerArg = blk->getArgument(0);

    auto partitionId =
        stablehlo::PartitionIdOp::create(rewriter, extend.getLoc());

    auto zero = stablehlo::ConstantOp::create(
        rewriter, extend.getLoc(), rewriter.getZeroAttr(partitionId.getType()));

    auto [isLeftSide, isRightSide, isNotLeftSide, isNotRightSide, leftSide,
          rightSide] = getChecksForBoundaries(rewriter, extend, partitionId,
                                              numDevicesAlongDimension, zero);

    if (numDevicesAlongDimension != 2) {
      Type ifTypes[] = {localResultType};
      auto ifCond = stablehlo::IfOp::create(
          rewriter, extend.getLoc(), ifTypes,
          stablehlo::AndOp::create(rewriter, extend.getLoc(), isNotLeftSide,
                                   isNotRightSide));

      {
        rewriter.createBlock(&ifCond.getTrueBranch(),
                             ifCond.getTrueBranch().begin());

        generateCommPatternForNonEdges(
            rewriter, extend, partitionId, zero, innerArg, innerArg,
            extendSharding, extendDimension, paddedBoundarySize,
            numDevicesAlongDimension, ndims, localResultType.getShape(),
            leftSide, channel_id);
      }

      {
        rewriter.createBlock(&ifCond.getFalseBranch(),
                             ifCond.getFalseBranch().begin());

        extendCommPatternForEdges(
            rewriter, extend, partitionId, zero, innerArg, extendSharding,
            extendDimension, paddedBoundarySize, numDevicesAlongDimension,
            ndims, paddedResultSize, localResultType.getShape(), isLeftSide);
      }

      rewriter.setInsertionPointAfter(ifCond);
      sdy::ReturnOp::create(rewriter, extend.getLoc(), ifCond->getResults());
    } else {
      auto results = extendCommPatternForEdges(
          rewriter, extend, partitionId, zero, innerArg, extendSharding,
          extendDimension, paddedBoundarySize, numDevicesAlongDimension, ndims,
          paddedResultSize, localResultType.getShape(), isLeftSide,
          /*returnResults=*/false);
      sdy::ReturnOp::create(rewriter, extend.getLoc(), results);
    }

    if (extend.getType() != manual->getResult(0).getType()) {
      SmallVector<int64_t> sliceStartIndices(ndims, 0);
      SmallVector<int64_t> sliceLimits =
          llvm::to_vector(extend.getType().getShape());
      SmallVector<int64_t> innerStrides(ndims, 1);

      if (leftPadding > 0) {
        sliceStartIndices[extendDimension] += leftPadding;
        sliceLimits[extendDimension] += leftPadding;
      }

      rewriter.setInsertionPointAfter(manual);
      rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          extend, manual->getResults()[0], sliceStartIndices, sliceLimits,
          innerStrides);
    } else {
      rewriter.replaceOp(extend, manual);
    }

    return success();
  }
};

struct ExtendToPadCommOptimize : public OpRewritePattern<enzymexla::ExtendOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::ExtendOp extend,
                                PatternRewriter &rewriter) const override {
    if (extend->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto elemType = extend.getType().getElementType();
    auto ndims = extend.getType().getRank();
    auto extendOperandShape = extend.getOperand().getType().getShape();
    auto extendShape = extend.getType().getShape();
    auto extendDimension = extend.getDimension();

    auto extendSharding = mlir::sdy::getSharding(extend);
    if (!extendSharding)
      return failure();

    auto operandSharding = mlir::sdy::getSharding(extend.getOperand());
    if (!operandSharding)
      return failure();

    if (operandSharding != extendSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(extendSharding, extendDimension, extend);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          extend,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    SmallVector<int64_t> strides(ndims, 1);

    SmallVector<int64_t> leftStarts(ndims, 0);
    SmallVector<int64_t> leftLimits = llvm::to_vector(extendOperandShape);
    leftLimits[extendDimension] = extend.getLhs();

    auto leftSliceOp = stablehlo::SliceOp::create(
        rewriter, extend.getLoc(), extend.getOperand(), leftStarts, leftLimits,
        strides);
    sdy::setSharding(leftSliceOp, extendSharding);

    SmallVector<int64_t> rightStarts(ndims, 0);
    SmallVector<int64_t> rightLimits = llvm::to_vector(extendOperandShape);
    rightStarts[extendDimension] =
        rightLimits[extendDimension] - extend.getRhs();

    auto rightSliceOp = stablehlo::SliceOp::create(
        rewriter, extend.getLoc(), extend.getOperand(), rightStarts,
        rightLimits, strides);
    sdy::setSharding(rightSliceOp, extendSharding);

    auto zero = stablehlo::ConstantOp::create(
        rewriter, extend.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

    SmallVector<int64_t> padLow(ndims, 0);
    SmallVector<int64_t> padHigh(ndims, 0);
    SmallVector<int64_t> padInner(ndims, 0);

    padLow[extendDimension] = 0;
    padHigh[extendDimension] = extendShape[extendDimension] - extend.getLhs();
    auto paddedLeftSliceOp =
        stablehlo::PadOp::create(rewriter, extend.getLoc(), leftSliceOp, zero,
                                 padLow, padHigh, padInner);
    sdy::setSharding(paddedLeftSliceOp, extendSharding);

    padLow[extendDimension] = extendShape[extendDimension] - extend.getRhs();
    padHigh[extendDimension] = 0;
    auto paddedRightSliceOp =
        stablehlo::PadOp::create(rewriter, extend.getLoc(), rightSliceOp, zero,
                                 padLow, padHigh, padInner);
    sdy::setSharding(paddedRightSliceOp, extendSharding);

    padLow[extendDimension] = extend.getLhs();
    padHigh[extendDimension] = extend.getRhs();
    auto paddedExtendOp =
        stablehlo::PadOp::create(rewriter, extend.getLoc(), extend.getOperand(),
                                 zero, padLow, padHigh, padInner);
    sdy::setSharding(paddedExtendOp, extendSharding);

    auto addOp = stablehlo::AddOp::create(rewriter, extend.getLoc(),
                                          paddedLeftSliceOp, paddedExtendOp);
    mlir::sdy::setSharding(addOp, extendSharding);

    addOp = stablehlo::AddOp::create(rewriter, extend.getLoc(), addOp,
                                     paddedRightSliceOp);
    sdy::setSharding(addOp, extendSharding);

    rewriter.replaceOp(extend, addOp);
    return success();
  }
};

// Returns the shard that holds all of [start, start + size) along a dimension
// of size `extent` sharded across `numDevices`, if there is one.
static std::optional<int64_t>
singleShardOf(int64_t start, int64_t size, int64_t extent, int64_t numDevices) {
  int64_t shardSize = llvm::divideCeilSigned(extent, numDevices);
  int64_t shard = start / shardSize;
  if ((start + size - 1) / shardSize != shard)
    return std::nullopt;
  return shard;
}

/// Lowers a sharded `extend` to a pad of its operand whose edges are then
/// overwritten, with `dynamic_update_slice`, by the slices of the operand that
/// they repeat. Each edge is read and written at constant offsets, picked so
/// that the read is on the shard that is written to where possible.
struct ExtendToPadCommOptimize2 : public OpRewritePattern<enzymexla::ExtendOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::ExtendOp extend,
                                PatternRewriter &rewriter) const override {
    if (extend->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto ndims = extend.getType().getRank();
    auto extendDimension = extend.getDimension();

    auto extendSharding = mlir::sdy::getSharding(extend);
    if (!extendSharding)
      return failure();

    auto operandSharding = mlir::sdy::getSharding(extend.getOperand());
    if (!operandSharding)
      return failure();

    if (operandSharding != extendSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(extendSharding, extendDimension, extend);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          extend,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    RankedTensorType operandType = extend.getOperand().getType();
    if (!operandType.hasStaticShape())
      return rewriter.notifyMatchFailure(extend,
                                         "Expected static ranked tensor type.");
    int64_t operandSize = operandType.getDimSize(extendDimension);
    int64_t lhs = extend.getLhs();
    int64_t rhs = extend.getRhs();
    if (lhs > operandSize || rhs > operandSize)
      return rewriter.notifyMatchFailure(extend,
                                         "Edge is wider than the operand.");
    int64_t resultSize = operandSize + lhs + rhs;

    Location loc = extend.getLoc();
    Value padded =
        padWithUndefinedValueInDim(rewriter, loc, extend.getOperand(),
                                   extendSharding, extendDimension, lhs, rhs);
    Value current = padded;

    unsigned indexWidth = llvm::isInt<32>(resultSize) ? 32 : 64;
    auto indexType =
        RankedTensorType::get({}, rewriter.getIntegerType(indexWidth));
    Value zero = stablehlo::ConstantOp::create(rewriter, loc,
                                               rewriter.getZeroAttr(indexType));
    SmallVector<int64_t> strides(ndims, 1);

    // Overwrite [offset, offset + size) of `current` with [start, start + size)
    // of the operand along the extended dimension for each non-empty edge.
    struct EdgeSpec {
      int64_t start;
      int64_t size;
      int64_t offset;
    };
    for (EdgeSpec edgeSpec :
         {EdgeSpec{/*start=*/0, lhs, /*offset=*/0},
          EdgeSpec{operandSize - rhs, rhs, operandSize + lhs}}) {
      if (edgeSpec.size == 0)
        continue;
      // `padded` holds the operand `lhs` further along and is sharded like the
      // result. Read the edge from it when that, unlike reading from the
      // operand, stays on the shard that is written to.
      Value source = extend.getOperand();
      int64_t start = edgeSpec.start;
      std::optional<int64_t> target = singleShardOf(
          edgeSpec.offset, edgeSpec.size, resultSize, numDevicesAlongDimension);
      if (target &&
          singleShardOf(start, edgeSpec.size, operandSize,
                        numDevicesAlongDimension) != target &&
          singleShardOf(start + lhs, edgeSpec.size, resultSize,
                        numDevicesAlongDimension) == target) {
        source = padded;
        start += lhs;
      }
      SmallVector<int64_t> starts(ndims, 0);
      SmallVector<int64_t> limits(
          cast<RankedTensorType>(source.getType()).getShape());
      starts[extendDimension] = start;
      limits[extendDimension] = start + edgeSpec.size;
      auto edge = stablehlo::SliceOp::create(rewriter, loc, source, starts,
                                             limits, strides);
      sdy::setSharding(edge, extendSharding);

      SmallVector<Value> offsets(ndims, zero);
      if (edgeSpec.offset != 0) {
        offsets[extendDimension] = stablehlo::ConstantOp::create(
            rewriter, loc, indexType,
            cast<ElementsAttr>(makeAttr(indexType, edgeSpec.offset)));
      }
      auto update = stablehlo::DynamicUpdateSliceOp::create(
          rewriter, loc, current, edge, offsets);
      sdy::setSharding(update, extendSharding);
      current = update;
    }

    rewriter.replaceOp(extend, current);
    return success();
  }
};

struct UpdateWithoutCornersToSelect
    : public OpRewritePattern<enzymexla::UpdateWithoutCornersOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::UpdateWithoutCornersOp extend,
                                PatternRewriter &rewriter) const override {
    if (extend->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto extendSharding = mlir::sdy::getSharding(extend);
    if (!extendSharding)
      return failure();

    auto operandSharding = mlir::sdy::getSharding(extend.getOperand());
    if (!operandSharding)
      return failure();

    if (operandSharding != extendSharding)
      return failure();

    auto updateSharding = mlir::sdy::getSharding(extend.getUpdate());
    if (!updateSharding)
      return failure();

    if (updateSharding != extendSharding)
      return failure();

    mlir::enzyme::commonLowerUpdateWithoutCorners(extend, rewriter);
    return success();
  }
};

// TODO: check mesh attr and ensure only applied to iota tile
struct RotateCommOptimize : public OpRewritePattern<enzymexla::RotateOp> {

  int &channel_id;
  RotateCommOptimize(int &channel_id, MLIRContext *context,
                     PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}
  LogicalResult matchAndRewrite(enzymexla::RotateOp rotate,
                                PatternRewriter &rewriter) const override {
    if (rotate->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    int32_t ndims = rotate.getType().getRank();
    auto elType = rotate.getType().getElementType();
    auto rotateShape = cast<RankedTensorType>(rotate.getType()).getShape();
    auto rotateDimension = rotate.getDimension();

    auto rotateSharding = mlir::sdy::getSharding(rotate);
    if (!rotateSharding)
      return rewriter.notifyMatchFailure(rotate, "No sharding found.");

    TensorShardingAttr opShardings[] = {rotateSharding};
    TensorShardingPerValueAttr inShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);
    TensorShardingPerValueAttr outShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> localShape = llvm::to_vector(rotateShape);

    updateManualComputationAxesShape(rotateSharding, rewriter, rotate,
                                     manualAxes, localShape, rotateDimension);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, rotate);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          rotate,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    SmallVector<int64_t> outputShape = llvm::to_vector(rotateShape);

    int32_t amount = rotate.getAmount();
    bool leftToRight = amount <= outputShape[rotate.getDimension()] / 2;
    if (!leftToRight)
      amount = outputShape[rotate.getDimension()] - amount;
    assert(amount <= outputShape[rotate.getDimension()] / 2);

    bool onlyComm = amount == (outputShape[rotate.getDimension()] /
                               numDevicesAlongDimension);
    if (amount > outputShape[rotate.getDimension()] / numDevicesAlongDimension)
      return rewriter.notifyMatchFailure(
          rotate, "Amount of shift extends past a shard boundary.");

    int32_t rightPadding = 0;
    Value inputArg = rotate.getOperand();
    if (outputShape[rotate.getDimension()] % numDevicesAlongDimension != 0) {
      return rewriter.notifyMatchFailure(
          rotate,
          "Rotation dimension is not divisible by the number of devices");
      // TODO
      int32_t extra =
          ((outputShape[rotateDimension] / numDevicesAlongDimension) + 1) *
          numDevicesAlongDimension;
      rightPadding = extra - outputShape[rotateDimension];
      amount += rightPadding;
      outputShape[rotateDimension] = extra;

      SmallVector<int64_t> padLow(ndims, 0);
      SmallVector<int64_t> padHigh(ndims, 0);
      padHigh[rotateDimension] = rightPadding;
      localShape[rotateDimension] = extra / numDevicesAlongDimension;
      SmallVector<int64_t> padInner(ndims, 0);

      inputArg = stablehlo::PadOp::create(
          rewriter, rotate.getLoc(), rotate.getOperand(),
          stablehlo::ConstantOp::create(
              rewriter, rotate.getLoc(),
              cast<ElementsAttr>(
                  makeAttr(RankedTensorType::get({}, elType), 0))),
          padLow, padHigh, padInner);
    }
    if (amount > localShape[rotate.getDimension()]) {
      return rewriter.notifyMatchFailure(rotate, "No local tensor remaining!");
    }
    bool needsSlice = false;
    SmallVector<int64_t> lowPads(ndims, 0);
    SmallVector<int64_t> highPads(ndims, 0);
    SmallVector<int64_t> interior(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto numDevicesAlongDimension =
          getNumDevicesAlongDimension(rotateSharding, i, rotate);
      if (i == rotateDimension)
        continue;
      if (outputShape[i] % numDevicesAlongDimension == 0)
        continue;
      highPads[i] = numDevicesAlongDimension -
                    (outputShape[i] % numDevicesAlongDimension);
      needsSlice = true;
    }
    if (needsSlice) {
      inputArg = stablehlo::PadOp::create(
          rewriter, rotate.getLoc(), rotate.getOperand(),
          stablehlo::ConstantOp::create(
              rewriter, rotate.getLoc(),
              cast<ElementsAttr>(
                  makeAttr(RankedTensorType::get({}, elType), 0))),
          lowPads, highPads, interior);
    }

    SmallVector<int64_t> innerStrides(ndims, 1);
    mlir::Type inTyps[1]{
        getLocalType(cast<RankedTensorType>(inputArg.getType()), rotateSharding,
                     manualAxes, rotate)};
    mlir::Location inLocs[] = {rotate.getLoc()};

    Value manualOps[] = {inputArg};
    Type manualTypes[] = {inputArg.getType()};
    auto manual = sdy::ManualComputationOp::create(
        rewriter, rotate.getLoc(), manualTypes, manualOps, inShardings,
        outShardings, manualAxes);

    {
      auto blk = rewriter.createBlock(&manual.getBody(),
                                      manual.getBody().begin(), inTyps, inLocs);
      auto innerArg = blk->getArgument(0);

      SmallVector<int64_t> innerStarts(ndims, 0);
      SmallVector<int64_t> innerLimits = llvm::to_vector(
          cast<RankedTensorType>(innerArg.getType()).getShape());
      if (leftToRight) {
        innerLimits[rotate.getDimension()] = amount;
      } else {
        innerStarts[rotate.getDimension()] =
            innerLimits[rotate.getDimension()] - amount;
      }
      auto commSlice =
          stablehlo::SliceOp::create(rewriter, rotate.getLoc(), innerArg,
                                     innerStarts, innerLimits, innerStrides);

      auto sourceTargetIdxs = generateShiftPairs(
          rotateSharding, rotate.getDimension(), rotate, leftToRight, false);

      auto commResult = stablehlo::CollectivePermuteOp::create(
          rewriter, rotate.getLoc(), commSlice,
          DenseIntElementsAttr::get(
              RankedTensorType::get(
                  {(int64_t)(sourceTargetIdxs.size() / 2), (int64_t)2},
                  rewriter.getI64Type()),
              sourceTargetIdxs),
          stablehlo::ChannelHandleAttr::get(rewriter.getContext(),
                                            /*handle*/ channel_id,
                                            /*type*/ 0));
      channel_id++;

      SmallVector<int64_t> innerStartsPresent(ndims, 0);
      SmallVector<int64_t> innerLimitsPresent = llvm::to_vector(
          cast<RankedTensorType>(innerArg.getType()).getShape());
      if (leftToRight) {
        innerStartsPresent[rotate.getDimension()] = amount;
      } else {
        innerLimitsPresent[rotate.getDimension()] =
            innerLimitsPresent[rotate.getDimension()] - amount;
      }

      if (onlyComm) {
        sdy::ReturnOp::create(rewriter, rotate.getLoc(),
                              commResult->getResults());
      } else {
        auto remSlice = stablehlo::SliceOp::create(
            rewriter, rotate.getLoc(), innerArg, innerStartsPresent,
            innerLimitsPresent, innerStrides);

        std::array<Value, 2> concatArgs;
        if (leftToRight)
          concatArgs = {remSlice, commResult};
        else
          concatArgs = {commResult, remSlice};

        auto innerConcat = stablehlo::ConcatenateOp::create(
            rewriter, rotate.getLoc(), concatArgs, rotateDimension);

        sdy::ReturnOp::create(rewriter, rotate.getLoc(),
                              innerConcat->getResults());
      }
    }

    if (manual->getResult(0).getType() != rotate.getType()) {
      rewriter.setInsertionPointAfter(manual);
      SmallVector<int64_t> innerStarts(ndims, 0);
      SmallVector<int64_t> innerLimits =
          llvm::to_vector(rotate.getType().getShape());
      auto sliceRemovePadding = stablehlo::SliceOp::create(
          rewriter, rotate.getLoc(), manual->getResults()[0], innerStarts,
          innerLimits, innerStrides);
      rewriter.replaceOp(rotate, sliceRemovePadding);
    } else {
      rewriter.replaceOp(rotate, manual);
    }

    return success();
  }
};

/// Returns the sharding of `value`. A `stablehlo.while` block argument that
/// has none takes the sharding of the operand it is initialized from.
static sdy::TensorShardingAttr getEffectiveSharding(Value value) {
  while (true) {
    if (auto sharding = sdy::getSharding(value))
      return sharding;
    auto blockArg = dyn_cast<BlockArgument>(value);
    if (!blockArg)
      return nullptr;
    // Only for `stablehlo.while`: this mirrors Shardy's export, which gives
    // the block arguments of that op the sharding of their init operands.
    auto whileOp =
        dyn_cast<stablehlo::WhileOp>(blockArg.getOwner()->getParentOp());
    if (!whileOp)
      return nullptr;
    value = whileOp.getOperand()[blockArg.getArgNumber()];
  }
}

// Is `root` computed from constants alone (including loop-invariant
// `stablehlo.while` arguments initialized from constants)?
static bool isConstantExpression(Value root) {
  SmallVector<Value, 32> worklist{root};
  SmallPtrSet<Value, 32> visited;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    if (auto blockArg = dyn_cast<BlockArgument>(v)) {
      // A `stablehlo.while` argument that the body returns unchanged is its
      // init operand on every iteration; XLA's WhileLoopConstantSinking folds
      // a constant one into the loop.
      auto whileOp =
          dyn_cast<stablehlo::WhileOp>(blockArg.getOwner()->getParentOp());
      if (!whileOp)
        return false;
      unsigned idx = blockArg.getArgNumber();
      Block &body = whileOp.getBody().front();
      if (body.getTerminator()->getOperand(idx) != body.getArgument(idx))
        return false;
      worklist.push_back(whileOp.getOperand()[idx]);
      continue;
    }
    Operation *op = v.getDefiningOp();
    if (!op)
      return false;
    if (isa<stablehlo::ConstantOp, sdy::ConstantOp, stablehlo::IotaOp>(op))
      continue;
    if (op->getNumOperands() == 0 || op->getNumRegions() != 0 ||
        !mlir::isPure(op))
      return false;
    llvm::append_range(worklist, op->getOperands());
  }
  return true;
}

// Can an `_SPMDInternalOp_*` call whose results have `resultSharding` take
// `operand`? XLA exchanges the halos between the shards of the operand, as
// the operand itself is sharded, and takes the results to be laid out the
// same way (ConstructHaloExchangeSuperShard in XLA's custom_call_handler.cc):
// the operand has to carry the sharding of the results. A constant expression
// does not qualify either. XLA simplifies it before partitioning, after which
// the operand need not carry that sharding, and data known at compile time
// needs no exchange in the first place.
static bool isValidSpmdHaloOperand(Value operand,
                                   sdy::TensorShardingAttr resultSharding) {
  return getEffectiveSharding(operand) == resultSharding &&
         !isConstantExpression(operand);
}

struct SpmdHaloShardBounds {
  int64_t shardSize;
  int64_t participatingShards;
  int64_t lastShardSize;
};

// Computes the per-shard size, participating shard count, and final
// participating shard size along `dim`, matching XLA SPMD's
// ConstructHaloExchangeSuperShard and MultiPad bounds checks.
static SpmdHaloShardBounds getSpmdHaloShardBounds(int64_t fullSize,
                                                  int64_t numDevicesAlongDim) {
  int64_t shardSize = (fullSize + numDevicesAlongDim - 1) / numDevicesAlongDim;
  int64_t participatingShards = (fullSize + shardSize - 1) / shardSize;
  int64_t lastShardSize =
      (fullSize % participatingShards == 0)
          ? shardSize
          : (fullSize - (participatingShards - 1) * shardSize);
  return {shardSize, participatingShards, lastShardSize};
}

struct RotateSpmdOptimize : public OpRewritePattern<enzymexla::RotateOp> {
  int64_t bufferize;
  BlockOpOrder *blockOrder;
  RotateSpmdOptimize(int64_t bufferize, MLIRContext *context,
                     BlockOpOrder *blockOrder = nullptr,
                     PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), bufferize(bufferize),
        blockOrder(blockOrder) {}

  // Redirects the uses of the call's operand that the call properly dominates
  // to `neutral`, the result of the call that equals its operand.
  void replaceDominatedOperandUses(PatternRewriter &rewriter,
                                   stablehlo::CustomCallOp ccall,
                                   Value neutral) const {
    std::optional<DominanceInfo> domInfo;
    rewriter.replaceUsesWithIf(
        ccall.getOperands()[0], neutral, [&](OpOperand &use) {
          Operation *user = use.getOwner();
          if (isHaloExchangeOp(user))
            return false;
          if (blockOrder)
            return blockOrder->properlyDominates(ccall, user, domInfo);
          if (!domInfo)
            domInfo.emplace();
          return domInfo->properlyDominates(ccall, user);
        });
  }

  LogicalResult matchAndRewrite(enzymexla::RotateOp rotate,
                                PatternRewriter &rewriter) const override {
    if (rotate->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto ty = dyn_cast<RankedTensorType>(rotate.getType());
    if (!ty || !ty.hasStaticShape())
      return rewriter.notifyMatchFailure(rotate,
                                         "Expected static ranked tensor type.");
    auto rotateDimension = rotate.getDimension();
    if (rotateDimension < 0 || rotateDimension >= ty.getRank())
      return rewriter.notifyMatchFailure(rotate,
                                         "Rotate dimension out of range.");
    int64_t fullSize = ty.getDimSize(rotateDimension);
    auto rotateAmount = rotate.getAmount();
    if (rotateAmount == 0) {
      rewriter.replaceOp(rotate, rotate.getOperand());
      return success();
    }
    if (fullSize <= 0 || rotateAmount < 0 || rotateAmount >= fullSize)
      return rewriter.notifyMatchFailure(rotate,
                                         "Invalid rotate size or amount.");

    auto rotateSharding = mlir::sdy::getSharding(rotate);
    if (!rotateSharding)
      return rewriter.notifyMatchFailure(rotate, "No sharding found.");

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, rotate);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          rotate,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }
    if (!isValidSpmdHaloOperand(rotate.getOperand(), rotateSharding)) {
      return rewriter.notifyMatchFailure(
          rotate, "Operand cannot take part in a halo exchange.");
    }

    auto bounds = getSpmdHaloShardBounds(fullSize, numDevicesAlongDimension);
    int64_t last_shard_size = bounds.lastShardSize;

    if (last_shard_size > 0 && rotateAmount <= last_shard_size) {
      // Our op is rotate left:
      std::string opaque =
          "dimension=" + std::to_string(rotateDimension) +
          ",left_amount=" + std::to_string(rotateAmount) +
          ",right_amount=0,bufferize=" + std::to_string(bufferize);

      auto fnSym = rewriter.getStringAttr(kSpmdInternalOpMultiRotate);

      SmallVector<Type, 2> resultTypes(rotateAmount + 1, rotate.getType());

      // Replace with a custom call
      auto ccall = stablehlo::CustomCallOp::create(
          rewriter, rotate.getLoc(), resultTypes, rotate->getOperands(), fnSym,
          /*has_side_effect=*/rewriter.getBoolAttr(false),
          /*backend_config=*/rewriter.getStringAttr(opaque),
          /*api_version=*/nullptr,
          /*called_computations=*/nullptr,
          /*operand_layouts=*/nullptr,
          /*result_layouts=*/nullptr,
          /*output_operand_aliases=*/nullptr,
          /*result_tilings*/ nullptr);

      SmallVector<sdy::TensorShardingAttr> newShardings(rotateAmount + 1,
                                                        rotateSharding);
      mlir::sdy::setShardings(ccall, sdy::TensorShardingPerValueAttr::get(
                                         rotate.getContext(), newShardings));
      rewriter.replaceOp(rotate, ValueRange(ccall->getResults()[0]));

      replaceDominatedOperandUses(rewriter, ccall,
                                  ccall.getResult(rotateAmount));
      return success();
    }

    if (last_shard_size > 0 && fullSize - rotateAmount <= last_shard_size) {
      int64_t right_amount = fullSize - rotateAmount;
      // Our op is rotate left:
      std::string opaque =
          "dimension=" + std::to_string(rotateDimension) +
          ",left_amount=0,right_amount=" + std::to_string(right_amount) +
          ",bufferize=" + std::to_string(bufferize);

      auto fnSym = rewriter.getStringAttr(kSpmdInternalOpMultiRotate);

      SmallVector<Type, 2> resultTypes(right_amount + 1, rotate.getType());

      // Replace with a custom call
      auto ccall = stablehlo::CustomCallOp::create(
          rewriter, rotate.getLoc(), resultTypes, rotate->getOperands(), fnSym,
          /*has_side_effect=*/rewriter.getBoolAttr(false),
          /*backend_config=*/rewriter.getStringAttr(opaque),
          /*api_version=*/nullptr,
          /*called_computations=*/nullptr,
          /*operand_layouts=*/nullptr,
          /*result_layouts=*/nullptr,
          /*output_operand_aliases=*/nullptr,
          /*result_tilings*/ nullptr);

      SmallVector<sdy::TensorShardingAttr> newShardings(right_amount + 1,
                                                        rotateSharding);
      mlir::sdy::setShardings(ccall, sdy::TensorShardingPerValueAttr::get(
                                         rotate.getContext(), newShardings));
      rewriter.replaceOp(rotate, ValueRange(ccall->getResults()[right_amount]));

      replaceDominatedOperandUses(rewriter, ccall, ccall.getResult(0));
      return success();
    }

    // Our op is rotate left, the spmd one is rotate right. rotateleft(x) =
    // rotateright(-x), which we add the dim size to make positive.
    std::string opaque = "dimension=" + std::to_string(rotateDimension) +
                         ",amount=" + std::to_string(fullSize - rotateAmount);

    auto fnSym = rewriter.getStringAttr(kSpmdInternalOpRotateRight);

    // Replace with a custom call
    auto ccall = rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        rotate, rotate->getResultTypes(), rotate->getOperands(), fnSym,
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/rewriter.getStringAttr(opaque),
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);
    mlir::sdy::setShardings(ccall, rotateSharding);
    return success();
  }
};

struct MultiRotateCustomCallOptimize
    : public OpRewritePattern<enzymexla::MultiRotateOp> {
  int64_t bufferize;
  MultiRotateCustomCallOptimize(int64_t bufferize, MLIRContext *context,
                                PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), bufferize(bufferize) {}
  LogicalResult matchAndRewrite(enzymexla::MultiRotateOp rotate,
                                PatternRewriter &rewriter) const override {
    if (rotate->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto operandTy = dyn_cast<RankedTensorType>(rotate.getOperand().getType());
    if (!operandTy || !operandTy.hasStaticShape())
      return rewriter.notifyMatchFailure(rotate,
                                         "Expected static ranked tensor type.");
    auto rotateDimension = rotate.getDimension();
    if (rotateDimension < 0 || rotateDimension >= operandTy.getRank())
      return rewriter.notifyMatchFailure(rotate,
                                         "MultiRotate dimension out of range.");
    int64_t fullSize = operandTy.getDimSize(rotateDimension);
    if (fullSize <= 0 || rotate.getLeftAmount() < 0 ||
        rotate.getRightAmount() < 0 || rotate.getLeftAmount() >= fullSize ||
        rotate.getRightAmount() >= fullSize)
      return rewriter.notifyMatchFailure(
          rotate, "Invalid multi_rotate size or amount.");

    auto shardings = mlir::sdy::getShardingPerValue(rotate);
    if (!shardings) {
      return lowerMultiRotateToRotates(rotate, rewriter);
    }
    auto rotateSharding = shardings.getSharding(0);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, rotate);

    if (numDevicesAlongDimension == 1 ||
        !isValidSpmdHaloOperand(rotate.getOperand(), rotateSharding)) {
      return lowerMultiRotateToRotates(rotate, rewriter);
    }

    auto bounds = getSpmdHaloShardBounds(fullSize, numDevicesAlongDimension);
    if (bounds.lastShardSize <= 0 ||
        rotate.getRightAmount() > bounds.lastShardSize ||
        rotate.getLeftAmount() > bounds.lastShardSize) {
      return lowerMultiRotateToRotates(rotate, rewriter);
    }

    std::string opaque =
        "dimension=" + std::to_string(rotateDimension) +
        ",left_amount=" + std::to_string(rotate.getLeftAmount()) +
        ",right_amount=" + std::to_string(rotate.getRightAmount()) +
        ",bufferize=" + std::to_string(bufferize);

    auto fnSym = rewriter.getStringAttr(kSpmdInternalOpMultiRotate);

    SmallVector<TensorShardingAttr> opShardings(rotate.getNumResults(),
                                                rotateSharding);

    auto ccall = rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        rotate, rotate->getResultTypes(), rotate->getOperands(), fnSym,
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/rewriter.getStringAttr(opaque),
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);
    mlir::sdy::setShardings(ccall, TensorShardingPerValueAttr::get(
                                       rewriter.getContext(), opShardings));
    return success();
  }
};

struct MultiPadCustomCallOptimize
    : public OpRewritePattern<enzymexla::MultiPadOp> {
  int64_t bufferize;
  MultiPadCustomCallOptimize(int64_t bufferize, MLIRContext *context,
                             PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), bufferize(bufferize) {}

  LogicalResult matchAndRewrite(enzymexla::MultiPadOp pad,
                                PatternRewriter &rewriter) const override {
    if (pad->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto operandTy = dyn_cast<RankedTensorType>(pad.getOperand().getType());
    auto resultTy = dyn_cast<RankedTensorType>(pad.getResult(0).getType());
    if (!operandTy || !operandTy.hasStaticShape() || !resultTy ||
        !resultTy.hasStaticShape())
      return rewriter.notifyMatchFailure(pad,
                                         "Expected static ranked tensor type.");
    auto padDimension = pad.getDimension();
    if (padDimension < 0 || padDimension >= operandTy.getRank())
      return rewriter.notifyMatchFailure(pad,
                                         "MultiPad dimension out of range.");
    int64_t fullSize = operandTy.getDimSize(padDimension);
    if (fullSize <= 0)
      return rewriter.notifyMatchFailure(pad, "Expected positive dim size.");

    auto shardings = mlir::sdy::getShardingPerValue(pad);
    if (!shardings) {
      return failure();
    }
    auto padSharding = shardings.getSharding(0);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(padSharding, padDimension, pad);

    if (numDevicesAlongDimension == 1 ||
        !isValidSpmdHaloOperand(pad.getOperand(), padSharding)) {
      return failure();
    }

    auto bounds = getSpmdHaloShardBounds(fullSize, numDevicesAlongDimension);
    if (bounds.lastShardSize <= 0 || pad.getAmount() > bounds.lastShardSize) {
      return failure();
    }

    int64_t resultSize = resultTy.getDimSize(padDimension);
    if ((resultSize + bounds.participatingShards - 1) /
            bounds.participatingShards !=
        bounds.shardSize) {
      return failure();
    }

    std::string opaque = "dimension=" + std::to_string(padDimension) +
                         ",amt=" + std::to_string(pad.getAmount()) +
                         ",bufferize=" + std::to_string(bufferize);

    auto fnSym = rewriter.getStringAttr(kSpmdInternalOpMultiPad);

    SmallVector<TensorShardingAttr> opShardings(pad.getNumResults(),
                                                padSharding);

    auto ccall = rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        pad, pad->getResultTypes(), pad->getOperands(), fnSym,
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/rewriter.getStringAttr(opaque),
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    mlir::sdy::setShardings(ccall, TensorShardingPerValueAttr::get(
                                       rewriter.getContext(), opShardings));
    return success();
  }
};

/// Detect whether this MultiSliceOp matches the cross-shard pattern:
///   1. All strides are 1.
///   2. For every sharded dimension except the multi-slice dimension,
///      start/limit span the full tensor extent.
///   3. Along the multi-slice dimension, every slice's start falls within
///      one shard and its end falls within a different shard.
bool detectCrossShardPattern(Value operand, Operation *op,
                             ArrayRef<int64_t> startIndices,
                             ArrayRef<int64_t> limitIndices,
                             ArrayRef<int64_t> strides, int32_t dim,
                             int32_t amount, bool &needsSlice) {
  // --- Condition 1: unit strides everywhere ---
  if (!llvm::all_of(strides, [](int64_t s) { return s == 1; }))
    return false;

  auto operandType = dyn_cast<RankedTensorType>(operand.getType());
  if (!operandType || !operandType.hasStaticShape())
    return false;
  auto operandSharding = getEffectiveSharding(operand);
  if (!operandSharding) {
    return false;
  }
  ArrayRef<int64_t> shape = operandType.getShape();
  int64_t rank = shape.size();

  if (dim < 0 || dim >= rank)
    return false;

  // --- Condition 2: full span on every sharded dim except `dim` ---
  for (int64_t d = 0; d < rank; ++d) {
    if (d == dim)
      continue;
    int64_t numShards = getNumDevicesAlongDimension(operandSharding, d, op);
    if (startIndices[d] != 0 || limitIndices[d] != shape[d]) {
      needsSlice = true;
      if (numShards > 1) {
        return false;
      }
    }
  }

  // --- Condition 3: cross-shard slicing along `dim` ---
  int64_t numShards = getNumDevicesAlongDimension(operandSharding, dim, op);
  if (numShards <= 1)
    return false; // Not sharded along the slice dimension.

  int64_t dimSize = shape[dim];
  int64_t shardSize = (dimSize + numShards - 1) / numShards;

  if (startIndices[dim] > shardSize) {
    return false;
  }
  if (limitIndices[dim] < (numShards - 1) * shardSize) {
    return false;
  }
  return true;
}

struct MultiSliceCustomCallOptimize
    : public OpRewritePattern<enzymexla::MultiSliceOp> {
  int64_t bufferize;
  MultiSliceCustomCallOptimize(int64_t bufferize, MLIRContext *context,
                               PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), bufferize(bufferize) {}

  std::string serializeDenseI64ArrayAttr(ArrayRef<int64_t> array) const {
    std::string result = "[";
    for (size_t i = 0; i < array.size(); ++i) {
      result += std::to_string(array[i]);
      if (i < array.size() - 1)
        result += ", ";
    }
    result += "]";
    return result;
  }

  LogicalResult matchAndRewrite(enzymexla::MultiSliceOp slice,
                                PatternRewriter &rewriter) const override {
    if (slice->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto sliceDimension = slice.getDimension();
    auto shardings = mlir::sdy::getShardingPerValue(slice);
    if (!shardings)
      return rewriter.notifyMatchFailure(slice, "No sharding found.");
    auto sliceSharding = shardings.getSharding(0);
    for (int64_t i = 1; i < slice.getNumResults(); ++i) {
      if (shardings.getSharding(i) != sliceSharding)
        return rewriter.notifyMatchFailure(
            slice, "Not all results have the same sharding");
    }

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(sliceSharding, sliceDimension, slice);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          slice,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    Value customCallOperand = slice.getOperand();
    auto sliceOperandType =
        dyn_cast<RankedTensorType>(customCallOperand.getType());
    if (!sliceOperandType || !sliceOperandType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(slice,
                                         "Expected static ranked tensor type.");
    }
    if (!isValidSpmdHaloOperand(customCallOperand, sliceSharding)) {
      return rewriter.notifyMatchFailure(
          slice, "Operand cannot take part in a halo exchange.");
    }

    // Only lower to custom call if the cross-shard pattern is detected.
    auto startIndices = SmallVector<int64_t>(slice.getStartIndices());
    auto limitIndices = SmallVector<int64_t>(slice.getLimitIndices());
    auto strideVals = SmallVector<int64_t>(slice.getStrides());
    bool needs_slice = false;
    if (!detectCrossShardPattern(customCallOperand, slice, startIndices,
                                 limitIndices, strideVals, sliceDimension,
                                 slice.getAmount(), needs_slice))
      return rewriter.notifyMatchFailure(
          slice, "MultiSlice does not match cross-shard pattern.");

    // --- Replace the needs_slice bail-out and custom-call emission with this:
    // ---

    SmallVector<int64_t> finalStartIndices(startIndices);
    SmallVector<int64_t> finalLimitIndices(limitIndices);
    SmallVector<int64_t> finalStrides(strideVals);

    if (needs_slice) {
      // Emit a preliminary stablehlo::SliceOp that trims replicated
      // (unsharded) dimensions down to the requested range, so that
      // the MultiSlice custom call afterwards spans the full axis on
      // every dimension except `dim`.
      auto operandType = cast<RankedTensorType>(customCallOperand.getType());
      ArrayRef<int64_t> shape = operandType.getShape();
      int64_t rank = shape.size();

      auto operandSharding = getEffectiveSharding(slice.getOperand());

      SmallVector<int64_t> preStart(rank);
      SmallVector<int64_t> preLimit(rank);
      SmallVector<int64_t> preStrides(rank, 1);

      for (int64_t d = 0; d < rank; ++d) {
        if (d == sliceDimension) {
          // Keep the full extent along the multi-slice dimension;
          // the custom call handles cross-shard slicing there.
          preStart[d] = 0;
          preLimit[d] = shape[d];
        } else {
          int64_t numShards =
              getNumDevicesAlongDimension(operandSharding, d, slice);
          if (numShards <= 1 &&
              (startIndices[d] != 0 || limitIndices[d] != shape[d])) {
            // Replicated dim that doesn't span the full tensor —
            // slice it now so the custom call can assume full extent.
            preStart[d] = startIndices[d];
            preLimit[d] = limitIndices[d];
            // After pre-slicing, the custom call sees [0, newSize).
            finalStartIndices[d] = 0;
            finalLimitIndices[d] = limitIndices[d] - startIndices[d];
          } else {
            preStart[d] = 0;
            preLimit[d] = shape[d];
          }
        }
      }

      auto preSliceOp = stablehlo::SliceOp::create(rewriter, slice.getLoc(),
                                                   customCallOperand, preStart,
                                                   preLimit, preStrides);

      SmallVector<TensorShardingAttr> opShardings(1, sliceSharding);
      sdy::setShardings(preSliceOp, TensorShardingPerValueAttr::get(
                                        rewriter.getContext(), opShardings));

      customCallOperand = preSliceOp.getResult();
    }

    std::string start_indices_str =
        serializeDenseI64ArrayAttr(finalStartIndices);
    std::string limit_indices_str =
        serializeDenseI64ArrayAttr(finalLimitIndices);
    std::string strides_str = serializeDenseI64ArrayAttr(finalStrides);

    std::string opaque = "dimension=" + std::to_string(sliceDimension) +
                         ",amount=" + std::to_string(slice.getAmount()) +
                         ",start_indices=" + start_indices_str +
                         ",limit_indices=" + limit_indices_str +
                         ",strides=" + strides_str +
                         ",bufferize=" + std::to_string(bufferize);

    auto fnSym = rewriter.getStringAttr(kSpmdInternalOpMultiSlice);

    SmallVector<TensorShardingAttr> opShardings(slice.getAmount() + 1,
                                                sliceSharding);

    auto ccall = rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        slice, slice->getResultTypes(), ValueRange{customCallOperand}, fnSym,
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/rewriter.getStringAttr(opaque),
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);
    mlir::sdy::setShardings(ccall, TensorShardingPerValueAttr::get(
                                       rewriter.getContext(), opShardings));
    return success();
  }
};

struct WrapCustomCallOptimize : public OpRewritePattern<enzymexla::WrapOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::WrapOp wrap,
                                PatternRewriter &rewriter) const override {
    if (wrap->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto operandTy = dyn_cast<RankedTensorType>(wrap.getOperand().getType());
    auto resultTy = dyn_cast<RankedTensorType>(wrap.getType());
    if (!operandTy || !operandTy.hasStaticShape() || !resultTy ||
        !resultTy.hasStaticShape())
      return rewriter.notifyMatchFailure(wrap,
                                         "Expected static ranked tensor type.");
    auto rotateDimension = wrap.getDimension();
    if (rotateDimension < 0 || rotateDimension >= operandTy.getRank())
      return rewriter.notifyMatchFailure(wrap, "Wrap dimension out of range.");
    int64_t fullSize = operandTy.getDimSize(rotateDimension);
    auto leftAmount = wrap.getLhs();
    auto rightAmount = wrap.getRhs();
    if (fullSize <= 0 || leftAmount < 0 || rightAmount < 0 ||
        leftAmount > fullSize || rightAmount > fullSize)
      return rewriter.notifyMatchFailure(wrap, "Invalid wrap size or amount.");

    auto rotateSharding = mlir::sdy::getSharding(wrap);
    if (!rotateSharding)
      return failure();

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, wrap);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          wrap,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    auto bounds = getSpmdHaloShardBounds(fullSize, numDevicesAlongDimension);
    if (!isValidSpmdHaloOperand(wrap.getOperand(), rotateSharding) ||
        bounds.lastShardSize <= 0 || leftAmount > bounds.lastShardSize ||
        rightAmount > bounds.lastShardSize) {
      auto concat =
          mlir::stablehlo::lowerWrap(wrap, rewriter, /*replace=*/true);
      if (concat.getInputs().size() == 1)
        rewriter.replaceOp(concat, concat.getInputs()[0]);
      return success();
    }

    std::string opaque = "dimension=" + std::to_string(rotateDimension) +
                         ",left_amount=" + std::to_string(leftAmount) +
                         ",right_amount=" + std::to_string(rightAmount);

    auto fnSym = rewriter.getStringAttr(kSpmdInternalOpWrap);

    auto ccall = rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        wrap, wrap->getResultTypes(), wrap->getOperands(), fnSym,
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/rewriter.getStringAttr(opaque),
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);
    mlir::sdy::setSharding(ccall.getResult(0), rotateSharding);
    return success();
  }
};
struct RotateToPadCommOptimize : public OpRewritePattern<enzymexla::RotateOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::RotateOp rotate,
                                PatternRewriter &rewriter) const override {
    if (rotate->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto rotateSharding = mlir::sdy::getSharding(rotate);
    if (!rotateSharding)
      return failure();

    auto ndims = rotate.getType().getRank();
    auto elType = rotate.getType().getElementType();
    auto rotateShape = cast<RankedTensorType>(rotate.getType()).getShape();
    auto rotateDimension = rotate.getDimension();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, rotate);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          rotate,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    // sl0[A:end], sl1[0:A]
    SmallVector<int64_t> strides(ndims, 1);

    SmallVector<int64_t> sl0_starts(ndims, 0);
    SmallVector<int64_t> sl0_ends(rotateShape);
    sl0_starts[rotate.getDimension()] = rotate.getAmount();

    SmallVector<int64_t> sl1_starts(ndims, 0);
    SmallVector<int64_t> sl1_ends(rotateShape);
    sl1_ends[rotate.getDimension()] = rotate.getAmount();

    auto sl0 = stablehlo::SliceOp::create(rewriter, rotate.getLoc(),
                                          rotate.getOperand(), sl0_starts,
                                          sl0_ends, strides);
    sdy::setSharding(sl0, rotateSharding);

    auto sl1 = stablehlo::SliceOp::create(rewriter, rotate.getLoc(),
                                          rotate.getOperand(), sl1_starts,
                                          sl1_ends, strides);
    sdy::setSharding(sl1, rotateSharding);

    auto zero = stablehlo::ConstantOp::create(
        rewriter, rotate.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elType), 0)));

    SmallVector<int64_t> padInner(ndims, 0);
    SmallVector<int64_t> padLow(ndims, 0);
    SmallVector<int64_t> padHigh(ndims, 0);
    padHigh[rotate.getDimension()] =
        sl1.getType().getShape()[rotate.getDimension()];
    auto paddedSl0 = stablehlo::PadOp::create(rewriter, rotate.getLoc(), sl0,
                                              zero, padLow, padHigh, padInner);
    sdy::setSharding(paddedSl0, rotateSharding);

    padHigh[rotate.getDimension()] = 0;
    padLow[rotate.getDimension()] =
        sl0.getType().getShape()[rotate.getDimension()];
    auto paddedSl1 = stablehlo::PadOp::create(rewriter, rotate.getLoc(), sl1,
                                              zero, padLow, padHigh, padInner);

    auto addOp = stablehlo::AddOp::create(rewriter, rotate.getLoc(), paddedSl0,
                                          paddedSl1);
    sdy::setSharding(addOp, rotateSharding);

    rewriter.replaceOp(rotate, addOp);
    return success();
  }
};

// TODO: check mesh attr and ensure only applied to iota tile

struct MultiRotateSpmdOptimize
    : public OpRewritePattern<enzymexla::MultiRotateOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::MultiRotateOp rotate,
                                PatternRewriter &rewriter) const override {
    if (rotate->getParentOfType<sdy::ManualComputationOp>()) {
      return failure();
    }

    auto rotateDimension = rotate.getDimension();
    auto shardings = mlir::sdy::getShardingPerValue(rotate);
    if (!shardings) {
      return rewriter.notifyMatchFailure(rotate, "No sharding found.");
    }
    auto rotateSharding = shardings.getSharding(0);

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(rotateSharding, rotateDimension, rotate);

    if (numDevicesAlongDimension == 1) {
      return lowerMultiRotateToRotates(rotate, rewriter);
    }

    auto rotateShape =
        cast<RankedTensorType>(rotate.getOperand().getType()).getShape();
    int64_t full_size = rotateShape[rotateDimension];

    // We need to calculate shard size and padding
    TensorShardingAttr op_shardings[] = {rotateSharding};
    auto meshAttr =
        mlir::sdy::getCommonMesh(op_shardings, op_shardings, rotate);
    if (meshAttr == nullptr) {
      return rewriter.notifyMatchFailure(rotate,
                                         "operands have different shardings");
    }
    int64_t total_mesh_size = 1;
    for (auto dimSharding :
         rotateSharding.getDimShardings()[rotateDimension].getAxes()) {
      total_mesh_size *= meshAttr.getAxisSize(dimSharding.getName());
    }

    const int64_t shard_size =
        (full_size + total_mesh_size - 1) / total_mesh_size;
    int64_t padding = shard_size * total_mesh_size - full_size;

    int64_t left_amount = rotate.getLeftAmount();
    int64_t right_amount = rotate.getRightAmount();

    if (left_amount > shard_size || right_amount > shard_size) {
      return rewriter.notifyMatchFailure(rotate,
                                         "Rotation amount > shard size, not "
                                         "handled by this optimization yet.");
    }

    if (right_amount > shard_size - padding) {
      return rewriter.notifyMatchFailure(
          rotate, "Right rotation amount exceeds valid data in last shard (due "
                  "to padding).");
    }

    Value input = rotate.getOperand();
    if (padding > 0) {
      auto inputType = cast<RankedTensorType>(input.getType());
      auto shape = inputType.getShape();
      SmallVector<int64_t> paddedShape(shape.begin(), shape.end());
      paddedShape[rotateDimension] += padding;

      SmallVector<int64_t> paddingLow(shape.size(), 0);
      SmallVector<int64_t> paddingHigh(shape.size(), 0);
      paddingHigh[rotateDimension] = padding;
      SmallVector<int64_t> paddingInterior(shape.size(), 0);

      auto zero = stablehlo::ConstantOp::create(
          rewriter, rotate.getLoc(),
          cast<ElementsAttr>(makeAttr(
              RankedTensorType::get({}, getElementTypeOrSelf(inputType)), 0)));
      input = stablehlo::PadOp::create(
          rewriter, rotate.getLoc(),
          RankedTensorType::get(paddedShape, inputType.getElementType()), input,
          zero, paddingLow, paddingHigh, paddingInterior);
      sdy::setSharding(input, rotateSharding);
    }

    // localShape is derived from shard_size, which is correct for padded input
    SmallVector<int64_t> localShape(rotateShape.begin(), rotateShape.end());
    // We calculated shard_size earlier using ceil
    localShape[rotateDimension] = shard_size;

    SmallVector<StringAttr> manualAxes;

    if (false) {
      // TODO this is legal, but can cause some downstream xla gather issues
      // that merit further investigation
      localShape[rotateDimension] /= total_mesh_size;

      for (auto axis :
           rotateSharding.getDimShardings()[rotateDimension].getAxes()) {
        manualAxes.push_back(rewriter.getStringAttr(axis.getName()));
      }
    } else {
      updateManualComputationAxesShape(rotateSharding, rewriter, rotate,
                                       manualAxes, localShape, rotateDimension);
      bool nonDivisible = false;
      for (size_t i = 0; i < rotateShape.size(); i++) {
        if (i == rotateDimension)
          continue;
        if (rotateShape[i] % localShape[i] != 0) {
          nonDivisible = true;
          break;
        }
      }
      if (nonDivisible)
        return lowerMultiRotateToRotates(rotate, rewriter);
    }

    // Create Manual Computation
    SmallVector<Value> manualOps = {input};
    auto inputLocalType = getLocalType(cast<RankedTensorType>(input.getType()),
                                       rotateSharding, manualAxes, rotate);
    SmallVector<Type> manualTypes;

    // Result types of ManualComputationOp must be GLOBAL types (padded if we
    // padded input). The inner block returns local types, which sdy maps to
    // global types via out_shardings.
    for (auto res : rotate.getResults()) {
      (void)res;
      manualTypes.push_back(input.getType());
    }

    TensorShardingPerValueAttr in_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), {rotateSharding});

    SmallVector<TensorShardingAttr> out_shardings_vec(rotate.getNumResults(),
                                                      rotateSharding);
    TensorShardingPerValueAttr out_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), ArrayRef<TensorShardingAttr>(out_shardings_vec));

    auto manual = sdy::ManualComputationOp::create(
        rewriter, rotate.getLoc(), manualTypes, manualOps, in_shardings,
        out_shardings, ArrayRef<StringAttr>(manualAxes));

    SmallVector<Type, 1> entryTypes;
    entryTypes.push_back(inputLocalType);
    SmallVector<Location, 1> entryLocs;
    entryLocs.push_back(rotate.getLoc());

    Block *blk = rewriter.createBlock(
        &manual.getBody(), manual.getBody().begin(), entryTypes, entryLocs);

    Value localInput = blk->getArgument(0);

    // Helper to create slices
    auto createSlice = [&](Value val, int64_t start, int64_t limit) {
      SmallVector<int64_t> starts(rotateShape.size(), 0);
      SmallVector<int64_t> limits(localShape.begin(), localShape.end());
      SmallVector<int64_t> strides(rotateShape.size(), 1);
      starts[rotateDimension] = start;
      limits[rotateDimension] = limit;
      return rewriter
          .create<stablehlo::SliceOp>(rotate.getLoc(), val, starts, limits,
                                      strides)
          .getResult();
    };

    Value leftHalo = nullptr;  // From Right Neighbor (for Left Rotate)
    Value rightHalo = nullptr; // From Left Neighbor (for Right Rotate)

    // Generate Left Halo (Data from Right Neighbor)
    if (left_amount > 0) {
      auto pairs =
          generateShiftPairs(rotateSharding, rotateDimension, rotate,
                             /*leftToRight*/ false, /*onlyEdges*/ false);
      SmallVector<int64_t, 2> typeShape;
      typeShape.push_back((int64_t)(pairs.size() / 2));
      typeShape.push_back(2);
      auto pairAttr = DenseIntElementsAttr::get(
          RankedTensorType::get(typeShape, rewriter.getI64Type()), pairs);

      auto sliceToSend = createSlice(localInput, 0, left_amount);

      // No padding handling needed needed for "Start" of shard.

      leftHalo = rewriter
                     .create<stablehlo::CollectivePermuteOp>(
                         rotate.getLoc(), sliceToSend, pairAttr,
                         stablehlo::ChannelHandleAttr::get(
                             rewriter.getContext(), /*handle*/ 1, /*type*/ 0))
                     .getResult();
    }

    // Generate Right Halo (Data from Left Neighbor)
    if (right_amount > 0) {
      auto pairs =
          generateShiftPairs(rotateSharding, rotateDimension, rotate,
                             /*leftToRight*/ true, /*onlyEdges*/ false);
      SmallVector<int64_t, 2> typeShape;
      typeShape.push_back((int64_t)(pairs.size() / 2));
      typeShape.push_back(2);
      auto pairAttr = DenseIntElementsAttr::get(
          RankedTensorType::get(typeShape, rewriter.getI64Type()), pairs);

      // We need to slice the tail.
      // If we are NOT the last shard, tail is [shard_size - right_amount,
      // shard_size]. If we ARE the last shard, tail is [shard_size - padding -
      // right_amount, shard_size - padding]. We need to conditionally select
      // the start index.

      Value baseStart = stablehlo::ConstantOp::create(
          rewriter, rotate.getLoc(),
          rewriter.getI32IntegerAttr(shard_size - right_amount));
      Value paddingVal = stablehlo::ConstantOp::create(
          rewriter, rotate.getLoc(), rewriter.getI32IntegerAttr(padding));

      // Get Partition ID along dimension
      // Inside ManualComputationOp, partition_id returns the index in the
      // manual mesh. Since we have 1 manual axis, this is the scalar index.
      auto partitionId = stablehlo::PartitionIdOp::create(
          rewriter, rotate.getLoc(),
          RankedTensorType::get({}, IntegerType::get(rewriter.getContext(), 32,
                                                     IntegerType::Unsigned)));

      Value dimId = stablehlo::ConvertOp::create(
          rewriter, rotate.getLoc(),
          RankedTensorType::get({}, rewriter.getI32Type()), partitionId);

      Value lastShardId = stablehlo::ConstantOp::create(
          rewriter, rotate.getLoc(),
          rewriter.getI32IntegerAttr(total_mesh_size - 1));

      Value isLast = stablehlo::CompareOp::create(
          rewriter, rotate.getLoc(), dimId, lastShardId,
          stablehlo::ComparisonDirection::EQ);

      Value offset = stablehlo::SelectOp::create(
          rewriter, rotate.getLoc(), isLast, paddingVal,
          stablehlo::ConstantOp::create(rewriter, rotate.getLoc(),
                                        rewriter.getI32IntegerAttr(0)));

      Value startIdx = stablehlo::SubtractOp::create(rewriter, rotate.getLoc(),
                                                     baseStart, offset);

      // Dynamic Slice
      SmallVector<Value> startIndices(
          rotateShape.size(),
          stablehlo::ConstantOp::create(rewriter, rotate.getLoc(),
                                        rewriter.getI32IntegerAttr(0)));
      startIndices[rotateDimension] = startIdx;

      SmallVector<int64_t> sliceSizes(localShape.begin(), localShape.end());
      sliceSizes[rotateDimension] = right_amount;

      Value sliceToSend =
          rewriter
              .create<stablehlo::DynamicSliceOp>(rotate.getLoc(), localInput,
                                                 startIndices, sliceSizes)
              .getResult();

      rightHalo = rewriter
                      .create<stablehlo::CollectivePermuteOp>(
                          rotate.getLoc(), sliceToSend, pairAttr,
                          stablehlo::ChannelHandleAttr::get(
                              rewriter.getContext(), /*handle*/ 2, /*type*/ 0))
                      .getResult();
    }

    // Concatenate
    SmallVector<Value> concatOps;
    if (leftHalo)
      concatOps.push_back(leftHalo);
    concatOps.push_back(localInput);
    if (rightHalo)
      concatOps.push_back(rightHalo);

    Value superShard;
    if (concatOps.size() > 1) {
      superShard = rewriter
                       .create<stablehlo::ConcatenateOp>(
                           rotate.getLoc(), concatOps, rotateDimension)
                       .getResult();
    } else {
      superShard = localInput;
    }

    // Slice Results
    SmallVector<Value> results;
    concatOps.clear();
    if (rightHalo)
      concatOps.push_back(rightHalo); // "Preceding" data
    concatOps.push_back(localInput);
    if (leftHalo)
      concatOps.push_back(leftHalo); // "Succeeding" data

    if (concatOps.size() > 1) {
      superShard = rewriter
                       .create<stablehlo::ConcatenateOp>(
                           rotate.getLoc(), concatOps, rotateDimension)
                       .getResult();
    } else {
      superShard = localInput;
    }

    int64_t R = rightHalo ? right_amount : 0;

    for (int i = 0; i < rotate.getNumResults(); ++i) {
      // Map result index to amount.
      // results[0] -> amount L
      // results[L] -> amount 0
      // results[L+R] -> amount -R
      // amounts go from L down to -R.
      // amount_i = L - i.

      int64_t amount = left_amount - i;
      int64_t sliceStart = amount + R;

      // sliceStart is index in SuperShard.

      auto sliced =
          createSlice(superShard, sliceStart, sliceStart + shard_size);
      results.push_back(sliced);
    }

    sdy::ReturnOp::create(rewriter, rotate.getLoc(), results);

    rewriter.setInsertionPointAfter(manual);

    if (padding > 0) {
      SmallVector<Value> slicedResults;
      auto shardings = sdy::getShardingPerValue(rotate);

      // Assuming all results have the same shape as the first one (which is
      // true for MultiRotate)
      auto origType = cast<RankedTensorType>(rotate.getResult(0).getType());
      auto shape = origType.getShape();
      SmallVector<int64_t> starts(shape.size(), 0);
      SmallVector<int64_t> limits(shape.begin(), shape.end());
      SmallVector<int64_t> strides(shape.size(), 1);

      int resIdx = 0;
      for (auto res : manual.getResults()) {
        auto sliced = rewriter
                          .create<stablehlo::SliceOp>(rotate.getLoc(), res,
                                                      starts, limits, strides)
                          .getResult();

        if (shardings) {
          sdy::setSharding(sliced, shardings.getSharding(resIdx));
        }
        slicedResults.push_back(sliced);
        resIdx++;
      }
      rewriter.replaceOp(rotate, slicedResults);
    } else {
      rewriter.replaceOp(rotate, manual.getResults());
    }
    return success();
  }
};
// we match if exactly one of the operands is small enough that it can be fit
// into a single shard
struct ConcatTwoOperandsCommOptimize
    : public OpRewritePattern<stablehlo::ConcatenateOp> {
  int &channel_id;
  ConcatTwoOperandsCommOptimize(int &channel_id, MLIRContext *context,
                                PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {
    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    if (concat.getNumOperands() != 2) {
      return failure();
    }

    auto elemType = concat.getType().getElementType();
    auto ndims = concat.getType().getRank();
    auto concatShape = concat.getType().getShape();
    auto concatDimension = concat.getDimension();

    auto concatSharding = mlir::sdy::getSharding(concat);
    if (!concatSharding)
      return failure();

    int64_t numDevicesAlongDimension =
        getNumDevicesAlongDimension(concatSharding, concatDimension, concat);

    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    auto allOperands = llvm::to_vector(concat.getOperands());

    for (int i = 0; i < 2; i++) {
      auto opSharding = mlir::sdy::getSharding(allOperands[i]);
      if (!opSharding)
        return failure();
      if (opSharding != concatSharding) {
        return failure();
      }
    }

    RankedTensorType originalArgTypes[2] = {
        cast<RankedTensorType>(allOperands[0].getType()),
        cast<RankedTensorType>(allOperands[1].getType()),
    };

    int leftOperandSize = originalArgTypes[0].getShape()[concatDimension];
    int rightOperandSize = originalArgTypes[1].getShape()[concatDimension];

    // Presume XLA does a good job if they are equal
    if (leftOperandSize == rightOperandSize) {
      return failure();
    }

    int64_t fullSize = concatShape[concatDimension];
    int64_t shardSize = fullSize / numDevicesAlongDimension;
    bool commLeft;
    bool concatLeft; // opposite of commLeft but makes code more readable
    if (leftOperandSize < shardSize) {
      if (rightOperandSize < shardSize)
        return failure();
      commLeft = false; // move slices to the right
    } else if (rightOperandSize < shardSize) {
      commLeft = true; // move slices to the left
    } else {
      return failure();
    }
    concatLeft = !commLeft;

    auto meshAxes = concatSharding.getDimShardings()[concatDimension].getAxes();
    if (meshAxes.size() != 1)
      return failure();

    int64_t padding[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
      auto extra = originalArgTypes[i].getShape()[concatDimension] %
                   numDevicesAlongDimension;
      if (extra == 0)
        continue;
      padding[i] = numDevicesAlongDimension - extra;
      SmallVector<int64_t> padLow(ndims, 0);
      SmallVector<int64_t> padHigh(ndims, 0);
      SmallVector<int64_t> padInner(ndims, 0);
      if (i == 0) {
        padLow[concatDimension] += padding[i];
      } else {
        padHigh[concatDimension] += padding[i];
      }
      auto paddedOperand = stablehlo::PadOp::create(
          rewriter, concat.getLoc(), allOperands[i],
          stablehlo::ConstantOp::create(
              rewriter, concat.getLoc(),
              cast<ElementsAttr>(
                  makeAttr(RankedTensorType::get({}, elemType), 0))),
          padLow, padHigh, padInner);
      sdy::setSharding(paddedOperand, concatSharding);
      allOperands[i] = paddedOperand;
    }

    RankedTensorType paddedArgTypes[2] = {
        cast<RankedTensorType>(allOperands[0].getType()),
        cast<RankedTensorType>(allOperands[1].getType()),
    };

    SmallVector<StringAttr> axis = {
        rewriter.getStringAttr(meshAxes[0].getName())};

    RankedTensorType paddedLocalArgTypes[2] = {
        getLocalType(paddedArgTypes[0], concatSharding, axis, concat),
        getLocalType(paddedArgTypes[1], concatSharding, axis, concat),
    };

    SmallVector<int64_t> globalResultShape = llvm::to_vector(concatShape);
    globalResultShape[concatDimension] =
        paddedArgTypes[0].getShape()[concatDimension] +
        paddedArgTypes[1].getShape()[concatDimension];
    RankedTensorType globalResultType =
        RankedTensorType::get(globalResultShape, elemType);

    auto localResultType =
        getLocalType(globalResultType, concatSharding, axis, concat);

    mlir::Type inTys[2]{paddedLocalArgTypes[0], paddedLocalArgTypes[1]};
    mlir::Location inLocs[] = {concat.getLoc(), concat.getLoc()};

    TensorShardingAttr opShardings[] = {concatSharding};

    TensorShardingAttr opShardingsIn[] = {concatSharding, concatSharding};
    TensorShardingPerValueAttr inShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardingsIn);
    TensorShardingPerValueAttr outShardings =
        TensorShardingPerValueAttr::get(rewriter.getContext(), opShardings);

    Type manualTypes[] = {globalResultType};

    auto manual = sdy::ManualComputationOp::create(
        rewriter, concat.getLoc(), manualTypes, allOperands, inShardings,
        outShardings, axis);

    SmallVector<int64_t> innerStrides(ndims, 1);

    {
      auto blk = rewriter.createBlock(&manual.getBody(),
                                      manual.getBody().begin(), inTys, inLocs);
      auto extendArg = blk->getArgument(concatLeft ? 0 : 1);
      auto mainArg = blk->getArgument(concatLeft ? 1 : 0);

      int N1 = cast<RankedTensorType>(extendArg.getType())
                   .getShape()[concatDimension];
      int N2 =
          cast<RankedTensorType>(mainArg.getType()).getShape()[concatDimension];

      auto partitionId =
          stablehlo::PartitionIdOp::create(rewriter, concat.getLoc());
      auto partitionIdType = partitionId.getType();
      auto zero = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), rewriter.getZeroAttr(partitionIdType));
      auto onePId = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), partitionIdType,
          cast<ElementsAttr>(makeAttr(partitionIdType, 1)));

      auto [isLeftSide, isRightSide, isNotLeftSide, isNotRightSide, leftSide,
            rightSide] = getChecksForBoundaries(rewriter, concat, partitionId,
                                                numDevicesAlongDimension, zero);

      stablehlo::SliceOp commSlice;
      if (concatLeft) {
        SmallVector<int64_t> innerStarts(ndims, 0);
        SmallVector<int64_t> innerLimits = llvm::to_vector(
            cast<RankedTensorType>(mainArg.getType()).getShape());
        innerStarts[concatDimension] = N2 - N1;

        commSlice =
            stablehlo::SliceOp::create(rewriter, concat.getLoc(), mainArg,
                                       innerStarts, innerLimits, innerStrides);
      } else {
        SmallVector<int64_t> innerStarts(ndims, 0);
        SmallVector<int64_t> innerLimits = llvm::to_vector(
            cast<RankedTensorType>(mainArg.getType()).getShape());
        innerLimits[concatDimension] = N1;

        commSlice =
            stablehlo::SliceOp::create(rewriter, concat.getLoc(), mainArg,
                                       innerStarts, innerLimits, innerStrides);
      }

      auto shiftPairs = generateShiftPairs(concatSharding, concatDimension,
                                           concat, commLeft, false);

      auto commResult = stablehlo::CollectivePermuteOp::create(
          rewriter, concat.getLoc(), commSlice,
          DenseIntElementsAttr::get(
              RankedTensorType::get(
                  {(int64_t)(shiftPairs.size() / 2), (int64_t)2},
                  rewriter.getI64Type()),
              shiftPairs),
          stablehlo::ChannelHandleAttr::get(rewriter.getContext(),
                                            /*handle*/ channel_id,
                                            /*type*/ 0));
      channel_id++;

      Type ifTypes[] = {RankedTensorType::get(
          cast<ShapedType>(commResult.getType()).getShape(), elemType)};
      stablehlo::IfOp ifCond =
          stablehlo::IfOp::create(rewriter, concat.getLoc(), ifTypes,
                                  concatLeft ? isLeftSide : isRightSide);

      {
        rewriter.createBlock(&ifCond.getTrueBranch(),
                             ifCond.getTrueBranch().begin());

        stablehlo::ReturnOp::create(rewriter, concat.getLoc(), extendArg);
      }

      {
        rewriter.createBlock(&ifCond.getFalseBranch(),
                             ifCond.getFalseBranch().begin());

        stablehlo::ReturnOp::create(rewriter, concat.getLoc(),
                                    commResult->getResults());
      }

      rewriter.setInsertionPointAfter(ifCond);

      Value concatArgs[2];
      if (concatLeft) {
        concatArgs[0] = ifCond.getResult(0);
        concatArgs[1] = mainArg;
      } else {
        concatArgs[0] = mainArg;
        concatArgs[1] = ifCond.getResult(0);
      }

      auto extendSize =
          cast<ShapedType>(extendArg.getType()).getShape()[concatDimension];

      auto concatResult = stablehlo::ConcatenateOp::create(
          rewriter, concat.getLoc(), concatArgs, concatDimension);

      auto alpha = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), partitionIdType,
          cast<ElementsAttr>(makeAttr(partitionIdType,
                                      extendSize / numDevicesAlongDimension)));

      SmallVector<Value> dynamicSliceStartSlices;
      for (int i = 0; i < ndims; i++) {
        if (i == concatDimension) {
          if (concatLeft) {
            dynamicSliceStartSlices.push_back(stablehlo::MulOp::create(
                rewriter, concat.getLoc(),
                stablehlo::SubtractOp::create(rewriter, concat.getLoc(),
                                              partitionId, onePId),
                alpha));
          } else {
            auto diffIdx = stablehlo::MulOp::create(
                rewriter, concat.getLoc(),
                stablehlo::AddOp::create(rewriter, concat.getLoc(), partitionId,
                                         onePId),
                alpha);
            dynamicSliceStartSlices.push_back(stablehlo::SubtractOp::create(
                rewriter, concat.getLoc(),
                stablehlo::ConstantOp::create(
                    rewriter, concat.getLoc(), partitionIdType,
                    cast<ElementsAttr>(makeAttr(partitionIdType, extendSize))),
                diffIdx));
          }
        } else {
          dynamicSliceStartSlices.push_back(zero);
        }
      }

      auto slicedPart = stablehlo::DynamicSliceOp::create(
          rewriter, concat.getLoc(), concatResult, dynamicSliceStartSlices,
          localResultType.getShape());
      sdy::ReturnOp::create(rewriter, concat.getLoc(),
                            slicedPart->getResults());
    }

    if (padding[0] != 0 || padding[1] != 0) {
      SmallVector<int64_t> sliceStartIndices(ndims, 0);
      SmallVector<int64_t> sliceLimits =
          llvm::to_vector(globalResultType.getShape());
      sliceStartIndices[concatDimension] = padding[0];
      sliceLimits[concatDimension] -= padding[1];

      rewriter.setInsertionPointAfter(manual);
      auto sliceRemovePadding = stablehlo::SliceOp::create(
          rewriter, concat.getLoc(), manual->getResults()[0], sliceStartIndices,
          sliceLimits, innerStrides);

      rewriter.replaceOp(concat, sliceRemovePadding);
    } else {
      rewriter.replaceOp(concat, manual);
    }

    return success();
  }
};

struct DUSToPadComm : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {
    auto sharding = mlir::sdy::getSharding(dus);
    if (!sharding)
      return failure();

    auto ndims = dus.getType().getShape().size();
    auto elementType = dus.getType().getElementType();
    auto startIndices = dus.getStartIndices();

    auto operand = dus.getOperand();
    auto operandSharding = mlir::sdy::getSharding(operand);
    if (!operandSharding || (operandSharding != sharding)) {
      // If operand is a constant, then we can construct a new constant
      auto stablehloConstant = operand.getDefiningOp<stablehlo::ConstantOp>();
      auto sdyConstant = operand.getDefiningOp<sdy::ConstantOp>();
      if (stablehloConstant) {
        operand = cast<mlir::TypedValue<mlir::RankedTensorType>>(
            rewriter.clone(*stablehloConstant)->getResult(0));
      } else if (sdyConstant) {
        operand = cast<mlir::TypedValue<mlir::RankedTensorType>>(
            rewriter.clone(*sdyConstant)->getResult(0));
      } else {
        return failure();
      }
      mlir::sdy::setSharding(operand, sharding);
    }

    auto update = dus.getUpdate();
    auto updateSharding = mlir::sdy::getSharding(update);
    if (!updateSharding || (updateSharding != operandSharding)) {
      // If update is a constant, then we can construct a new constant
      auto stablehloConstant = update.getDefiningOp<stablehlo::ConstantOp>();
      auto sdyConstant = update.getDefiningOp<sdy::ConstantOp>();
      if (stablehloConstant) {
        update = cast<mlir::TypedValue<mlir::RankedTensorType>>(
            rewriter.clone(*stablehloConstant)->getResult(0));
      } else if (sdyConstant) {
        update = cast<mlir::TypedValue<mlir::RankedTensorType>>(
            rewriter.clone(*sdyConstant)->getResult(0));
      } else {
        return failure();
      }
      mlir::sdy::setSharding(update, sharding);
    }

    auto operandShape = cast<RankedTensorType>(operand.getType()).getShape();
    auto updateShape = cast<RankedTensorType>(update.getType()).getShape();

    SmallVector<int64_t> constantStartIndices(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      DenseIntElementsAttr cst;
      APInt val;
      if (auto cstAttr = startIndices[i].getDefiningOp<sdy::ConstantOp>()) {
        val = *cast<DenseIntElementsAttr>(cstAttr.getValue()).begin();
      } else if (matchPattern(startIndices[i], m_Constant(&cst))) {
        val = (*cst.begin());
      } else {
        return failure();
      }

      if (val.isNegative())
        return failure();

      constantStartIndices[i] = val.getZExtValue();
    }

    auto zero = stablehlo::ConstantOp::create(
        rewriter, dus.getLoc(),
        cast<ElementsAttr>(
            makeAttr(RankedTensorType::get({}, elementType), 0)));
    auto one = stablehlo::ConstantOp::create(
        rewriter, dus.getLoc(),
        cast<ElementsAttr>(
            makeAttr(RankedTensorType::get({}, elementType), 1)));

    SmallVector<int64_t> padInner(ndims, 0);

    SmallVector<int64_t> updatePadLow(ndims, 0);
    SmallVector<int64_t> updatePadHigh(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      updatePadLow[i] = constantStartIndices[i];
      updatePadHigh[i] =
          operandShape[i] - updateShape[i] - constantStartIndices[i];
    }
    Value updatePad = nullptr;
    if (!isZero(update)) {
      auto updatePadOp =
          stablehlo::PadOp::create(rewriter, dus.getLoc(), update, zero,
                                   updatePadLow, updatePadHigh, padInner);
      sdy::setSharding(updatePadOp, sharding);
      updatePad = updatePadOp;
    }

    Value maskedOperand = nullptr;
    if (!isZero(operand)) {
      auto updateType = cast<RankedTensorType>(update.getType());
      auto zeroAttr = cast<DenseElementsAttr>(makeAttr(updateType, 0));
      auto zeroUpdateOp = stablehlo::ConstantOp::create(rewriter, dus.getLoc(),
                                                        updateType, zeroAttr);
      sdy::setSharding(zeroUpdateOp, sharding);

      auto maskOp =
          stablehlo::PadOp::create(rewriter, dus.getLoc(), zeroUpdateOp, one,
                                   updatePadLow, updatePadHigh, padInner);
      sdy::setSharding(maskOp, sharding);

      auto maskedOperandOp =
          stablehlo::MulOp::create(rewriter, dus.getLoc(), operand, maskOp);
      sdy::setSharding(maskedOperandOp, sharding);
      maskedOperand = maskedOperandOp;
    }

    Value resultV = nullptr;
    if (maskedOperand && updatePad) {
      auto result = stablehlo::AddOp::create(rewriter, dus.getLoc(),
                                             maskedOperand, updatePad);
      sdy::setSharding(result, sharding);
      resultV = result;
    } else if (maskedOperand) {
      resultV = maskedOperand;
    } else if (updatePad) {
      resultV = updatePad;
    } else {
      auto cst = stablehlo::ConstantOp::create(
          rewriter, dus.getLoc(), dus.getType(),
          cast<ElementsAttr>(makeAttr(dus.getType(), 0)));
      sdy::setSharding(cst, sharding);
      resultV = cst;
    }

    rewriter.replaceOp(dus, resultV);
    return success();
  }
};

// Given two values, an 'operand', and 'update', and a multidimensional index
// set
//.  lowPad[idx], and highPad[idx], index into the data within update if we are
//>= lowPad for all idx and < lowPad + globalUnpaddedUpdateType aka totalShape -
// highPad
void multiDimensionalSelect(Location loc, PatternRewriter &rewriter,
                            RankedTensorType globalResultType,
                            RankedTensorType localResultType,
                            const SmallVectorImpl<int64_t> &lowPads,
                            const SmallVectorImpl<int64_t> &highPads,
                            const SmallVectorImpl<int64_t> &updatedDims,
                            const SmallVectorImpl<int64_t> &updatedShardedDims,
                            Value innerOperand, Value innerUpdate,
                            RankedTensorType globalUnPaddedUpdateType,
                            Operation *op) {
  int ndims = globalResultType.getShape().size();

  auto partitionId = stablehlo::PartitionIdOp::create(rewriter, loc);
  auto partitionType = partitionId.getType();

  DenseMap<std::pair<int64_t, Type>, Value> constantCache;
  auto getOrCreateConstant = [&](int64_t v, Type TT = nullptr) -> Value {
    if (!TT)
      TT = partitionType;
    auto key = std::make_pair(v, TT);
    auto found = constantCache.find(key);
    if (found != constantCache.end())
      return found->second;
    auto cst = stablehlo::ConstantOp::create(
        rewriter, loc, TT, cast<ElementsAttr>(makeAttr(TT, v)));
    constantCache[key] = cst;
    return cst;
  };

  Value innerUpdateVal = innerUpdate;
  if (updatedDims.size() != updatedShardedDims.size()) {
    auto zero = getOrCreateConstant(0);
    SmallVector<Value> newStarts(ndims, zero);
    for (int i = 0; i < ndims; i++) {
      if (llvm::is_contained(updatedShardedDims, i))
        continue;
      newStarts[i] = getOrCreateConstant(lowPads[i]);
    }
    innerUpdateVal = stablehlo::DynamicUpdateSliceOp::create(
        rewriter, loc, innerOperand, innerUpdate, newStarts);
  }

  SmallVector<Value> multiDimIdxs;
  {
    auto sharding = sdy::getSharding(op->getResult(0));
    Value cur = partitionId;
    for (int i = 0; i < localResultType.getShape().size(); i++) {
      auto globalSz = globalResultType.getShape()[i];
      auto localSz = localResultType.getShape()[i];
      int64_t nDevices = getNumDevicesAlongDimension(sharding, i, op);

      if (globalSz == localSz || nDevices == 1) {
        multiDimIdxs.push_back(getOrCreateConstant(0));
      } else if (i == localResultType.getShape().size() - 1) {
        multiDimIdxs.push_back(cur);
      } else {
        auto cst = getOrCreateConstant(nDevices);
        multiDimIdxs.push_back(
            stablehlo::RemOp::create(rewriter, loc, cur, cst));
      }

      if (i != localResultType.getShape().size() - 1 && nDevices != 1) {
        auto cst = getOrCreateConstant(nDevices);
        cur = stablehlo::DivOp::create(rewriter, loc, cur, cst);
      }
    }
  }

  SmallVector<Value> leftSides;
  SmallVector<Value> rightSides;

  for (auto &&[i, idx] : llvm::enumerate(updatedShardedDims)) {
    Value leftSide;
    if (lowPads[idx] == 0) {
      // No pad, we are never needing to check combining update/operand and
      // can just use update
      leftSide = nullptr;
    } else if (lowPads[idx] % localResultType.getShape()[idx] == 0) {
      // Evenly divisible pad, for example pad 20, inner 50, right 20, local
      // shape is 10 partition 0, and 1 would need the fused update (aka if
      // idx < pad / lowerShape)
      leftSide = stablehlo::CompareOp::create(
          rewriter, loc, multiDimIdxs[idx],
          getOrCreateConstant(lowPads[idx] / localResultType.getShape()[idx]),
          stablehlo::ComparisonDirection::LT);
    } else {
      // Non-evenly divisible pad, for example pad 18, inner 54, right 18,
      // local shape is 10 partition 0, and 1 would need the fused update
      // (aka if idx <= pad / lowerShape)
      leftSide = stablehlo::CompareOp::create(
          rewriter, loc, multiDimIdxs[idx],
          getOrCreateConstant(lowPads[idx] / localResultType.getShape()[idx]),
          stablehlo::ComparisonDirection::LE);
    }

    leftSides.push_back(leftSide);
  }

  for (auto &&[i, idx] : llvm::enumerate(updatedShardedDims)) {
    Value rightSide;
    int64_t startIdx = lowPads[idx] + globalUnPaddedUpdateType.getShape()[idx];
    if (highPads[idx] == 0) {
      // No pad, we are never needing to check combining update/operand and
      // can just use update
      rightSide = nullptr;
    } else if (startIdx % localResultType.getShape()[idx] == 0) {
      // Evenly divisible startIdx, for example pad 20, inner 50, right X,
      // local shape is 10 partition 7, 8, ... would need the fused update
      // (aka if idx >= startIdx / lowerShape)
      rightSide = stablehlo::CompareOp::create(
          rewriter, loc, multiDimIdxs[idx],
          getOrCreateConstant(startIdx / localResultType.getShape()[idx]),
          stablehlo::ComparisonDirection::GE);
    } else {
      // Non-evenly divisible startIdx, for example pad 20, inner 48, right
      // X, local shape is 10 partition 6, 7, 8, ... would need the fused
      // update (aka if idx >= startIdx / lowerShape) partition 6 only needs
      // from 58-60, partitoin 7 uses fully
      rightSide = stablehlo::CompareOp::create(
          rewriter, loc, multiDimIdxs[idx],
          getOrCreateConstant(startIdx / localResultType.getShape()[idx]),
          stablehlo::ComparisonDirection::GE);
    }

    rightSides.push_back(rightSide);
  }

  Value mayContainOperandData = nullptr;
  for (int i = 0; i < updatedShardedDims.size(); i++) {
    if (leftSides[i]) {
      if (mayContainOperandData)
        mayContainOperandData = stablehlo::OrOp::create(
            rewriter, loc, mayContainOperandData, leftSides[i]);
      else
        mayContainOperandData = leftSides[i];
    }
    if (rightSides[i]) {
      if (mayContainOperandData)
        mayContainOperandData = stablehlo::OrOp::create(
            rewriter, loc, mayContainOperandData, rightSides[i]);
      else
        mayContainOperandData = rightSides[i];
    }
  }

  if (updatedShardedDims.size() == 0) {
    sdy::ReturnOp::create(rewriter, loc, innerUpdateVal);
  } else {
    if (updatedShardedDims.size() == 1 && false) {
      // TODO performance optimization, specialize for one dim update, can
      // incorporate from above.
    } else {
      // if (fully in update) {
      assert(mayContainOperandData);
      Type localTypes[] = {localResultType};
      auto if0 = stablehlo::IfOp::create(rewriter, loc, localTypes,
                                         mayContainOperandData);
      sdy::ReturnOp::create(rewriter, loc, if0->getResults());

      {
        rewriter.createBlock(&if0.getTrueBranch(), if0.getTrueBranch().begin());
        Value multiIdx = nullptr;
        for (int i = 0; i < updatedShardedDims.size(); i++) {
          auto TT = RankedTensorType::get(localResultType.getShape(),
                                          rewriter.getIntegerType(32, false));
          auto TTBool = RankedTensorType::get(localResultType.getShape(),
                                              rewriter.getI1Type());
          auto idx = updatedShardedDims[i];

          auto iota = stablehlo::IotaOp::create(rewriter, loc, TT, idx);
          Value lhs = nullptr;

          if (lowPads[idx] == 0) {
            // No pad, we are never needing to check combining
            // update/operand and can just use update
          } else if (lowPads[idx] % localResultType.getShape()[idx] == 0) {
            // Evenly divisible pad, for example pad 20, inner 50, right 20,
            // local shape is 10 partition 0, and 1 would need the fused
            // update (aka if idx < pad / lowerShape) If we are in here, no
            // additional check is needed for within node index. However, we
            // need to check if the given partition itself First, we can
            // special case if the condition to enter here is equivalent to
            // our partition check, do nothing.
            if (mayContainOperandData == leftSides[i]) {
              // No check needed
              lhs = mayContainOperandData;
            } else {
              // Otherwise we could've entered this if statement for other
              // reasons, whether to use is simply the partition check, now
              // broadcasted
              lhs = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, leftSides[i], ArrayRef<int64_t>());
            }
          } else {
            // Non-evenly divisible pad, for example pad 18, inner 54, right
            // 18, local shape is 10 partition 0, and 1 would need the fused
            // update (aka if idx <= pad / lowerShape) The single node test
            // needs to consider both if we're in the right node, and within
            // the transition node, if we're at the point of transition
            // Within the point of transition, we need to consider the
            // offset mod the local result type.
            Value leftSideTransition = stablehlo::CompareOp::create(
                rewriter, loc, iota,
                getOrCreateConstant(
                    lowPads[idx] % localResultType.getShape()[idx], TT),
                stablehlo::ComparisonDirection::LT);
            assert(leftSideTransition.getType() == TTBool);

            // If we know we only have one node (the transition node), we're
            // done if there's only one node in this axis. Otherwise we need
            // the operand if we're in a lower node (independent of
            // transition index), and also need to ensure we don't use the
            // there's a risk that we're in a higher node and accidentally
            // used to enter the if statement. This is because the only
            // entering checks would be the low check (aka if the left
            // partition), or the high check

            // First let's begin by confirming that the leftside transition
            // is only true if within the transition node itself If only one
            // node, that's easy, no additional check required
            if (globalResultType.getShape()[idx] ==
                localResultType.getShape()[idx]) {
              // noop
            } else if (mayContainOperandData == leftSides[i]) {
              // If the only way we could enter here is if we are in a left
              // transition, we won't accidentally update higher nodes so we
              // can also skip the check
            } else {
              // otherwise we fall back and need to check that we're
              // actually at the transition point
              Value atTransition = stablehlo::CompareOp::create(
                  rewriter, loc, multiDimIdxs[idx],
                  getOrCreateConstant(lowPads[idx] /
                                      localResultType.getShape()[idx]),
                  stablehlo::ComparisonDirection::EQ);
              atTransition = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, atTransition, ArrayRef<int64_t>());
              assert(leftSideTransition.getType() == TTBool);
              leftSideTransition = stablehlo::AndOp::create(
                  rewriter, loc, leftSideTransition, atTransition);
            }

            // Now let's check for potential non-transition nodes

            // If the update starts within the first node, no additional
            // check required!
            if (lowPads[idx] < localResultType.getShape()[idx]) {
              // noop
              lhs = leftSideTransition;
            } else {
              // Otherwise we must check both the node idx and the
              // transition idx.
              Value fullyOperandNode = stablehlo::CompareOp::create(
                  rewriter, loc, multiDimIdxs[idx],
                  getOrCreateConstant(lowPads[idx] /
                                      localResultType.getShape()[idx]),
                  stablehlo::ComparisonDirection::LT);
              fullyOperandNode = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, fullyOperandNode, ArrayRef<int64_t>());
              assert(leftSideTransition.getType() == TTBool);
              lhs = stablehlo::OrOp::create(rewriter, loc, leftSideTransition,
                                            fullyOperandNode);
            }
          }

          Value rhs = nullptr;

          int64_t startIdx =
              lowPads[idx] + globalUnPaddedUpdateType.getShape()[idx];
          if (highPads[idx] == 0) {
            // No pad, we are never needing to check combining
            // update/operand and can just use update
          } else if (startIdx % localResultType.getShape()[idx] == 0) {
            // Evenly divisible startIdx, for example pad 20, inner 50,
            // right X, local shape is 10 partition 7, 8, ... would need the
            // fused update (aka if idx >= startIdx / lowerShape) If we are
            // in here, no additional check is needed for within node index.
            // However, we need to check if the given partition itself
            // First, we can special case if the condition to enter here is
            // equivalent to our partition check, do nothing.
            if (mayContainOperandData == rightSides[i]) {
              // No check needed
              rhs = mayContainOperandData;
            } else {
              // Otherwise we could've entered this if statement for other
              // reasons, whether to use is simply the partition check, now
              // broadcasted
              rhs = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, rightSides[i], ArrayRef<int64_t>());
            }
          } else {
            // Non-evenly divisible startIdx, for example pad 20, inner 48,
            // right X, local shape is 10 partition 6, 7, 8, ... would need
            // the fused update (aka if idx >= startIdx / lowerShape)
            // partition 6 only needs from 58-60, partitoin 7 uses fully
            // The single node test needs to consider both if we're in the
            // right node, and within the transition node, if we're at the
            // point of transition Within the point of transition, we need
            // to consider the offset mod the local result type.

            Value rightSideTransition = stablehlo::CompareOp::create(
                rewriter, loc, iota,
                getOrCreateConstant(startIdx % localResultType.getShape()[idx],
                                    TT),
                stablehlo::ComparisonDirection::GE);
            assert(rightSideTransition.getType() == TTBool);

            // If we know we only have one node (the transition node), we're
            // done if there's only one node in this axis. Otherwise we need
            // the operand if we're in a higher node (independent of
            // transition index), and also need to ensure we don't use the
            // there's a risk that we're in a lower node and accidentally
            // used to enter the if statement. This is because the only
            // entering checks would be the high check (aka if the right
            // partition), or the lower check

            // First let's begin by confirming that the leftside transition
            // is only true if within the transition node itself If only one
            // node, that's easy, no additional check required
            if (globalResultType.getShape()[idx] ==
                localResultType.getShape()[idx]) {
              // noop
            } else if (mayContainOperandData == rightSides[i]) {
              // If the only way we could enter here is if we are in a right
              // transition, we won't accidentally lower higher nodes so we
              // can also skip the check
            } else {
              // otherwise we fall back and need to check that we're
              // actually at the transition point
              Value atTransition = stablehlo::CompareOp::create(
                  rewriter, loc, multiDimIdxs[idx],
                  getOrCreateConstant(startIdx /
                                      localResultType.getShape()[idx]),
                  stablehlo::ComparisonDirection::EQ);
              atTransition = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, atTransition, ArrayRef<int64_t>());
              assert(rightSideTransition.getType() == TTBool);
              rightSideTransition = stablehlo::AndOp::create(
                  rewriter, loc, rightSideTransition, atTransition);
            }

            // Now let's check for potential non-transition nodes

            // If the update end within the last node, no additional check
            // required!
            if (startIdx / localResultType.getShape()[idx] ==
                globalResultType.getShape()[idx] /
                        localResultType.getShape()[idx] -
                    1) {
              // noop
              rhs = rightSideTransition;
            } else {
              // Otherwise we must check both the node idx and the
              // transition idx.
              Value fullyOperandNode = stablehlo::CompareOp::create(
                  rewriter, loc, multiDimIdxs[idx],
                  getOrCreateConstant(startIdx /
                                      localResultType.getShape()[idx]),
                  stablehlo::ComparisonDirection::GT);
              fullyOperandNode = stablehlo::BroadcastInDimOp::create(
                  rewriter, loc, TTBool, fullyOperandNode, ArrayRef<int64_t>());
              assert(rightSideTransition.getType() == TTBool);
              rhs = stablehlo::OrOp::create(rewriter, loc, rightSideTransition,
                                            fullyOperandNode);
            }
          }

          // We are in the operand if either lhs or rhs are in operand
          Value inOperand = lhs;
          if (rhs && inOperand != mayContainOperandData) {
            if (inOperand)
              inOperand =
                  stablehlo::OrOp::create(rewriter, loc, inOperand, rhs);
            else
              inOperand = rhs;
          }

          // We are in the operand if either of the indices are in the
          // operand
          if (inOperand == mayContainOperandData ||
              multiIdx == mayContainOperandData) {
            multiIdx = mayContainOperandData;
          } else if (inOperand) {
            if (multiIdx) {
              multiIdx =
                  stablehlo::OrOp::create(rewriter, loc, multiIdx, inOperand);
            } else {
              multiIdx = inOperand;
            }
          }
        }

        auto newV =
            multiIdx == mayContainOperandData
                ? innerOperand
                : stablehlo::SelectOp::create(rewriter, loc, multiIdx,
                                              innerOperand, innerUpdateVal)
                      ->getResult(0);
        stablehlo::ReturnOp::create(rewriter, loc, newV);
      }

      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.createBlock(&if0.getFalseBranch(),
                             if0.getFalseBranch().begin());
        stablehlo::ReturnOp::create(rewriter, loc, innerUpdateVal);
      }
    }
  }
}

struct ConcatTwoDUSLike : public OpRewritePattern<stablehlo::ConcatenateOp> {

  int &channel_id;
  ConcatTwoDUSLike(int &channel_id, MLIRContext *context,
                   PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {

    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    if (concat.getNumOperands() != 2) {
      return failure();
    }

    auto ndims = concat.getType().getShape().size();
    auto concatDimension = concat.getDimension();
    auto elemType = concat.getType().getElementType();

    auto sharding = mlir::sdy::getSharding(concat);
    if (!sharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(sharding, concatDimension, concat);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    RankedTensorType globalResultType = concat.getType();
    SmallVector<int64_t> shape = llvm::to_vector(globalResultType.getShape());
    bool extraSlice = false;

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> padHigh(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto meshAxes = sharding.getDimShardings()[i].getAxes();
      if (meshAxes.size() != 1)
        return failure();

      int64_t numDevicesAlongDimension =
          getNumDevicesAlongDimension(sharding, i, concat);

      for (auto axis : meshAxes)
        manualAxes.push_back(rewriter.getStringAttr(axis.getName()));

      if (numDevicesAlongDimension != 1) {
        if (globalResultType.getShape()[i] % numDevicesAlongDimension != 0) {
          int toPad =
              numDevicesAlongDimension -
              (globalResultType.getShape()[i] % numDevicesAlongDimension);
          shape[i] += toPad;
          if (i != concatDimension) {
            padHigh[i] = toPad;
          }
          extraSlice = true;
        }
      }
    }

    SmallVector<int64_t> updatedShardedDims = {(int64_t)concatDimension};
    SmallVector<int64_t> updatedDims = {(int64_t)concatDimension};
    globalResultType = RankedTensorType::get(shape, elemType);
    auto concatDimSize = globalResultType.getShape()[concatDimension];

    SmallVector<int64_t> padLow(ndims, 0);
    SmallVector<int64_t> padInner(ndims, 0);

    SmallVector<Value> manualOps(concat.getOperands().size());

    for (auto operand : concat.getOperands()) {
      auto operandSharding = mlir::sdy::getSharding(operand);
      if (!operandSharding || (operandSharding != sharding))
        return failure();
    }

    auto zero = stablehlo::ConstantOp::create(
        rewriter, concat.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

    int64_t leftPadding = 0;
    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];

      padLow[concatDimension] = leftPadding;
      padHigh[concatDimension] =
          concatDimSize - leftPadding - operandConcatDimSize;

      auto paddedOperand = stablehlo::PadOp::create(
          rewriter, concat.getLoc(), operand, zero, padLow, padHigh, padInner);
      sdy::setSharding(paddedOperand, sharding);
      manualOps[i] = paddedOperand;
      leftPadding += operandConcatDimSize;
    }

    SmallVector<int64_t> lowPads(ndims, 0);
    lowPads[concatDimension] =
        cast<RankedTensorType>(concat.getOperands()[0].getType())
            .getShape()[concatDimension];
    SmallVector<int64_t> highPads(ndims, 0);

    RankedTensorType globalUnPaddedUpdateType =
        cast<RankedTensorType>(concat.getOperands()[1].getType());

    auto localResultType =
        getLocalType(globalResultType, sharding, manualAxes, concat);

    SmallVector<TensorShardingAttr> in_shardings_array = {sharding, sharding};

    TensorShardingAttr out_shardings_array[] = {sharding};

    SmallVector<mlir::Type> inTyps = {localResultType, localResultType};
    SmallVector<mlir::Location> inLocs(inTyps.size(), concat.getLoc());

    Type manualTypes[] = {globalResultType};

    TensorShardingPerValueAttr in_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), in_shardings_array);
    TensorShardingPerValueAttr out_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), out_shardings_array);

    auto manual = sdy::ManualComputationOp::create(
        rewriter, concat.getLoc(), manualTypes, manualOps, in_shardings,
        out_shardings, manualAxes);

    {
      auto blk = rewriter.createBlock(&manual.getBody(),
                                      manual.getBody().begin(), inTyps, inLocs);

      auto innerOperand = blk->getArgument(0);
      auto innerUpdate = blk->getArgument(1);
      multiDimensionalSelect(concat.getLoc(), rewriter, globalResultType,
                             localResultType, lowPads, highPads, updatedDims,
                             updatedShardedDims, innerOperand, innerUpdate,
                             globalUnPaddedUpdateType, concat);
    }

    if (!extraSlice) {
      rewriter.replaceOp(concat, manual);
    } else {
      rewriter.setInsertionPointAfter(manual);
      SmallVector<int64_t> starts(ndims, 0);
      SmallVector<int64_t> limits =
          llvm::to_vector(concat.getType().getShape());
      SmallVector<int64_t> interior(ndims, 1);
      auto sl = rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          concat, manual->getResult(0), starts, limits, interior);
      sdy::setSharding(sl, sharding);
    }
    return success();
  }
};

struct ExtendDUSLike : public OpRewritePattern<enzymexla::ExtendOp> {

  int &channel_id;
  ExtendDUSLike(int &channel_id, MLIRContext *context,
                PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(enzymexla::ExtendOp concat,
                                PatternRewriter &rewriter) const override {

    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    if (concat.getLhs() != 0 && concat.getRhs() != 0) {
      return failure();
    }

    auto ndims = concat.getType().getShape().size();
    auto concatDimension = concat.getDimension();
    auto elemType = concat.getType().getElementType();

    auto sharding = mlir::sdy::getSharding(concat);
    if (!sharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(sharding, concatDimension, concat);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    RankedTensorType globalResultType = concat.getType();
    SmallVector<int64_t> shape = llvm::to_vector(globalResultType.getShape());
    bool extraSlice = false;

    SmallVector<StringAttr> manualAxes;
    SmallVector<int64_t> padHigh(ndims, 0);
    for (int i = 0; i < ndims; i++) {
      auto meshAxes = sharding.getDimShardings()[i].getAxes();
      if (meshAxes.size() != 1)
        return failure();

      int64_t numDevicesAlongDimension =
          getNumDevicesAlongDimension(sharding, i, concat);

      for (auto axis : meshAxes)
        manualAxes.push_back(rewriter.getStringAttr(axis.getName()));

      if (numDevicesAlongDimension != 1) {
        if (globalResultType.getShape()[i] % numDevicesAlongDimension != 0) {
          int toPad =
              numDevicesAlongDimension -
              (globalResultType.getShape()[i] % numDevicesAlongDimension);
          shape[i] += toPad;
          padHigh[i] = toPad;
          extraSlice = true;
        }
      }
    }

    SmallVector<int64_t> updatedShardedDims = {(int64_t)concatDimension};
    SmallVector<int64_t> updatedDims = {(int64_t)concatDimension};
    globalResultType = RankedTensorType::get(shape, elemType);

    SmallVector<int64_t> padInner(ndims, 0);

    SmallVector<Value> manualOps(2);

    for (auto operand : concat->getOperands()) {
      auto operandSharding = mlir::sdy::getSharding(operand);
      if (!operandSharding || (operandSharding != sharding))
        return failure();
    }

    auto zero = stablehlo::ConstantOp::create(
        rewriter, concat.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

    for (int i = 0; i < 2; i++) {
      auto operand = concat.getOperand();

      SmallVector<int64_t> padLowLocal(ndims, 0);
      SmallVector<int64_t> padHighLocal = padHigh;
      padLowLocal[concatDimension] +=
          i == 0 ? 0 : (concat.getLhs() + concat.getRhs());
      padHighLocal[concatDimension] +=
          i == 0 ? (concat.getLhs() + concat.getRhs()) : 0;

      auto paddedOperand =
          stablehlo::PadOp::create(rewriter, concat.getLoc(), operand, zero,
                                   padLowLocal, padHighLocal, padInner);
      sdy::setSharding(paddedOperand, sharding);
      manualOps[i] = paddedOperand;
    }

    SmallVector<int64_t> lowPads(ndims, 0);
    lowPads[concatDimension] =
        concat.getLhs() ? concat.getLhs()
                        : cast<RankedTensorType>(concat.getOperand().getType())
                              .getShape()[concat.getDimension()];
    SmallVector<int64_t> highPads(ndims, 0);

    RankedTensorType globalUnPaddedUpdateType =
        cast<RankedTensorType>(concat.getOperand().getType());

    auto localResultType =
        getLocalType(globalResultType, sharding, manualAxes, concat);

    SmallVector<TensorShardingAttr> in_shardings_array = {sharding, sharding};

    TensorShardingAttr out_shardings_array[] = {sharding};

    SmallVector<mlir::Type> inTyps = {localResultType, localResultType};
    SmallVector<mlir::Location> inLocs(inTyps.size(), concat.getLoc());

    Type manualTypes[] = {globalResultType};

    TensorShardingPerValueAttr in_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), in_shardings_array);
    TensorShardingPerValueAttr out_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), out_shardings_array);

    auto manual = sdy::ManualComputationOp::create(
        rewriter, concat.getLoc(), manualTypes, manualOps, in_shardings,
        out_shardings, manualAxes);

    {
      auto blk = rewriter.createBlock(&manual.getBody(),
                                      manual.getBody().begin(), inTyps, inLocs);

      auto innerOperand = blk->getArgument(0);
      auto innerUpdate = blk->getArgument(1);
      multiDimensionalSelect(concat.getLoc(), rewriter, globalResultType,
                             localResultType, lowPads, highPads, updatedDims,
                             updatedShardedDims, innerOperand, innerUpdate,
                             globalUnPaddedUpdateType, concat);
    }

    if (!extraSlice) {
      rewriter.replaceOp(concat, manual);
    } else {
      rewriter.setInsertionPointAfter(manual);
      SmallVector<int64_t> starts(ndims, 0);
      SmallVector<int64_t> limits =
          llvm::to_vector(concat.getType().getShape());
      SmallVector<int64_t> interior(ndims, 1);
      auto sl = rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          concat, manual->getResult(0), starts, limits, interior);
      sdy::setSharding(sl, sharding);
    }
    return success();
  }
};

struct DUSOfConcatSlicesOptimize
    : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {
    if (dus->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto concat = dus.getUpdate().getDefiningOp<stablehlo::ConcatenateOp>();
    if (!concat)
      return failure();

    if (!concat->hasOneUse())
      return failure();

    Value operand = dus.getOperand();
    auto ndims = dus.getType().getShape().size();
    auto concatDim = concat.getDimension();

    // Check if all operands of concat are slices of the same operand
    for (auto arg : concat.getOperands()) {
      auto slice = arg.getDefiningOp<stablehlo::SliceOp>();
      if (!slice)
        return failure();
      if (slice.getOperand() != operand)
        return failure();
      // Check strides are all 1
      for (auto stride : slice.getStrides()) {
        if (stride != 1)
          return failure();
      }
    }

    // Get DUS start indices
    SmallVector<int64_t> dusStarts;
    for (auto idx : dus.getStartIndices()) {
      DenseIntElementsAttr curr;
      if (auto cst = idx.getDefiningOp<sdy::ConstantOp>()) {
        dusStarts.push_back(
            (*cast<DenseIntElementsAttr>(cst.getValue()).begin())
                .getZExtValue());
      } else if (matchPattern(idx, m_Constant(&curr))) {
        dusStarts.push_back((*curr.begin()).getZExtValue());
      } else {
        return failure(); // Non-constant index
      }
    }

    // Analyze slices
    int64_t offset = 0;
    SmallVector<bool> isSelfUpdate;
    bool hasSelfUpdate = false;

    for (auto arg : concat.getOperands()) {
      auto slice = cast<stablehlo::SliceOp>(arg.getDefiningOp());
      bool selfUpdate = true;
      for (int i = 0; i < ndims; i++) {
        auto start = slice.getStartIndices()[i];
        if (i == concatDim) {
          if (start != dusStarts[i] + offset) {
            selfUpdate = false;
            break;
          }
        } else {
          if (start != dusStarts[i]) {
            selfUpdate = false;
            break;
          }
        }
      }
      isSelfUpdate.push_back(selfUpdate);
      if (selfUpdate)
        hasSelfUpdate = true;
      offset += cast<RankedTensorType>(arg.getType()).getShape()[concatDim];
    }

    if (!hasSelfUpdate)
      return failure(); // Nothing to optimize

    // Rewrite
    Value current = operand;
    offset = 0;

    DenseMap<std::pair<int64_t, Type>, Value> constantCache;
    auto getOrCreateConstant = [&](int64_t v, Type TT) -> Value {
      auto key = std::make_pair(v, TT);
      auto found = constantCache.find(key);
      if (found != constantCache.end())
        return found->second;
      auto cst = stablehlo::ConstantOp::create(
          rewriter, dus.getLoc(), TT, cast<ElementsAttr>(makeAttr(TT, v)));
      constantCache[key] = cst;
      return cst;
    };

    for (size_t i = 0; i < concat.getOperands().size(); i++) {
      auto arg = concat.getOperands()[i];
      auto argType = cast<RankedTensorType>(arg.getType());

      if (isSelfUpdate[i]) {
        offset += argType.getShape()[concatDim];
        continue;
      }

      // Create new DUS for this slice
      SmallVector<Value> newIndices;
      for (int j = 0; j < ndims; j++) {
        auto idxType = dus.getStartIndices()[j].getType();
        if (j == concatDim) {
          newIndices.push_back(
              getOrCreateConstant(dusStarts[j] + offset, idxType));
        } else {
          newIndices.push_back(dus.getStartIndices()[j]);
        }
      }

      auto newDus = stablehlo::DynamicUpdateSliceOp::create(
          rewriter, dus.getLoc(), dus.getType(), current, arg, newIndices);
      sdy::setShardings(newDus, sdy::getShardingPerValue(dus));
      current = newDus.getResult();

      offset += argType.getShape()[concatDim];
    }

    rewriter.replaceOp(dus, current);
    return success();
  }
};

struct DUSToPadManualCompComm
    : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {

  int &channel_id;
  DUSToPadManualCompComm(int &channel_id, MLIRContext *context,
                         PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), channel_id(channel_id) {}

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {

    // Cannot apply dus rewrite on existing manual computation.
    if (dus->getParentOfType<sdy::ManualComputationOp>())
      return failure();

    auto sharding = mlir::sdy::getSharding(dus);
    if (!sharding)
      return rewriter.notifyMatchFailure(dus, "No sharding found.");
    if (sharding.getDimShardings().empty())
      return rewriter.notifyMatchFailure(dus, "Single-device sharding.");

    /*
    {
      mlir::SplatElementsAttr splat;
      matchPattern(dus.getOperand(), m_Constant(&splat));
    if (sharding != mlir::sdy::getSharding(dus.getOperand()) && !splat) {
      return rewriter.notifyMatchFailure(dus, "DUS mismatch sharding");
    }
    }

    {
      mlir::SplatElementsAttr splat;
      matchPattern(dus.getUpdate(), m_Constant(&splat));
      if (sharding != mlir::sdy::getSharding(dus.getUpdate()) && !splat) {

        return rewriter.notifyMatchFailure(dus, "DUS mismatch sharding");
      }
    }
    */

    size_t ndims = dus.getType().getShape().size();
    auto elementType = dus.getType().getElementType();
    auto loc = dus.getLoc();
    SmallVector<int64_t> lowPads;
    SmallVector<int64_t> highPads;
    // Extra padding size we make to ensure things are evenly divisible by the
    // number of devices
    SmallVector<int64_t> extraHighPads;
    // The total padding (highPads + extraHighPads)
    SmallVector<int64_t> totalHighPads;
    SmallVector<int64_t> interior(ndims, 0);
    SmallVector<int64_t> updatedShardedDims;
    SmallVector<int64_t> shardedDims;
    SmallVector<int64_t> updatedDims;

    SmallVector<StringAttr> manualAxes;

    auto UT = cast<RankedTensorType>(dus.getUpdate().getType());
    bool extraSlice = false;

    for (int i = 0; i < ndims; i++) {
      DenseIntElementsAttr curr;
      APInt val;
      if (auto cst =
              dus.getStartIndices()[i].getDefiningOp<sdy::ConstantOp>()) {
        val = *cast<DenseIntElementsAttr>(cst.getValue()).begin();
      } else if (matchPattern(dus.getStartIndices()[i], m_Constant(&curr))) {
        val = (*curr.begin());
      } else {
        return rewriter.notifyMatchFailure(dus, "Non-constant DUS start index");
      }

      if (val.isNegative())
        return rewriter.notifyMatchFailure(dus, "Negative DUS start index");

      auto v2 = val.getZExtValue();
      if (v2 + UT.getShape()[i] > dus.getType().getShape()[i])
        return rewriter.notifyMatchFailure(dus, "Too large DUS start index");

      auto meshAxes = sharding.getDimShardings()[i].getAxes();
      if (meshAxes.size() != 1)
        return failure();
      SmallVector<StringAttr> axis = {
          rewriter.getStringAttr(meshAxes[0].getName())};
      auto localType = getLocalType(dus.getType(), sharding, axis, dus);

      auto rightPad = dus.getType().getShape()[i] - v2 - UT.getShape()[i];

      bool updated = false;
      if (UT.getShape()[i] != dus.getType().getShape()[i]) {
        updated = true;
      }

      for (auto axis : meshAxes)
        manualAxes.push_back(rewriter.getStringAttr(axis.getName()));

      if (localType.getShape()[i] != dus.getType().getShape()[i]) {
        shardedDims.push_back(i);
      }

      lowPads.push_back(v2);
      highPads.push_back(rightPad);
      auto extraPad = 0;

      if (localType.getShape()[i] == 0 ||
          dus.getType().getShape()[i] % localType.getShape()[i] != 0) {
        int64_t numDevicesAlongDimension =
            getNumDevicesAlongDimension(sharding, i, dus);
        extraPad = numDevicesAlongDimension -
                   (dus.getType().getShape()[i] % numDevicesAlongDimension);
        extraSlice = true;
      }
      extraHighPads.push_back(extraPad);
      totalHighPads.push_back(extraPad + rightPad);

      if (updated) {
        updatedDims.push_back(i);
        if (localType.getShape()[i] != dus.getType().getShape()[i]) {
          updatedShardedDims.push_back(i);
        }
      }
    }

    DenseMap<std::pair<int64_t, Type>, Value> constantCache;
    auto getOrCreateConstant = [&](int64_t v, Type TT) -> Value {
      auto key = std::make_pair(v, TT);
      auto found = constantCache.find(key);
      if (found != constantCache.end())
        return found->second;
      auto cst = stablehlo::ConstantOp::create(
          rewriter, loc, TT, cast<ElementsAttr>(makeAttr(TT, v)));
      constantCache[key] = cst;
      return cst;
    };

    auto PT = RankedTensorType::get({}, elementType);

    Value globalOperand = dus.getOperand();
    if (extraSlice) {
      SmallVector<int64_t> zeros(ndims, 0);
      auto padOp = stablehlo::PadOp::create(rewriter, loc, dus.getOperand(),
                                            getOrCreateConstant(0, PT), zeros,
                                            extraHighPads, zeros);
      sdy::setShardings(padOp, sdy::getShardingPerValue(dus));
      globalOperand = padOp;
    }
    RankedTensorType globalResultType =
        cast<RankedTensorType>(globalOperand.getType());

    auto localResultType =
        getLocalType(globalResultType, sharding, manualAxes, dus);

    if (updatedDims.size() == 0) {
      rewriter.replaceOp(dus, dus.getUpdate());
      return success();
    }
    if (shardedDims.size() == 0) {
      return failure();
    }

    Value pad2 = nullptr;
    SplatElementsAttr splat = nullptr;

    if (!matchPattern(dus.getUpdate(), m_Constant(&splat))) {
      if (auto cst = dus.getUpdate().getDefiningOp<sdy::ConstantOp>()) {
        if (auto sp = dyn_cast<SplatElementsAttr>(cst.getValue())) {
          splat = sp;
        }
      }
    }
    if (!splat) {
      auto padOp = stablehlo::PadOp::create(rewriter, loc, dus.getUpdate(),
                                            getOrCreateConstant(0, PT), lowPads,
                                            totalHighPads, interior);
      sdy::setShardings(padOp, sdy::getShardingPerValue(dus));
      pad2 = padOp;
    }

    RankedTensorType globalUnPaddedUpdateType =
        cast<RankedTensorType>(dus.getUpdate().getType());
    RankedTensorType globalPaddedUpdateType = nullptr;
    {
      SmallVector<int64_t> padShape =
          llvm::to_vector(globalUnPaddedUpdateType.getShape());
      for (int i = 0; i < padShape.size(); i++) {
        padShape[i] += lowPads[i] + totalHighPads[i];
      }
      globalPaddedUpdateType = RankedTensorType::get(padShape, elementType);
    }

    auto localPaddedUpdateType =
        getLocalType(globalPaddedUpdateType, sharding, manualAxes, dus);

    SmallVector<TensorShardingAttr> in_shardings_array = {
        mlir::sdy::getSharding(dus.getOperand())};
    if (pad2)
      in_shardings_array.push_back(mlir::sdy::getSharding(dus));

    TensorShardingAttr out_shardings_array[] = {mlir::sdy::getSharding(dus)};

    SmallVector<mlir::Type> inTyps = {localResultType};
    if (pad2)
      inTyps.push_back(localPaddedUpdateType);

    SmallVector<mlir::Location> inLocs(inTyps.size(), loc);

    SmallVector<Value> manualOps = {globalOperand};
    if (pad2)
      manualOps.push_back(pad2);
    Type manualTypes[] = {globalResultType};

    TensorShardingPerValueAttr in_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), in_shardings_array);
    TensorShardingPerValueAttr out_shardings = TensorShardingPerValueAttr::get(
        rewriter.getContext(), out_shardings_array);

    auto manual = sdy::ManualComputationOp::create(rewriter, loc, manualTypes,
                                                   manualOps, in_shardings,
                                                   out_shardings, manualAxes);

    {
      auto blk = rewriter.createBlock(&manual.getBody(),
                                      manual.getBody().begin(), inTyps, inLocs);

      auto innerOperand = blk->getArgument(0);
      Value innerUpdate;
      if (pad2) {
        innerUpdate = blk->getArgument(1);
      } else {
        innerUpdate = stablehlo::ConstantOp::create(
            rewriter, loc, localPaddedUpdateType,
            splat.resizeSplat(localPaddedUpdateType));
      }

      multiDimensionalSelect(loc, rewriter, globalResultType, localResultType,
                             lowPads, highPads, updatedDims, updatedShardedDims,
                             innerOperand, innerUpdate,
                             globalUnPaddedUpdateType, dus);
    }

    if (!extraSlice) {
      rewriter.replaceOp(dus, manual);
    } else {
      rewriter.setInsertionPointAfter(manual);
      SmallVector<int64_t> starts(ndims, 0);
      auto DT = dus.getType();
      SmallVector<int64_t> limits = llvm::to_vector(DT.getShape());
      SmallVector<int64_t> interior(ndims, 1);
      auto sl = rewriter.replaceOpWithNewOp<stablehlo::SliceOp>(
          dus, manual->getResult(0), starts, limits, interior);
      assert(sl.getType() == DT);
      sdy::setSharding(sl, sharding);
    }
    return success();
  }
};

struct ConcatToPadCommOptimize
    : public OpRewritePattern<stablehlo::ConcatenateOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {
    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto ndims = concat.getType().getShape().size();
    auto concatShape = concat.getType().getShape();
    auto concatDimension = concat.getDimension();
    auto concatDimSize = concatShape[concatDimension];
    auto elemType = concat.getType().getElementType();

    auto concatSharding = mlir::sdy::getSharding(concat);
    if (!concatSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(concatSharding, concatDimension, concat);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    if (concat.getNumOperands() == 2 &&
        isRotateLike(concat.getDimension(), concat.getOperands()[0],
                     concat.getOperands()[1])) {
      return rewriter.notifyMatchFailure(concat, "Explicit rotate like comm");
    }

    SmallVector<int64_t> padLow(ndims, 0);
    SmallVector<int64_t> padHigh(ndims, 0);
    SmallVector<int64_t> padInner(ndims, 0);

    SmallVector<Value> addOperands;

    for (auto operand : concat.getOperands()) {
      auto operandSharding = mlir::sdy::getSharding(operand);
      if (!operandSharding || (operandSharding != concatSharding))
        return failure();
    }

    auto zero = stablehlo::ConstantOp::create(
        rewriter, concat.getLoc(),
        cast<ElementsAttr>(makeAttr(RankedTensorType::get({}, elemType), 0)));

    int64_t leftPadding = 0;
    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];

      if (isZero(operand)) {
        leftPadding += operandConcatDimSize;
        continue;
      }

      padLow[concatDimension] = leftPadding;
      padHigh[concatDimension] =
          concatDimSize - leftPadding - operandConcatDimSize;

      auto paddedOperand = stablehlo::PadOp::create(
          rewriter, concat.getLoc(), operand, zero, padLow, padHigh, padInner);
      assert(concat.getType() == paddedOperand.getType());
      sdy::setSharding(paddedOperand, concatSharding);
      addOperands.push_back(paddedOperand);
      leftPadding += operandConcatDimSize;
    }

    if (addOperands.size() == 0) {
      auto cst = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), concat.getType(),
          cast<ElementsAttr>(makeAttr(concat.getType(), 0)));
      sdy::setSharding(cst, concatSharding);
      rewriter.replaceOp(concat, cst);
    }

    Value sum = addOperands[0];
    for (int i = 1; i < addOperands.size(); i++) {
      auto addOp = stablehlo::AddOp::create(rewriter, concat.getLoc(), sum,
                                            addOperands[i]);
      sdy::setSharding(addOp, concatSharding);
      sum = addOp;
    }

    assert(concat.getType() == sum.getType());
    rewriter.replaceOp(concat, sum);
    return success();
  }
};

template <bool any>
struct ConcatToDUSOptimize : public OpRewritePattern<stablehlo::ConcatenateOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {
    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto ndims = concat.getType().getShape().size();
    auto concatShape = concat.getType().getShape();
    auto concatDimension = concat.getDimension();
    auto concatDimSize = concatShape[concatDimension];

    auto concatSharding = mlir::sdy::getSharding(concat);
    if (!concatSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(concatSharding, concatDimension, concat);
    if (!any && numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    if (concat.getNumOperands() == 2 &&
        isRotateLike(concat.getDimension(), concat.getOperands()[0],
                     concat.getOperands()[1])) {
      return rewriter.notifyMatchFailure(concat, "Explicit rotate like comm");
    }

    size_t largest_idx = 0;
    for (auto &&[idx, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandSharding = mlir::sdy::getSharding(operand);
      if (!operandSharding || (operandSharding != concatSharding))
        return failure();
      if (cast<RankedTensorType>(operand.getType())
              .getShape()[concatDimension] >
          cast<RankedTensorType>(concat.getOperands()[largest_idx].getType())
              .getShape()[concatDimension]) {
        largest_idx = idx;
      }
    }

    int64_t leftPadding = 0;
    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];
      if (i == largest_idx)
        break;
      leftPadding += operandConcatDimSize;
    }

    auto padStart = padWithUndefinedValueInDim(
        rewriter, concat.getLoc(), concat.getOperands()[largest_idx],
        concatSharding, concatDimension, leftPadding,
        concatDimSize - leftPadding -
            cast<RankedTensorType>(concat.getOperands()[largest_idx].getType())
                .getShape()[concatDimension]);
    assert(concat.getType() == padStart.getType());

    auto getSplatValue = [](Value value) -> Attribute {
      SplatElementsAttr attr;
      if (auto sdyConst = value.getDefiningOp<sdy::ConstantOp>())
        attr = dyn_cast<SplatElementsAttr>(sdyConst.getValue());
      else
        matchPattern(value, m_Constant(&attr));
      return attr ? attr.getSplatValue<Attribute>() : Attribute();
    };

    Attribute padSplatValue;
    int64_t padLowExtent = 0;
    int64_t padHighExtent = 0;
    if (auto padOp = padStart.getDefiningOp<stablehlo::PadOp>()) {
      int64_t low = padOp.getEdgePaddingLow()[concatDimension];
      int64_t high = padOp.getEdgePaddingHigh()[concatDimension];
      if (padOp.getInteriorPadding()[concatDimension] == 0 && low >= 0 &&
          high >= 0) {
        padSplatValue = getSplatValue(padOp.getPaddingValue());
        padLowExtent = low;
        padHighExtent = high;
      }
    }

    Value current = padStart;

    leftPadding = 0;

    auto i32 = RankedTensorType::get({}, concatDimSize < (1ULL << 32)
                                             ? rewriter.getI32Type()
                                             : rewriter.getI64Type());
    auto zeroI32 = stablehlo::ConstantOp::create(rewriter, concat.getLoc(),
                                                 rewriter.getZeroAttr(i32));

    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];

      if (i == largest_idx) {
        leftPadding += operandConcatDimSize;
        continue;
      }

      // Skip splat operands whose value already matches the pad margin.
      if (padSplatValue && getSplatValue(operand) == padSplatValue &&
          (leftPadding + operandConcatDimSize <= padLowExtent ||
           leftPadding >= concatDimSize - padHighExtent)) {
        leftPadding += operandConcatDimSize;
        continue;
      }

      SmallVector<Value> idxs(ndims, zeroI32);
      idxs[concatDimension] = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), i32,
          cast<ElementsAttr>(makeAttr(i32, leftPadding)));

      auto paddedOperand = stablehlo::DynamicUpdateSliceOp::create(

          rewriter, concat.getLoc(), current, operand, idxs);

      assert(concat.getType() == paddedOperand.getType());
      sdy::setSharding(paddedOperand, concatSharding);
      leftPadding += operandConcatDimSize;
      current = paddedOperand;
    }

    rewriter.replaceOp(concat, current);
    return success();
  }
};

struct ConcatToRotatePadOptimize
    : public OpRewritePattern<stablehlo::ConcatenateOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::ConcatenateOp concat,
                                PatternRewriter &rewriter) const override {
    if (concat->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto ndims = concat.getType().getShape().size();
    auto concatShape = concat.getType().getShape();
    auto concatDimension = concat.getDimension();
    auto concatDimSize = concatShape[concatDimension];

    auto concatSharding = mlir::sdy::getSharding(concat);
    if (!concatSharding)
      return failure();

    auto numDevicesAlongDimension =
        getNumDevicesAlongDimension(concatSharding, concatDimension, concat);
    if (numDevicesAlongDimension == 1) {
      return rewriter.notifyMatchFailure(
          concat,
          "numDevicesAlongDimension == 1. Communication is already optimized.");
    }

    if (concat.getNumOperands() == 2 &&
        isRotateLike(concat.getDimension(), concat.getOperands()[0],
                     concat.getOperands()[1])) {
      return rewriter.notifyMatchFailure(concat, "Explicit rotate like comm");
    }

    if (concat.getNumOperands() != 2)
      return failure();

    // Check if both operands are slices from the same source
    auto slice0 = concat.getOperands()[0].getDefiningOp<stablehlo::SliceOp>();
    auto slice1 = concat.getOperands()[1].getDefiningOp<stablehlo::SliceOp>();

    if (!slice0 || !slice1)
      return failure();

    // Both slices must come from the same source
    if (slice0.getOperand() != slice1.getOperand())
      return failure();

    // Check that dimensions other than concatDim are the same
    for (int64_t i = 0; i < ndims; i++) {
      if (i == concatDimension) {
        if (slice0.getStrides()[i] != slice1.getStrides()[i]) {
          return failure();
        }
        if (slice0.getStrides()[i] != 1) {
          return failure();
        }
        continue;
      }
      if (slice0.getStartIndices()[i] != slice1.getStartIndices()[i] ||
          slice0.getLimitIndices()[i] != slice1.getLimitIndices()[i] ||
          slice0.getStrides()[i] != slice1.getStrides()[i])
        return failure();
    }

    size_t largest_idx = 0;
    for (auto &&[idx, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandSharding = mlir::sdy::getSharding(operand);
      if (!operandSharding || (operandSharding != concatSharding))
        return failure();
      if (cast<RankedTensorType>(operand.getType())
              .getShape()[concatDimension] >
          cast<RankedTensorType>(concat.getOperands()[largest_idx].getType())
              .getShape()[concatDimension]) {
        largest_idx = idx;
      }
    }

    auto largestSlice =
        concat.getOperands()[largest_idx].getDefiningOp<stablehlo::SliceOp>();

    // The indices of the smaller one must be contained fully within the larger
    // one.
    for (auto &&[idx, operand] : llvm::enumerate(concat.getOperands())) {
      if (idx == largest_idx)
        continue;
      auto slop = operand.getDefiningOp<stablehlo::SliceOp>();
      if (largestSlice.getStartIndices()[concatDimension] >
          slop.getStartIndices()[concatDimension])
        return failure();

      if (largestSlice.getLimitIndices()[concatDimension] <
          slop.getLimitIndices()[concatDimension])
        return failure();
    }

    int64_t leftPadding = 0;
    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];
      if (i == largest_idx)
        break;
      leftPadding += operandConcatDimSize;
    }

    auto startPadLow = leftPadding;
    auto padStart = padWithUndefinedValueInDim(
        rewriter, concat.getLoc(), concat.getOperands()[largest_idx],
        concatSharding, concatDimension, leftPadding,
        concatDimSize - leftPadding -
            cast<RankedTensorType>(concat.getOperands()[largest_idx].getType())
                .getShape()[concatDimension]);
    assert(concat.getType() == padStart.getType());

    Value current = padStart;

    leftPadding = 0;

    auto i32 = RankedTensorType::get({}, concatDimSize < (1ULL << 32)
                                             ? rewriter.getI32Type()
                                             : rewriter.getI64Type());
    auto zeroI32 = stablehlo::ConstantOp::create(rewriter, concat.getLoc(),
                                                 rewriter.getZeroAttr(i32));

    for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
      auto operandConcatDimSize =
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];

      if (isZero(operand) || i == largest_idx) {
        leftPadding += operandConcatDimSize;
        continue;
      }

      auto slop = operand.getDefiningOp<stablehlo::SliceOp>();

      int64_t dstart = slop.getStartIndices()[concatDimension] -
                       largestSlice.getStartIndices()[concatDimension];

      // Note: our rotate op is a rotate left.
      int64_t offset = dstart + startPadLow;

      int64_t amt = offset - leftPadding;
      if (amt < 0) {
        amt += concatDimSize;
      }

      Value toslice = nullptr;
      if (dstart <= leftPadding &&
          concatDimSize >= leftPadding - dstart +
                               cast<RankedTensorType>(
                                   concat.getOperands()[largest_idx].getType())
                                   .getShape()[concatDimension]) {

        toslice = padWithUndefinedValueInDim(
            rewriter, concat.getLoc(), concat.getOperands()[largest_idx],
            concatSharding, concatDimension, leftPadding - dstart,
            concatDimSize - (leftPadding - dstart) -
                cast<RankedTensorType>(
                    concat.getOperands()[largest_idx].getType())
                    .getShape()[concatDimension]);
      } else {
        auto rot = enzymexla::RotateOp::create(rewriter, concat.getLoc(),
                                               padStart, amt, concatDimension);
        sdy::setSharding(padStart, concatSharding);
        toslice = rot;
      }

      SmallVector<int64_t> starts(ndims, 0);
      starts[concatDimension] = leftPadding;
      SmallVector<int64_t> strides(ndims, 1);
      SmallVector<int64_t> limits = llvm::to_vector(
          cast<RankedTensorType>(padStart.getType()).getShape());
      limits[concatDimension] =
          starts[concatDimension] +
          cast<RankedTensorType>(operand.getType()).getShape()[concatDimension];
      auto slice = stablehlo::SliceOp::create(rewriter, concat.getLoc(),
                                              toslice, starts, limits, strides);
      sdy::setSharding(slice, concatSharding);

      // TODO if the slice location is such that we
      // TODO we need to consider rotate or add, instead of using operand
      // directly.
      SmallVector<Value> idxs(ndims, zeroI32);
      idxs[concatDimension] = stablehlo::ConstantOp::create(
          rewriter, concat.getLoc(), i32,
          cast<ElementsAttr>(makeAttr(i32, leftPadding)));

      auto paddedOperand = stablehlo::DynamicUpdateSliceOp::create(

          rewriter, concat.getLoc(), current, slice, idxs);

      assert(concat.getType() == paddedOperand.getType());
      sdy::setSharding(paddedOperand, concatSharding);
      leftPadding += operandConcatDimSize;
      current = paddedOperand;
    }

    rewriter.replaceOp(concat, current);
    return success();
  }
};

// See https://github.com/EnzymeAD/Enzyme-JAX/issues/854 for the motivation
// TODO: At some point if we can come up with a cost model for this, we can do a
//       greedy search for the best ordering
template <typename opTy>
struct ReorderAssociativeOp : public OpRewritePattern<opTy> {
  using OpRewritePattern<opTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(opTy op,
                                PatternRewriter &rewriter) const override {
    bool isCommutative =
        op->template hasTrait<OpTrait::IsCommutative>() ||
        op->template hasTrait<mlir::hlo::OpTrait::IsCommutative>();

    auto lhsOp = op.getLhs();
    auto rhsOp = op.getRhs();

    auto opSharding = mlir::sdy::getSharding(op);
    if (!opSharding)
      return failure();

    auto lhsSharding = mlir::sdy::getSharding(lhsOp);
    if (!lhsSharding && !lhsOp.hasOneUse())
      return failure();

    auto rhsSharding = mlir::sdy::getSharding(rhsOp);
    if (!rhsSharding && !rhsOp.hasOneUse())
      return failure();

    auto lhsDefOp = lhsOp.template getDefiningOp<opTy>();
    if (!lhsDefOp) {
      auto rhsDefOp = rhsOp.template getDefiningOp<opTy>();
      if (!rhsDefOp)
        return failure();

      // op a (op b c)
      auto aOp = lhsOp;
      auto aOpSharding = lhsSharding;

      auto bOp = rhsDefOp.getLhs();
      auto bOpSharding = mlir::sdy::getSharding(bOp);
      if (!bOpSharding)
        return failure();

      auto cOp = rhsDefOp.getRhs();
      auto cOpSharding = mlir::sdy::getSharding(cOp);
      if (!cOpSharding)
        return failure();

      // good ordering
      if (bOpSharding == cOpSharding)
        return failure();

      if (aOpSharding == cOpSharding && isCommutative) {
        auto newOp = opTy::create(rewriter, op.getLoc(), aOp, cOp);
        sdy::setSharding(newOp, aOpSharding);
        auto newFinalOp = opTy::create(rewriter, op.getLoc(), newOp, bOp);
        sdy::setSharding(newFinalOp, opSharding);
        rewriter.replaceOp(op, newFinalOp); // op (op a c) b
        return success();
      }

      if (aOpSharding == bOpSharding) {
        auto newOp = opTy::create(rewriter, op.getLoc(), aOp, bOp);
        sdy::setSharding(newOp, aOpSharding);
        auto newFinalOp = opTy::create(rewriter, op.getLoc(), newOp, cOp);
        sdy::setSharding(newFinalOp, opSharding);
        rewriter.replaceOp(op, newFinalOp); // op (op a b) c
        return success();
      }
    } else {
      auto rhsDefOp = rhsOp.template getDefiningOp<opTy>();
      if (!rhsDefOp) {
        // op (op a b) c
        auto aOp = lhsDefOp.getLhs();
        auto aOpSharding = mlir::sdy::getSharding(aOp);
        if (!aOpSharding)
          return failure();

        auto bOp = lhsDefOp.getRhs();
        auto bOpSharding = mlir::sdy::getSharding(bOp);
        if (!bOpSharding)
          return failure();

        auto cOp = rhsOp;
        auto cOpSharding = rhsSharding;

        // good ordering
        if (aOpSharding == bOpSharding)
          return failure();

        if (aOpSharding == cOpSharding && isCommutative) {
          auto newOp = opTy::create(rewriter, op.getLoc(), aOp, cOp);
          sdy::setSharding(newOp, aOpSharding);
          auto newFinalOp = opTy::create(rewriter, op.getLoc(), newOp, bOp);
          sdy::setSharding(newFinalOp, opSharding);
          rewriter.replaceOp(op, newFinalOp); // op (op a c) b
          return success();
        }

        if (bOpSharding == cOpSharding) {
          auto newOp = opTy::create(rewriter, op.getLoc(), bOp, cOp);
          sdy::setSharding(newOp, bOpSharding);
          auto newFinalOp = opTy::create(rewriter, op.getLoc(), aOp, newOp);
          sdy::setSharding(newFinalOp, opSharding);
          rewriter.replaceOp(op, newFinalOp); // op a (op b c)
          return success();
        }
      } else {
        // op (op a b) (op c d)
        auto aOp = lhsDefOp.getLhs();
        auto aOpSharding = sdy::getSharding(aOp);
        if (!aOpSharding)
          return failure();

        auto bOp = lhsDefOp.getRhs();
        auto bOpSharding = sdy::getSharding(bOp);
        if (!bOpSharding)
          return failure();

        auto cOp = rhsDefOp.getLhs();
        auto cOpSharding = sdy::getSharding(cOp);
        if (!cOpSharding)
          return failure();

        auto dOp = rhsDefOp.getRhs();
        auto dOpSharding = sdy::getSharding(dOp);
        if (!dOpSharding)
          return failure();

        // good ordering
        if ((aOpSharding == bOpSharding) || (cOpSharding == dOpSharding))
          return failure();

        if (!isCommutative) // all nicer variants need to be commutative
          return failure();

        if (aOpSharding == cOpSharding && bOpSharding == dOpSharding) {
          auto newLhsOp = opTy::create(rewriter, op.getLoc(), aOp, cOp);
          sdy::setSharding(newLhsOp, aOpSharding);
          auto newRhsOp = opTy::create(rewriter, op.getLoc(), bOp, dOp);
          sdy::setSharding(newRhsOp, bOpSharding);
          auto newOp = opTy::create(rewriter, op.getLoc(), newLhsOp, newRhsOp);
          sdy::setSharding(newOp, opSharding);
          rewriter.replaceOp(op, newOp); // op (op a c) (op b d)
          return success();
        }

        if (aOpSharding == dOpSharding && bOpSharding == cOpSharding) {
          auto newLhsOp = opTy::create(rewriter, op.getLoc(), aOp, dOp);
          sdy::setSharding(newLhsOp, aOpSharding);
          auto newRhsOp = opTy::create(rewriter, op.getLoc(), bOp, cOp);
          sdy::setSharding(newRhsOp, bOpSharding);
          auto newOp = opTy::create(rewriter, op.getLoc(), newLhsOp, newRhsOp);
          sdy::setSharding(newOp, opSharding);
          rewriter.replaceOp(op, newOp); // op (op a d) (op b c)
          return success();
        }
      }
    }

    return failure();
  }
};

/// A `BlockOpOrder` that also indexes the zero-operand ops (`ConstantOp`,
/// `sdy::ConstantOp`, `IotaOp`) of each block by hash, so that an equivalent
/// op is found without scanning the block. Invariant: an op is in
/// `zeroOpBuckets[block][hash]` if and only if `zeroOpKeys[op]` is
/// `(block, hash)`. That is the hash the op was indexed with, which is stale
/// once its attributes change.
struct OptimizeCommBlockOrder : public BlockOpOrder {
  static bool isIndexedZeroOperandOp(Operation *op) {
    return isa<stablehlo::ConstantOp, sdy::ConstantOp, stablehlo::IotaOp>(op);
  }

  static size_t hashZeroOperandOp(Operation *op) {
    // Clear the top bit so the key never collides with DenseMapInfo<size_t>'s
    // empty (~0) or tombstone (~0 - 1) sentinels in upstream LLVM.
    return static_cast<size_t>(OperationEquivalence::computeHash(
               op, OperationEquivalence::ignoreHashValue,
               OperationEquivalence::ignoreHashValue,
               OperationEquivalence::IgnoreLocations)) &
           (std::numeric_limits<size_t>::max() >> 1);
  }

  void eraseFromIndex(Operation *op) {
    auto keyIt = zeroOpKeys.find(op);
    if (keyIt == zeroOpKeys.end())
      return;
    auto [block, hash] = keyIt->second;
    zeroOpKeys.erase(keyIt);
    auto &buckets = zeroOpBuckets.find(block)->second;
    auto bucketIt = buckets.find(hash);
    auto &ops = bucketIt->second;
    ops.erase(llvm::find(ops, op));
    if (ops.empty())
      buckets.erase(bucketIt);
  }

  // Indexes `op` with the attributes it has now, if its block is indexed.
  void recordZeroOperandOp(Operation *op) {
    if (!isIndexedZeroOperandOp(op))
      return;
    Block *block = op->getBlock();
    auto blockIt = zeroOpBuckets.find(block);
    if (blockIt == zeroOpBuckets.end()) {
      eraseFromIndex(op);
      return;
    }
    size_t hash = hashZeroOperandOp(op);
    if (auto prevIt = zeroOpKeys.find(op); prevIt != zeroOpKeys.end()) {
      if (prevIt->second.first == block && prevIt->second.second == hash)
        return;
      eraseFromIndex(op);
    }
    blockIt->second[hash].push_back(op);
    zeroOpKeys[op] = {block, hash};
  }

  // The indexed ops in the block of `candidate` that have its hash: a superset
  // of those equivalent to it. The first query on a block indexes its ops.
  ArrayRef<Operation *> findZeroOperandCandidates(Operation *candidate) {
    if (!isIndexedZeroOperandOp(candidate))
      return {};
    Block *block = candidate->getBlock();
    auto [blockIt, inserted] = zeroOpBuckets.try_emplace(block);
    if (inserted)
      for (Operation &op : *block)
        recordZeroOperandOp(&op);
    auto bucketIt = blockIt->second.find(hashZeroOperandOp(candidate));
    if (bucketIt == blockIt->second.end())
      return {};
    return bucketIt->second;
  }

  // Returns an op equivalent to `cand` preceding it in the same block, or
  // appends later equivalents in the same block to `below`. Looks at the
  // first 256 of `candidates` only.
  template <typename Range>
  Operation *findEquivalentIn(Operation *cand, Range &&candidates,
                              SmallVectorImpl<Operation *> &below,
                              Operation *skip = nullptr) {
    int seen = 0;
    for (Operation *other : candidates) {
      if (++seen > 256)
        break;
      if (other == cand || other == skip ||
          other->getBlock() != cand->getBlock())
        continue;
      if (!OperationEquivalence::isEquivalentTo(
              other, cand, OperationEquivalence::IgnoreLocations))
        continue;
      if (isBeforeInBlock(other, cand))
        return other;
      below.push_back(other);
    }
    return nullptr;
  }

  // Reuses an earlier equivalent zero-operand op in the same block (erasing
  // `v`'s defining op), or records `v`'s op and replaces later equivalents.
  Value deduplicateZeroOperandOp(Value v, PatternRewriter &rewriter) {
    Operation *op = v.getDefiningOp();
    SmallVector<Operation *> below;
    if (Operation *existing =
            findEquivalentIn(op, findZeroOperandCandidates(op), below)) {
      rewriter.eraseOp(op);
      return existing->getResult(0);
    }
    recordZeroOperandOp(op);
    for (Operation *dup : below)
      rewriter.replaceOp(dup, op->getResults());
    return v;
  }

  // Also called when an op is moved (e.g. a constant that the folder hoists to
  // another block), so that the index follows it.
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    BlockOpOrder::notifyOperationInserted(op, previous);
    recordZeroOperandOp(op);
  }

  void notifyOperationErased(Operation *op) override {
    BlockOpOrder::notifyOperationErased(op);
    eraseFromIndex(op);
  }

  void notifyBlockErased(Block *block) override {
    BlockOpOrder::notifyBlockErased(block);
    auto blockIt = zeroOpBuckets.find(block);
    if (blockIt == zeroOpBuckets.end())
      return;
    for (auto &[hash, ops] : blockIt->second)
      for (Operation *op : ops)
        zeroOpKeys.erase(op);
    zeroOpBuckets.erase(blockIt);
  }

private:
  DenseMap<Block *, DenseMap<size_t, TinyPtrVector<Operation *>>> zeroOpBuckets;
  DenseMap<Operation *, std::pair<Block *, size_t>> zeroOpKeys;
};

// A dynamic_update_slice whose window along a sharded dimension does not lie
// on shard boundaries moves data between devices, and so does every slice its
// update was narrowed to: `select(1 <= j < n-2, f(x), y)` optimized into
// `dus(y, f(slice(x, 1:n-2)), 1)` computes two rows less of `f` at the price
// of a halo exchange per slice of an intermediate, and a second one for the
// DUS. On a sharded dimension the select is cheaper, so this rewrites the DUS
// back: the update is recomputed at the operand's full extent, widening every
// slice it was built from (the rows outside the window are never read), and
// the window becomes an iota mask:
//
//   dus(y, f(slice(x, [a:b))), off)
//     -> select(off <= iota < off + s, f(slice(x, [a-off : b+(n-off-s))), y)
//
// A window on shard boundaries, an unsharded dimension, or an update whose
// computation cannot be widened (a reduction, a reshape, a narrower
// argument) is left alone.
// Readers for the backend_config of an _SPMDInternalOp_MultiSlice custom
// call: "dimension=1,amount=2,start_indices=[0, 1, 0],limit_indices=[...],
// strides=[1, 1, 1],bufferize=0".

static std::optional<int64_t> parseMultiSliceConfigInt(StringRef cfg,
                                                       StringRef key) {
  SmallVector<StringRef> items;
  cfg.split(items, ',');
  for (StringRef item : items) {
    item = item.trim();
    if (item.consume_front(key) && item.consume_front("=")) {
      int64_t v;
      if (item.getAsInteger(10, v))
        return std::nullopt;
      return v;
    }
  }
  return std::nullopt;
}

static std::optional<SmallVector<int64_t>>
parseMultiSliceConfigList(StringRef cfg, StringRef key) {
  size_t pos = cfg.find((key + "=[").str());
  if (pos == StringRef::npos)
    return std::nullopt;
  StringRef rest = cfg.drop_front(pos + key.size() + 2);
  size_t end = rest.find(']');
  if (end == StringRef::npos)
    return std::nullopt;
  SmallVector<StringRef> items;
  rest.take_front(end).split(items, ',', -1, /*KeepEmpty=*/false);
  SmallVector<int64_t> out;
  for (StringRef item : items) {
    int64_t v;
    if (item.trim().getAsInteger(10, v))
      return std::nullopt;
    out.push_back(v);
  }
  return out;
}

static bool getConstantDUSIndex(Value idx, int64_t &out) {
  DenseIntElementsAttr cst;
  if (auto sdyCst = idx.getDefiningOp<sdy::ConstantOp>()) {
    out =
        (*cast<DenseIntElementsAttr>(sdyCst.getValue()).begin()).getSExtValue();
    return true;
  }
  if (matchPattern(idx, m_Constant(&cst))) {
    out = (*cst.begin()).getSExtValue();
    return true;
  }
  return false;
}

// The window a DUS with constant start indices writes: `starts[d]` clamped
// into range, as stablehlo defines it. Fails on a non-constant index.
static bool getDUSWindow(stablehlo::DynamicUpdateSliceOp dus,
                         SmallVectorImpl<int64_t> &starts) {
  auto ty = dus.getType();
  auto updTy = dus.getUpdate().getType();
  if (!ty.hasStaticShape() || !updTy.hasStaticShape())
    return false;
  starts.clear();
  for (int64_t d = 0; d < ty.getRank(); d++) {
    int64_t off;
    if (!getConstantDUSIndex(dus.getStartIndices()[d], off))
      return false;
    starts.push_back(
        std::clamp<int64_t>(off, 0, ty.getDimSize(d) - updTy.getDimSize(d)));
  }
  return true;
}

// Is `update` a slice taken at the DUS's window of a tensor that has the
// DUS's full extent along every dimension in `dims`? Along those dimensions
// such an update is already as cheap as it gets: no part of it moves between
// shards, and the partitioner turns the pair into a local select.
static bool isSliceAtDUSWindow(stablehlo::DynamicUpdateSliceOp dus,
                               ArrayRef<int64_t> starts,
                               ArrayRef<int64_t> dims) {
  auto slice = dus.getUpdate().getDefiningOp<stablehlo::SliceOp>();
  if (!slice)
    return false;
  if (!llvm::all_of(slice.getStrides(), [](int64_t s) { return s == 1; }))
    return false;
  auto srcTy = cast<RankedTensorType>(slice.getOperand().getType());
  for (int64_t d : dims)
    if (srcTy.getDimSize(d) != dus.getType().getDimSize(d) ||
        slice.getStartIndices()[d] != starts[d])
      return false;
  return true;
}

// The value of `v` if it is a splat constant (stablehlo or sdy), null
// otherwise.
static SplatElementsAttr getSplatConstant(Value v) {
  if (auto sdyCst = v.getDefiningOp<sdy::ConstantOp>())
    return dyn_cast<SplatElementsAttr>(sdyCst.getValue());
  SplatElementsAttr splat;
  matchPattern(v, m_Constant(&splat));
  return splat;
}

// Matches `v` as an integer iota along `dim` that splat constants are added
// to or subtracted from, `v[i] = i - offset`, and sets `offset` to that offset
// plus `lo`. Both wrap around at the bit width of the element type.
static bool matchShiftedIota(Value v, int64_t dim, int64_t lo, APInt &offset) {
  auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(v.getType()));
  if (!intType)
    return false;
  offset = APInt(intType.getWidth(), lo, /*isSigned=*/true,
                 /*implicitTrunc=*/true);
  while (true) {
    if (auto iota = v.getDefiningOp<stablehlo::IotaOp>())
      return (int64_t)iota.getIotaDimension() == dim;
    if (auto sub = v.getDefiningOp<stablehlo::SubtractOp>()) {
      SplatElementsAttr splat = getSplatConstant(sub.getRhs());
      if (!splat)
        return false;
      offset += splat.getSplatValue<APInt>();
      v = sub.getLhs();
    } else if (auto add = v.getDefiningOp<stablehlo::AddOp>()) {
      if (SplatElementsAttr splat = getSplatConstant(add.getRhs())) {
        offset -= splat.getSplatValue<APInt>();
        v = add.getLhs();
      } else if (SplatElementsAttr splat = getSplatConstant(add.getLhs())) {
        offset -= splat.getSplatValue<APInt>();
        v = add.getRhs();
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
}

// The most rows that one device reads from other devices: in all, from the
// devices before it and from the devices after it along the dimension. `total`
// is the largest per-device sum across all devices and can be less than
// `fromLower + fromHigher` when different devices reach the two maxima.
struct ReadHalo {
  int64_t total = 0;
  int64_t fromLower = 0;
  int64_t fromHigher = 0;
};

// The larger of each count of `a` and `b`.
static ReadHalo maxHalo(ReadHalo a, ReadHalo b) {
  return {std::max(a.total, b.total), std::max(a.fromLower, b.fromLower),
          std::max(a.fromHigher, b.fromHigher)};
}

// What a device reads from other devices when row `i` of a result of extent
// `resultExtent` is row `i + shift` of a source of extent `sourceExtent`,
// where that row exists, and both are split evenly over `devices` devices.
static ReadHalo readHaloRows(int64_t sourceExtent, int64_t resultExtent,
                             int64_t shift, int64_t devices) {
  ReadHalo halo;
  int64_t sourceChunk = (sourceExtent + devices - 1) / devices;
  int64_t resultChunk = (resultExtent + devices - 1) / devices;
  for (int64_t k = 0; k < devices; k++) {
    // The source rows that device `k` reads.
    int64_t from = std::max<int64_t>(0, k * resultChunk + shift);
    int64_t to = std::min(
        sourceExtent, std::min(resultExtent, (k + 1) * resultChunk) + shift);
    if (from >= to)
      continue;
    // Those of them that the devices before it and after it hold.
    int64_t lower = std::max<int64_t>(0, std::min(to, k * sourceChunk) - from);
    int64_t higher =
        std::max<int64_t>(0, to - std::max(from, (k + 1) * sourceChunk));
    halo = maxHalo(halo, {lower + higher, lower, higher});
  }
  return halo;
}

// The rows a device reads from other devices, at most (see `readHaloRows`).
static int64_t rowsMovedByRead(int64_t sourceExtent, int64_t resultExtent,
                               int64_t shift, int64_t devices) {
  return readHaloRows(sourceExtent, resultExtent, shift, devices).total;
}

// Whether every stride in `strides` is 1.
static bool isUnitStrided(ArrayRef<int64_t> strides) {
  for (int64_t s : strides)
    if (s != 1)
      return false;
  return true;
}

// Whether `pad` adds an entry anywhere. One that only trims is a slice to XLA.
static bool hasPositivePadding(stablehlo::PadOp pad) {
  for (int64_t p : pad.getInteriorPadding())
    if (p > 0)
      return true;
  for (int64_t p : pad.getEdgePaddingLow())
    if (p > 0)
      return true;
  for (int64_t p : pad.getEdgePaddingHigh())
    if (p > 0)
      return true;
  return false;
}

// The padding value of `pad` if it is a splat and `pad` only adds entries at
// the edges, the pads that `PadSinkSlicesComm` rewrites; null otherwise.
static SplatElementsAttr matchSplatEdgePad(stablehlo::PadOp pad) {
  for (int64_t p : pad.getInteriorPadding())
    if (p != 0)
      return {};
  for (int64_t p : pad.getEdgePaddingLow())
    if (p < 0)
      return {};
  for (int64_t p : pad.getEdgePaddingHigh())
    if (p < 0)
      return {};
  return getSplatConstant(pad.getPaddingValue());
}

// What a computation communicates: its collectives, and the elements they
// move.
struct CommCost {
  int64_t collectives = 0;
  int64_t elements = 0;
};

// Adds to `cost` the collective by which `op` reads `source` along `dim`,
// where row `i` of the result, of extent `resultExtent`, is row `i + shift`
// of `source`: none if every device holds the rows it reads. A `source`
// computed from constants is not charged either: XLA folds such a read where
// it can.
static void addReadCost(CommCost &cost, Operation *op, Value source,
                        int64_t dim, int64_t resultExtent, int64_t shift) {
  auto ty = cast<RankedTensorType>(source.getType());
  int64_t rows = rowsMovedByRead(
      ty.getDimSize(dim), resultExtent, shift,
      getNumDevicesAlongDimension(getEffectiveSharding(source), dim, op));
  if (rows == 0 || isConstantExpression(source))
    return;
  cost.collectives++;
  cost.elements += rows * (ty.getNumElements() / ty.getDimSize(dim));
}

// Adds to `cost` what `op` communicates, for the ops a `Widener` widens or
// creates. A slice, a pad and the update of a DUS read their source across
// devices along a sharded dimension unless each device holds the rows it
// needs; a rotation and its kin with several results read the rows they shift
// by. Any other op costs nothing: elementwise ops, which make up the rest of
// an update, move no data.
static void addCommCost(CommCost &cost, Operation *op) {
  if (op->getNumOperands() == 0 || op->getNumResults() == 0)
    return;
  auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op);
  Value source = dus ? dus.getUpdate() : op->getOperand(0);
  auto ty = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  auto sourceTy = dyn_cast<RankedTensorType>(source.getType());
  if (!ty || !sourceTy || !ty.hasStaticShape() || !sourceTy.hasStaticShape() ||
      sourceTy.getNumElements() == 0 || !getEffectiveSharding(source))
    return;
  int64_t rank = sourceTy.getRank();
  if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
    for (int64_t d = 0; d < rank; d++)
      if (slice.getStrides()[d] == 1)
        addReadCost(cost, op, source, d, ty.getDimSize(d),
                    slice.getStartIndices()[d]);
  } else if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
    for (int64_t d = 0; d < rank; d++)
      if (pad.getInteriorPadding()[d] == 0)
        addReadCost(cost, op, source, d, ty.getDimSize(d),
                    -pad.getEdgePaddingLow()[d]);
  } else if (dus) {
    SmallVector<int64_t> starts;
    if (!getDUSWindow(dus, starts))
      return;
    for (int64_t d = 0; d < rank; d++)
      // A slice written back at its own window stays where it is.
      if (!isSliceAtDUSWindow(dus, starts, d))
        addReadCost(cost, op, source, d, ty.getDimSize(d), -starts[d]);
  } else if (auto rotate = dyn_cast<enzymexla::RotateOp>(op)) {
    int64_t dim = rotate.getDimension(), extent = sourceTy.getDimSize(dim);
    addReadCost(cost, op, source, dim, extent,
                ((rotate.getAmount() % extent) + extent) % extent);
  } else if (auto multiSlice = dyn_cast<enzymexla::MultiSliceOp>(op)) {
    int64_t dim = multiSlice.getDimension();
    addReadCost(cost, op, source, dim, sourceTy.getDimSize(dim),
                multiSlice.getAmount());
  } else if (auto call = dyn_cast<stablehlo::CustomCallOp>(op)) {
    // The lowered forms of a multislice, a multirotate and a wrap: the first
    // shifts by up to `amount` rows, the others by up to `left_amount` rows
    // one way and `right_amount` the other, a collective each.
    SpmdInternalOpKind kind = classifySpmdInternalOp(call);
    auto config = call->getAttrOfType<StringAttr>("backend_config");
    if (!config || (kind != SpmdInternalOpKind::MultiSlice &&
                    kind != SpmdInternalOpKind::MultiRotate &&
                    kind != SpmdInternalOpKind::Wrap))
      return;
    int64_t dim =
        parseMultiSliceConfigInt(config.getValue(), "dimension").value_or(-1);
    if (dim < 0 || dim >= rank)
      return;
    for (StringRef key : {"amount", "left_amount", "right_amount"})
      addReadCost(cost, op, source, dim, sourceTy.getDimSize(dim),
                  parseMultiSliceConfigInt(config.getValue(), key).value_or(0));
  }
}

// The rows by which `rotate_spmd` rotates the operand of `rotate` in a
// `_SPMDInternalOp_MultiRotate` call: to the left if positive, to the right if
// negative, whichever is within a shard (see RotateSpmdOptimize). Zero for a
// rotation that it does not lower to such a call.
static int64_t getMultiRotateAmount(enzymexla::RotateOp rotate) {
  auto ty = dyn_cast<RankedTensorType>(rotate.getType());
  sdy::TensorShardingAttr sharding = getEffectiveSharding(rotate.getOperand());
  if (!ty || !ty.hasStaticShape() || ty.getNumElements() == 0 || !sharding)
    return 0;
  int64_t dim = rotate.getDimension(), extent = ty.getDimSize(dim);
  int64_t amount = ((rotate.getAmount() % extent) + extent) % extent;
  int64_t shard =
      getSpmdHaloShardBounds(extent,
                             getNumDevicesAlongDimension(sharding, dim, rotate))
          .lastShardSize;
  if (amount <= shard)
    return amount;
  if (extent - amount <= shard)
    return amount - extent;
  return 0;
}

// Adds to `cost` what `created`, the ops that a `Widener` created,
// communicate (see addCommCost). The rotations of one value along one
// dimension in one block are charged together: `rotate_spmd` lowers each of
// them to a `_SPMDInternalOp_MultiRotate` call, and
// reuseMultiRotateCallsInBlock leaves one call of those on one operand. That
// call exchanges one halo per direction, as wide as the longest rotation that
// way, however many rotations it computes. When a new rotation strictly extends
// a surviving rotation of the same operand that already dominates `anchor` in
// the same direction, only charge the incremental halo cost.
static void addCreatedCommCost(CommCost &cost, ArrayRef<Operation *> created,
                               const DenseSet<Operation *> &createdSet,
                               const SetVector<Operation *> &narrowOps,
                               const DenseSet<Operation *> &kept,
                               Operation *anchor,
                               OptimizeCommBlockOrder *blockOrder) {
  // The longest rotations of a value to the left and to the right, and one of
  // its rotations.
  struct Halo {
    int64_t left = 0;
    int64_t right = 0;
    Operation *rotate = nullptr;
  };
  llvm::MapVector<std::tuple<Value, int64_t, Block *>, Halo> halos;
  for (Operation *op : created) {
    auto rotate = dyn_cast<enzymexla::RotateOp>(op);
    int64_t amount = rotate ? getMultiRotateAmount(rotate) : 0;
    if (amount == 0) {
      addCommCost(cost, op);
      continue;
    }
    Halo &halo = halos[std::make_tuple(
        rotate.getOperand(), (int64_t)rotate.getDimension(), op->getBlock())];
    halo.rotate = op;
    halo.left = std::max(halo.left, amount);
    halo.right = std::max(halo.right, -amount);
  }
  for (const auto &[key, halo] : halos) {
    Value source = std::get<0>(key);
    int64_t dim = std::get<1>(key);
    Block *block = std::get<2>(key);
    int64_t extent = cast<RankedTensorType>(source.getType()).getDimSize(dim);
    sdy::TensorShardingAttr srcSharding = getEffectiveSharding(source);
    int64_t existingLeft = 0;
    int64_t existingRight = 0;
    if (block == anchor->getBlock()) {
      for (Operation *user : source.getUsers()) {
        if (user->getBlock() != block || createdSet.contains(user) ||
            !blockOrder->isBeforeInBlock(user, anchor))
          continue;
        if (narrowOps.contains(user) && !kept.contains(user))
          continue;
        if (auto rot = dyn_cast<enzymexla::RotateOp>(user)) {
          if (rot.getDimension() != dim ||
              getEffectiveSharding(rot.getResult()) != srcSharding)
            continue;
          int64_t amount = getMultiRotateAmount(rot);
          existingLeft = std::max(existingLeft, amount);
          existingRight = std::max(existingRight, -amount);
        } else if (auto cc = dyn_cast<stablehlo::CustomCallOp>(user);
                   cc &&
                   classifySpmdInternalOp(cc) ==
                       SpmdInternalOpKind::MultiRotate &&
                   cc.getNumOperands() == 1 && cc.getNumResults() > 0 &&
                   getEffectiveSharding(cc.getResult(0)) == srcSharding) {
          auto cfg = cc->getAttrOfType<StringAttr>("backend_config");
          if (!cfg)
            continue;
          auto ccDim = parseMultiSliceConfigInt(cfg.getValue(), "dimension");
          auto leftAmt =
              parseMultiSliceConfigInt(cfg.getValue(), "left_amount");
          auto rightAmt =
              parseMultiSliceConfigInt(cfg.getValue(), "right_amount");
          if (!ccDim || !leftAmt || !rightAmt || *ccDim != dim)
            continue;
          existingLeft = std::max(existingLeft, *leftAmt);
          existingRight = std::max(existingRight, *rightAmt);
        }
      }
    }
    if (halo.left > 0) {
      CommCost before, after;
      if (existingLeft > 0 && halo.left > existingLeft)
        addReadCost(before, halo.rotate, source, dim, extent, existingLeft);
      addReadCost(after, halo.rotate, source, dim, extent, halo.left);
      cost.collectives +=
          std::max<int64_t>(0, after.collectives - before.collectives);
      cost.elements += std::max<int64_t>(0, after.elements - before.elements);
    }
    if (halo.right > 0) {
      CommCost before, after;
      if (existingRight > 0 && halo.right > existingRight)
        addReadCost(before, halo.rotate, source, dim, extent,
                    extent - existingRight);
      addReadCost(after, halo.rotate, source, dim, extent, extent - halo.right);
      cost.collectives +=
          std::max<int64_t>(0, after.collectives - before.collectives);
      cost.elements += std::max<int64_t>(0, after.elements - before.elements);
    }
  }
}

// Moves the slices feeding the update of a DUS down to the DUS itself.
//
// After `select_comp_iota_to_dus` and friends, an update written into the
// interior of a sharded dimension is typically computed from slices of
// full-size tensors taken at the window: `dus(x, f(slice(a, w), slice(b, w)),
// w)`. Every such slice shifts data between shards when the window is not
// on the shard boundaries, and so does the DUS. `f` is elementwise-like, so
// the same values are obtained by computing it at the full extent and
// slicing the result once: `dus(x, slice(f(a, b), w), w)`, a DUS of a slice
// at its own window, which XLA's partitioner handles without moving data
// (it becomes a local select). The rows outside
// the window are computed and discarded; the pattern only applies when that
// extra work is a bounded fraction of the window (max_extra_percent), and
// when the wide computation communicates no more than the narrow one
// (`Widener::communicatesNoMore`): where a slice cannot be widened, its
// operand is rotated or padded instead, which moves data as well.
//
// The ops of `f` are rebuilt at the full extent, reusing an existing
// equivalent op when there is one. Other users of the narrow intermediates
// are redirected to slices of the wide ones, so each value is computed once.
// The main pipeline moves slices the other way to save work; this pattern
// runs only in the communication optimizer, after sharding propagation, and
// does not fire on an update that is already a slice at the window, so the
// two do not cycle.
struct DUSSinkSlicesComm
    : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  int maxExtraPercent;
  OptimizeCommBlockOrder *blockOrder;
  DUSSinkSlicesComm(MLIRContext *context, int maxExtraPercent,
                    OptimizeCommBlockOrder *blockOrder,
                    PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), maxExtraPercent(maxExtraPercent),
        blockOrder(blockOrder) {}

  // Builds values whose dimension `dim` is `lo + size + hi` long and whose
  // entry i along it equals entry i - lo of the original wherever both
  // exist; the other entries are unspecified. `lo` and `hi` are usually
  // non-negative (the value is widened), but either may be negative when a
  // slice has to leave its operand on one side only: the operand is then
  // recomputed on exactly the window needed, shifted, rather than widened
  // on both sides and sliced again. Every op it creates is recorded so that
  // a failed attempt can be undone.
  struct Widener {
    PatternRewriter &rewriter;
    // The DUS being rewritten.
    Operation *anchor;
    OptimizeCommBlockOrder *blockOrder;
    int maxExtraPercent;
    SmallVector<Operation *> created;
    DenseSet<Operation *> createdSet;
    llvm::MapVector<std::tuple<Value, int64_t, int64_t, int64_t>, Value> cache;
    // The other results of a widened multi-result call: reused by later
    // widenings, but their narrow versions keep their other users (the
    // narrow call stays for them, so a redirect would only add a shift).
    llvm::MapVector<std::tuple<Value, int64_t, int64_t, int64_t>, Value>
        aliases;
    // Memoized failed widen attempts within this Widener to avoid exponential
    // re-traversal of failing DAG subgraphs. `failedNoPad` tracks failures
    // under `allowPadDus = false` so they do not poison later unrestricted
    // widenings.
    DenseSet<std::tuple<Value, int64_t, int64_t, int64_t>> failed;
    DenseSet<std::tuple<Value, int64_t, int64_t, int64_t>> failedNoPad;
    // The first widening of a value that is not cheap to recompute, by the
    // extent it is widened to: `(v, dim, extent) -> (lo, wide)`. Another
    // window of that extent on the value is a rotation of it.
    llvm::MapVector<std::tuple<Value, int64_t, int64_t>,
                    std::pair<int64_t, Value>>
        wideByExtent;
    // Whether non-shifted widening may widen `PadOp` and `DynamicUpdateSliceOp`
    // ancestors. Disabled during the speculative non-shifted probe in
    // `widenSlice` so shifted reads of pads/DUS still rotate rather than widen
    // them.
    bool allowPadDus = true;
    // The state to roll back to when a speculative recompute in `widenSlice`
    // is given up. `failed` and `failedNoPad` are kept: their keys are values
    // from before the checkpoint, and an entry that the rolled-back state
    // explains only gives up a widening that might have succeeded.
    struct Checkpoint {
      size_t createdSize = 0;
      size_t cacheSize = 0;
      size_t duplicatesSize = 0;
      size_t aliasesSize = 0;
      size_t wideByExtentSize = 0;
    };

    Checkpoint checkpoint() const {
      return {created.size(), cache.size(), duplicates.size(), aliases.size(),
              wideByExtent.size()};
    }

    Widener(PatternRewriter &rewriter, Operation *anchor,
            OptimizeCommBlockOrder *blockOrder, int maxExtraPercent)
        : rewriter(rewriter), anchor(anchor), blockOrder(blockOrder),
          maxExtraPercent(maxExtraPercent) {
      assert(blockOrder && "Widener requires OptimizeCommBlockOrder");
    }

    bool isBeforeInBlock(Operation *a, Operation *b) const {
      return blockOrder->isBeforeInBlock(a, b);
    }

    void rollbackTo(Checkpoint cp) {
      while (created.size() > cp.createdSize) {
        Operation *op = created.pop_back_val();
        createdSet.erase(op);
        rewriter.eraseOp(op);
      }
      while (cache.size() > cp.cacheSize)
        cache.pop_back();
      while (aliases.size() > cp.aliasesSize)
        aliases.pop_back();
      while (wideByExtent.size() > cp.wideByExtentSize)
        wideByExtent.pop_back();
      duplicates.truncate(cp.duplicatesSize);
    }

    void rollback() {
      rollbackTo({});
      failed.clear();
      failedNoPad.clear();
    }

    Value track(Value v) {
      Operation *op = v.getDefiningOp();
      created.push_back(op);
      createdSet.insert(op);
      // Re-index after callers attach attributes such as `sdy.sharding`.
      blockOrder->recordZeroOperandOp(op);
      return v;
    }

    template <typename Range>
    Operation *findExistingIn(Operation *cand, Range &&candidates) {
      SmallVector<Operation *> below;
      if (Operation *existing = blockOrder->findEquivalentIn(
              cand, std::forward<Range>(candidates), below, anchor))
        return existing;
      for (Operation *user : below)
        if (!createdSet.contains(user))
          duplicates.emplace_back(user, cand);
      return nullptr;
    }

    // An op equivalent to `cand` that already exists ahead of it, if any.
    // Looked for in the zero-operand index for an op without operands, or
    // among the users of the first non-constant operand (of the first operand
    // when all are constants). One placed after `cand` cannot be reused
    // (the ops being built sit between the two), but `cand` can take its place
    // once the widening has succeeded: it is remembered for `dedupe`. (The
    // anchors are visited from the last up, so an earlier anchor's copy is
    // usually below.)
    Operation *findExisting(Operation *cand) {
      if (cand->getNumOperands() == 0)
        return findExistingIn(cand,
                              blockOrder->findZeroOperandCandidates(cand));
      Value searchOperand = cand->getOperand(0);
      for (Value operand : cand->getOperands()) {
        if (matchPattern(operand, m_Constant()) ||
            operand.getDefiningOp<sdy::ConstantOp>())
          continue;
        searchOperand = operand;
        break;
      }
      return findExistingIn(cand, searchOperand.getUsers());
    }

    // Equivalent ops below a created op, replaced by it once the widening
    // has succeeded (a failed one erases the created op instead).
    SmallVector<std::pair<Operation *, Operation *>> duplicates;
    void dedupe() {
      DenseSet<Operation *> gone;
      for (auto [below, cand] : duplicates) {
        if (gone.contains(below) || !createdSet.contains(cand) ||
            !isBeforeInBlock(cand, below))
          continue;
        rewriter.replaceOp(below, cand->getResults());
        gone.insert(below);
      }
      duplicates.clear();
    }

    // Records a freshly created op, or swaps it for an existing equivalent.
    Value finish(Value v) {
      Operation *op = v.getDefiningOp();
      if (Operation *existing = findExisting(op)) {
        rewriter.eraseOp(op);
        return existing->getResult(0);
      }
      return track(v);
    }

    static RankedTensorType widenedType(RankedTensorType ty, int64_t dim,
                                        int64_t lo, int64_t hi) {
      SmallVector<int64_t> shape(ty.getShape());
      shape[dim] += lo + hi;
      return RankedTensorType::get(shape, ty.getElementType());
    }

    static void copySharding(Value from, Value to) {
      if (auto sharding = getEffectiveSharding(from))
        sdy::setSharding(to, sharding);
    }

    template <typename T>
    Value splat(Location loc, RankedTensorType ty, const T &val, Value like) {
      Value res = stablehlo::ConstantOp::create(
          rewriter, loc, cast<ElementsAttr>(makeAttr(ty, val)));
      copySharding(like, res);
      return finish(res);
    }

    // Shifts and/or resizes `x` along `dim`. Reuses the defining op directly
    // when `x` is a splat constant, a broadcast along `dim`, a (shifted) iota,
    // or a pad (merging edge padding when `interior[dim] == 0` and reusing its
    // padding value otherwise), and falls back to signed edge padding with
    // zero.
    Value padDim(Location loc, Value x, int64_t dim, int64_t lowPad,
                 int64_t highPad, Value padVal = {}) {
      if (lowPad == 0 && highPad == 0)
        return x;
      auto ty = cast<RankedTensorType>(x.getType());
      auto newTy = widenedType(ty, dim, lowPad, highPad);
      if (SplatElementsAttr splat = getSplatConstant(x)) {
        auto newAttr =
            SplatElementsAttr::get(newTy, splat.getSplatValue<Attribute>());
        Value res =
            isa_and_nonnull<sdy::ConstantOp>(x.getDefiningOp())
                ? Value(sdy::ConstantOp::create(rewriter, loc, newAttr))
                : Value(stablehlo::ConstantOp::create(rewriter, loc, newAttr));
        copySharding(x, res);
        return finish(res);
      }
      if (auto bcast = x.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
        auto bcastDims = bcast.getBroadcastDimensions();
        auto it = llvm::find(bcastDims, dim);
        auto srcTy = cast<RankedTensorType>(bcast.getOperand().getType());
        if (it == bcastDims.end() ||
            srcTy.getDimSize(it - bcastDims.begin()) == 1) {
          Value res = stablehlo::BroadcastInDimOp::create(
              rewriter, loc, newTy, bcast.getOperand(), bcastDims);
          copySharding(x, res);
          return finish(res);
        }
      }
      if (APInt offset; matchShiftedIota(x, dim, lowPad, offset))
        return shiftedIota(loc, newTy, dim, offset, x);
      if (auto iota = x.getDefiningOp<stablehlo::IotaOp>()) {
        int64_t iotaDim = iota.getIotaDimension();
        return shiftedIota(loc, newTy, iotaDim, iotaDim == dim ? lowPad : 0, x);
      }
      if (auto pad = x.getDefiningOp<stablehlo::PadOp>()) {
        padVal = pad.getPaddingValue();
        if (pad.getInteriorPadding()[dim] == 0) {
          SmallVector<int64_t> low(pad.getEdgePaddingLow()),
              high(pad.getEdgePaddingHigh());
          int64_t origLow = low[dim], origHigh = high[dim];
          low[dim] += lowPad;
          high[dim] += highPad;
          bool onlyThisDim = true;
          for (int64_t d = 0; d < ty.getRank() && onlyThisDim; d++)
            if (d != dim && (low[d] != 0 || high[d] != 0 ||
                             pad.getInteriorPadding()[d] != 0))
              onlyThisDim = false;
          // When no other dimension is padded and every padding entry `pad`
          // added along `dim` is absent or trimmed away, all in-bounds rows
          // come directly from `pad.getOperand()`; recurse so constants and
          // iotas simplify without emitting a pad.
          if (onlyThisDim && (origLow <= 0 || low[dim] <= 0) &&
              (origHigh <= 0 || high[dim] <= 0) &&
              getEffectiveSharding(pad.getOperand()) == getEffectiveSharding(x))
            return padDim(loc, pad.getOperand(), dim, low[dim], high[dim],
                          padVal);
          Value res =
              stablehlo::PadOp::create(rewriter, loc, pad.getOperand(), padVal,
                                       low, high, pad.getInteriorPadding());
          copySharding(x, res);
          return finish(res);
        }
      }
      if (!padVal)
        padVal = finish(stablehlo::ConstantOp::create(
            rewriter, loc,
            cast<ElementsAttr>(
                makeAttr(RankedTensorType::get({}, ty.getElementType()), 0))));
      SmallVector<int64_t> low(ty.getRank(), 0), high(ty.getRank(), 0),
          interior(ty.getRank(), 0);
      low[dim] = lowPad;
      high[dim] = highPad;
      Value res = stablehlo::PadOp::create(rewriter, loc, x, padVal, low, high,
                                           interior);
      copySharding(x, res);
      return finish(res);
    }

    // Moves the window of a slice of `x`. When the new window leaves `x`,
    // `x` is recomputed on exactly that window.
    Value widenSlice(Operation *op, Value x, int64_t dim,
                     SmallVector<int64_t> starts, SmallVector<int64_t> limits,
                     ArrayRef<int64_t> strides, int64_t lo, int64_t hi) {
      if (strides[dim] != 1)
        return nullptr;
      const bool shifted = lo < 0 || hi < 0;
      auto xTy = cast<RankedTensorType>(x.getType());
      int64_t a = starts[dim], b = limits[dim], m = xTy.getDimSize(dim);
      int64_t na = a - lo, nb = b + hi;
      int64_t devices = 1;
      if (auto xs = getEffectiveSharding(x))
        devices = getNumDevicesAlongDimension(xs, dim, op);
      // When `x` itself is read shifted (the window moved, or a fallback
      // moves a halo of it), first take what the slice keeps along the
      // unsharded dimensions (the levels of a field), so that the shift is
      // of that slab and not of the whole array: the partitioner exchanges
      // the halo of its operand before slicing the other dimensions.
      auto preSlice = [&]() {
        SmallVector<int64_t> preStarts(xTy.getRank(), 0),
            preLimits(xTy.getShape()), preStrides(xTy.getRank(), 1);
        bool pre = false;
        for (int64_t d = 0; d < xTy.getRank(); d++) {
          if (d == dim || strides[d] != 1 ||
              (starts[d] == 0 && limits[d] == xTy.getDimSize(d)))
            continue;
          int64_t dev = 1;
          if (auto xs = getEffectiveSharding(x))
            dev = getNumDevicesAlongDimension(xs, d, op);
          if (dev > 1)
            continue;
          preStarts[d] = starts[d];
          preLimits[d] = limits[d];
          starts[d] = 0;
          limits[d] = limits[d] - preStarts[d];
          pre = true;
        }
        if (!pre)
          return;
        Value xs = stablehlo::SliceOp::create(rewriter, op->getLoc(), x,
                                              preStarts, preLimits, preStrides);
        copySharding(x, xs);
        x = finish(xs);
        xTy = cast<RankedTensorType>(x.getType());
      };
      Value xw = x;
      if (na < 0 || nb > m) {
        int64_t reqLo = -na, reqHi = nb - m;
        if (!shifted && (reqLo < 0 || reqHi < 0)) {
          // The window leaves `x` on one side only: `x` is read shifted.
          // Recompute it only without emitting a fallback; otherwise roll back
          // and rotate or pad `x` itself.
          Checkpoint cp = checkpoint();
          xw = widen(x, dim, reqLo, reqHi);
          if (!xw)
            rollbackTo(cp);
          // When the requested window is wider than `x`, try widening `x`
          // non-shifted to that extent (without widening Pad/DUS ancestors) and
          // rotating the wide value, rather than falling back to padding narrow
          // `x`.
          if (!xw && nb - na > m) {
            // `x` grows on the side where the window leaves it.
            int64_t extra = (nb - na) - m;
            int64_t wLo = reqLo > 0 ? extra : 0;
            Value baseWide;
            {
              llvm::SaveAndRestore<bool> noPadDus(allowPadDus, false);
              baseWide = widen(x, dim, wLo, extra - wLo);
            }
            int64_t wideDevices = 1;
            if (baseWide)
              if (auto sharding = getEffectiveSharding(baseWide))
                wideDevices = getNumDevicesAlongDimension(sharding, dim, op);
            if (!baseWide || wideDevices <= 1 ||
                isConstantExpression(baseWide) ||
                baseWide.getDefiningOp<stablehlo::PadOp>()) {
              rollbackTo(cp);
            } else {
              int64_t extent = nb - na;
              int64_t amount = (((na + wLo) % extent) + extent) % extent;
              assert(amount != 0 && "window is not shifted against the value");
              OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPointAfterValue(baseWide);
              xw = enzymexla::RotateOp::create(rewriter, op->getLoc(), baseWide,
                                               static_cast<int32_t>(amount),
                                               static_cast<int32_t>(dim));
              copySharding(baseWide, xw);
              xw = finish(xw);
            }
          }
        } else {
          xw = widen(x, dim, reqLo, reqHi);
        }
        if (xw) {
          nb -= na;
          na = 0;
        } else {
          if (shifted)
            return nullptr;
          // A pad of a slice that is whole along `dim` would only be rebuilt
          // as itself: nothing to sink. This is checked on the slice rather
          // than on its slab below, which is a new op when the slice is not
          // found among the first users of `x` that `findExisting` scans.
          if (isa<stablehlo::PadOp>(anchor) &&
              anchor->getOperand(0) == op->getResult(0) && a == 0 && b == m)
            return nullptr;
          // If `x` is a same-dimension rotation and `[a, b)` does not wrap
          // around its operand, absorb the rotation into the pad bounds when
          // padding the unrotated operand communicates no more.
          const bool useRotate =
              nb - na == m && devices > 1 && !isConstantExpression(x);
          if (!useRotate && m > 0) {
            if (auto prevRot = x.getDefiningOp<enzymexla::RotateOp>();
                prevRot && prevRot.getDimension() == dim &&
                getEffectiveSharding(prevRot.getOperand()) ==
                    getEffectiveSharding(x)) {
              int64_t aShifted = (((a + prevRot.getAmount()) % m) + m) % m;
              if (aShifted + (b - a) <= m) {
                int64_t naShifted = aShifted - lo;
                int64_t nbShifted = aShifted + (b - a) + hi;
                ReadHalo hOrig = readHaloRows(m, nb - na, na, devices);
                ReadHalo hNew = readHaloRows(m, nb - na, naShifted, devices);
                int64_t cOrig = (hOrig.fromLower > 0 ? 1 : 0) +
                                (hOrig.fromHigher > 0 ? 1 : 0);
                int64_t cNew = (hNew.fromLower > 0 ? 1 : 0) +
                               (hNew.fromHigher > 0 ? 1 : 0);
                if (cNew <= cOrig && hNew.total <= hOrig.total) {
                  x = prevRot.getOperand();
                  na = naShifted;
                  nb = nbShifted;
                }
              }
            }
          }
          preSlice();
          xw = x;
          if (useRotate) {
            // `x` cannot be recomputed on the wider window (an argument, or an
            // op the widener does not know), but the window has its size: the
            // entries that would come from outside `x` are never read, so a
            // rotation of `x` serves, and is the cheapest exchange of a halo.
            // Rotations of one value by several amounts are later grouped.
            int64_t amount = ((na % m) + m) % m;
            Value shardingSrc = x;
            if (auto prevRot = x.getDefiningOp<enzymexla::RotateOp>();
                prevRot && prevRot.getDimension() == dim) {
              x = prevRot.getOperand();
              amount = (((amount + prevRot.getAmount()) % m) + m) % m;
            }
            if (amount == 0) {
              xw = x;
            } else {
              xw = enzymexla::RotateOp::create(rewriter, op->getLoc(), x,
                                               static_cast<int32_t>(amount),
                                               static_cast<int32_t>(dim));
              copySharding(shardingSrc, xw);
              xw = finish(xw);
            }
            na = 0;
            nb = m;
          } else if (na < 0 || nb > m) {
            // Either the window has a different size, or `rotate_spmd` would
            // not lower a rotation of `x` (unsharded along `dim`, or computed
            // from constants; see `isValidSpmdHaloOperand`). Signed edge
            // padding produces the `[na, nb)` window directly.
            xw = padDim(op->getLoc(), x, dim, -na, nb - m);
            nb -= na;
            na = 0;
          }
        }
      } else if (rowsMovedByRead(m, nb - na, na, devices) > 0) {
        preSlice();
        xw = x;
      }
      starts[dim] = na;
      limits[dim] = nb;
      auto xwTy = cast<RankedTensorType>(xw.getType());
      bool whole = llvm::all_of(strides, [](int64_t s) { return s == 1; });
      for (int64_t d = 0; d < xwTy.getRank() && whole; d++)
        whole = starts[d] == 0 && limits[d] == xwTy.getDimSize(d);
      if (whole)
        return xw;
      Value res = stablehlo::SliceOp::create(rewriter, op->getLoc(), xw, starts,
                                             limits, strides);
      copySharding(op->getResult(0), res);
      return finish(res);
    }

    // Looks for an existing rotation of `v` by `-lo` along `dim` that already
    // dominates `insertBefore` (so it can be reused for a pure shift with zero
    // new ops and zero new communication).
    Value findExistingRotation(Value v, int64_t dim, int64_t lo,
                               Operation *insertBefore) const {
      if (isConstantExpression(v))
        return nullptr;
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || !ty.hasStaticShape())
        return nullptr;
      int64_t m = ty.getDimSize(dim);
      if (m <= 0)
        return nullptr;
      int64_t amount = (((-lo) % m) + m) % m;
      if (amount == 0)
        return v;
      int64_t signedShift = amount <= m / 2 ? amount : amount - m;
      sdy::TensorShardingAttr vSharding = getEffectiveSharding(v);
      Block *block = anchor->getBlock();
      for (Operation *user : v.getUsers()) {
        if (user->getBlock() != block || !isBeforeInBlock(user, insertBefore))
          continue;
        if (auto rot = dyn_cast<enzymexla::RotateOp>(user)) {
          if (rot.getDimension() == dim &&
              (((rot.getAmount() % m) + m) % m) == amount &&
              getEffectiveSharding(rot.getResult()) == vSharding)
            return rot.getResult();
        } else if (auto cc = dyn_cast<stablehlo::CustomCallOp>(user);
                   cc &&
                   classifySpmdInternalOp(cc) ==
                       SpmdInternalOpKind::MultiRotate &&
                   cc.getNumOperands() == 1) {
          auto cfg = cc->getAttrOfType<StringAttr>("backend_config");
          if (!cfg)
            continue;
          auto ccDim = parseMultiSliceConfigInt(cfg.getValue(), "dimension");
          auto leftAmt =
              parseMultiSliceConfigInt(cfg.getValue(), "left_amount");
          auto rightAmt =
              parseMultiSliceConfigInt(cfg.getValue(), "right_amount");
          if (!ccDim || !leftAmt || !rightAmt || *ccDim != dim ||
              *leftAmt < 0 || *rightAmt < 0 ||
              *leftAmt + *rightAmt + 1 != (int64_t)cc.getNumResults() ||
              signedShift < -*rightAmt || signedShift > *leftAmt)
            continue;
          Value r = cc.getResult(*leftAmt - signedShift);
          if (r.getType() == ty && getEffectiveSharding(r) == vSharding)
            return r;
        }
      }
      return nullptr;
    }

    // Composes a pure shift onto `src` along `dim` by `newAmt` (normalized in
    // `[0, m)`), reusing an existing dominating rotation when available and
    // otherwise emitting a new rotation at the current insertion point (right
    // after `op`) only in a direction where `src` already rotates.
    Value composeRotate(Operation *op, Value src, Value origVal, int64_t dim,
                        int64_t newAmt, bool allowLeft, bool allowRight,
                        Location loc) {
      if (newAmt == 0)
        return src;
      if (src.getType() != origVal.getType())
        return nullptr;
      auto ty = cast<RankedTensorType>(origVal.getType());
      int64_t m = ty.getDimSize(dim);
      if (op->getBlock() == anchor->getBlock()) {
        if (Value existing = findExistingRotation(src, dim, -newAmt, op))
          return existing;
      }
      int64_t signedShift = (newAmt <= m / 2) ? newAmt : (newAmt - m);
      if ((signedShift > 0 && !allowLeft) || (signedShift < 0 && !allowRight))
        return nullptr;
      sdy::TensorShardingAttr srcSharding = getEffectiveSharding(src);
      int64_t devices =
          srcSharding ? getNumDevicesAlongDimension(srcSharding, dim, anchor)
                      : 1;
      if (devices <= 1 || !isValidSpmdHaloOperand(src, srcSharding) ||
          srcSharding != getEffectiveSharding(origVal))
        return nullptr;
      int64_t shiftDist = std::abs(signedShift);
      auto bounds = getSpmdHaloShardBounds(m, devices);
      if (bounds.lastShardSize <= 0 || shiftDist > bounds.lastShardSize)
        return nullptr;
      Value res = enzymexla::RotateOp::create(rewriter, loc, src,
                                              static_cast<int32_t>(newAmt),
                                              static_cast<int32_t>(dim));
      copySharding(origVal, res);
      return finish(res);
    }

    Value widen(Value v, int64_t dim, int64_t lo, int64_t hi) {
      if (lo == 0 && hi == 0)
        return v;
      auto key = std::make_tuple(v, dim, lo, hi);
      if (auto it = cache.find(key); it != cache.end())
        return it->second;
      if (auto it = aliases.find(key); it != aliases.end())
        return it->second;
      if (lo + hi == 0 && rewriter.getInsertionBlock() == anchor->getBlock() &&
          rewriter.getInsertionPoint() != anchor->getBlock()->end()) {
        Operation *insertBefore = &*rewriter.getInsertionPoint();
        if (Value existing = findExistingRotation(v, dim, lo, insertBefore))
          return existing;
      }
      if (failed.contains(key) || (!allowPadDus && failedNoPad.contains(key)))
        return nullptr;
      Value res = widenImpl(v, dim, lo, hi);
      if (res)
        cache.try_emplace(key, res);
      else if (allowPadDus)
        failed.insert(key);
      else
        failedNoPad.insert(key);
      return res;
    }

    // An iota along `iotaDim`, minus the splat of `offset` unless that is zero.
    template <typename T>
    Value shiftedIota(Location loc, RankedTensorType ty, int64_t iotaDim,
                      const T &offset, Value like) {
      Value res = stablehlo::IotaOp::create(rewriter, loc, ty, iotaDim);
      copySharding(like, res);
      res = finish(res);
      if (offset == 0)
        return res;
      res = stablehlo::SubtractOp::create(rewriter, loc, res,
                                          splat(loc, ty, offset, like));
      copySharding(like, res);
      return finish(res);
    }

    Value widenImpl(Value v, int64_t dim, int64_t lo, int64_t hi) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || !ty.hasStaticShape())
        return nullptr;
      if (ty.getDimSize(dim) + lo + hi <= 0)
        return nullptr;
      Operation *op = v.getDefiningOp();
      if (!op)
        return nullptr;
      auto loc = op->getLoc();
      auto newTy = widenedType(ty, dim, lo, hi);
      // A non-view, non-constant value is widened once per extent: another
      // window of that extent is a shift of the first one, the entries outside
      // the window being unread. Computing the value on the other window as
      // well would clone it, and what it is computed from, once per offset.
      int64_t extent = newTy.getDimSize(dim);
      auto extentKey = std::make_tuple(v, dim, extent);
      if (auto it = wideByExtent.find(extentKey); it != wideByExtent.end()) {
        auto [baseLo, baseWide] = it->second;
        int64_t devices = 1;
        if (auto vs = getEffectiveSharding(v))
          devices = getNumDevicesAlongDimension(vs, dim, anchor);
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfterValue(baseWide);
        // A value that is not sharded along `dim` has no halo to exchange, and
        // `rotate_spmd` would leave its rotation as it is: a pad shifts it.
        if (devices <= 1)
          return padDim(loc, baseWide, dim, lo - baseLo, baseLo - lo);
        Value res = enzymexla::RotateOp::create(
            rewriter, loc, baseWide,
            static_cast<int32_t>(((baseLo - lo) % extent + extent) % extent),
            static_cast<int32_t>(dim));
        copySharding(baseWide, res);
        return finish(res);
      }
      // The wide value goes right after the narrow one, so that it is
      // available wherever the narrow one was.
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(op);

      // A slice whose window leaves its operand on one side only asks for the
      // operand on a shifted window rather than on a wider one.
      const bool shifted = lo < 0 || hi < 0;
      bool cacheByExtent = false;
      Value res;
      if (isa<stablehlo::ConstantOp, sdy::ConstantOp>(op)) {
        auto attr = cast<ElementsAttr>(op->getAttr("value"));
        if (auto splat = dyn_cast<SplatElementsAttr>(attr)) {
          auto newAttr =
              SplatElementsAttr::get(newTy, splat.getSplatValue<Attribute>());
          if (isa<sdy::ConstantOp>(op))
            res = sdy::ConstantOp::create(rewriter, loc, newAttr);
          else
            res = stablehlo::ConstantOp::create(rewriter, loc, newAttr);
          copySharding(v, res);
          res = finish(res);
        } else {
          // Drop the rows that leave the window, and pad zeros into the rows
          // that are never read; both fold on a constant.
          int64_t size = ty.getDimSize(dim);
          if (-lo >= size || -hi >= size)
            return nullptr;
          Value cur = v;
          if (lo < 0 || hi < 0) {
            SmallVector<int64_t> starts(ty.getRank(), 0), limits(ty.getShape()),
                strides(ty.getRank(), 1);
            starts[dim] = std::max<int64_t>(0, -lo);
            limits[dim] = size - std::max<int64_t>(0, -hi);
            cur = stablehlo::SliceOp::create(rewriter, loc, cur, starts, limits,
                                             strides);
            copySharding(v, cur);
            cur = finish(cur);
          }
          if (lo > 0 || hi > 0) {
            SmallVector<int64_t> low(ty.getRank(), 0), high(ty.getRank(), 0),
                interior(ty.getRank(), 0);
            low[dim] = std::max<int64_t>(0, lo);
            high[dim] = std::max<int64_t>(0, hi);
            auto zero = track(stablehlo::ConstantOp::create(
                rewriter, loc,
                cast<ElementsAttr>(makeAttr(
                    RankedTensorType::get({}, ty.getElementType()), 0))));
            cur = stablehlo::PadOp::create(rewriter, loc, cur, zero, low, high,
                                           interior);
            copySharding(v, cur);
            cur = finish(cur);
          }
          res = cur;
        }
      } else if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
        res = widenSlice(op, slice.getOperand(), dim,
                         llvm::to_vector(slice.getStartIndices()),
                         llvm::to_vector(slice.getLimitIndices()),
                         slice.getStrides(), lo, hi);
      } else if (auto rot = dyn_cast<enzymexla::RotateOp>(op)) {
        if (rot.getDimension() != dim) {
          // Along another dimension: the same rotation of the widened operand,
          // as for its lowered form (`_SPMDInternalOp_MultiRotate`) below.
          if (shifted)
            return nullptr;
          Value x = widen(rot.getOperand(), dim, lo, hi);
          if (!x)
            return nullptr;
          res = enzymexla::RotateOp::create(rewriter, loc, x, rot.getAmount(),
                                            rot.getDimension());
          copySharding(v, res);
          res = finish(res);
          cacheByExtent = true;
        } else {
          // A pure shift on a same-dimension rotation cancels when it undoes
          // the rotation, or composes into a single rotation of the underlying
          // operand so downstream ops do not get rotated separately.
          if (lo + hi != 0)
            return nullptr;
          int64_t m = ty.getDimSize(dim);
          int64_t origNorm = ((rot.getAmount() % m) + m) % m;
          int64_t origSigned = (origNorm <= m / 2) ? origNorm : (origNorm - m);
          int64_t newAmt = ((rot.getAmount() - lo) % m + m) % m;
          res = composeRotate(op, rot.getOperand(), v, dim, newAmt,
                              origSigned > 0, origSigned < 0, loc);
          if (!res)
            return nullptr;
        }
      } else if (auto ms = dyn_cast<enzymexla::MultiSliceOp>(op)) {
        // Result i is the slice shifted by i along the multislice dimension.
        int64_t shift = cast<OpResult>(v).getResultNumber();
        SmallVector<int64_t> starts(ms.getStartIndices()),
            limits(ms.getLimitIndices());
        starts[ms.getDimension()] += shift;
        limits[ms.getDimension()] += shift;
        res = widenSlice(op, ms.getOperand(), dim, starts, limits,
                         ms.getStrides(), lo, hi);
      } else if (auto cc = dyn_cast<stablehlo::CustomCallOp>(op);
                 cc && cc.getNumOperands() == 1) {
        SpmdInternalOpKind spmdKind = classifySpmdInternalOp(cc);
        if (spmdKind != SpmdInternalOpKind::MultiSlice &&
            spmdKind != SpmdInternalOpKind::MultiRotate &&
            spmdKind != SpmdInternalOpKind::Wrap)
          return nullptr;
        // The lowered forms of a multislice, multirotate or wrap.
        auto cfg = cc->getAttrOfType<StringAttr>("backend_config");
        if (!cfg)
          return nullptr;
        auto ccDim = parseMultiSliceConfigInt(cfg.getValue(), "dimension");
        if (!ccDim)
          return nullptr;
        int64_t idx = cast<OpResult>(v).getResultNumber();
        if (*ccDim == dim) {
          switch (spmdKind) {
          case SpmdInternalOpKind::MultiSlice: {
            // Result i is the slice shifted by i along the multislice
            // dimension.
            auto starts =
                parseMultiSliceConfigList(cfg.getValue(), "start_indices");
            auto limits =
                parseMultiSliceConfigList(cfg.getValue(), "limit_indices");
            auto strides = parseMultiSliceConfigList(cfg.getValue(), "strides");
            if (!starts || !limits || !strides || *ccDim < 0 ||
                *ccDim >= ty.getRank() ||
                (int64_t)starts->size() != ty.getRank() ||
                (int64_t)limits->size() != ty.getRank() ||
                (int64_t)strides->size() != ty.getRank())
              return nullptr;
            (*starts)[*ccDim] += idx;
            (*limits)[*ccDim] += idx;
            res = widenSlice(op, cc.getOperand(0), dim, *starts, *limits,
                             *strides, lo, hi);
            break;
          }
          case SpmdInternalOpKind::MultiRotate: {
            // Reuse an existing result of a same-dimension MultiRotate when the
            // shift lands within its already-computed [-right_amount,
            // left_amount] range, or compose into a single rotation of its
            // operand that reuseMultiRotateCallsInBlock can extend it with.
            if (lo + hi != 0)
              return nullptr;
            auto leftAmt =
                parseMultiSliceConfigInt(cfg.getValue(), "left_amount");
            auto rightAmt =
                parseMultiSliceConfigInt(cfg.getValue(), "right_amount");
            if (!leftAmt || !rightAmt || *leftAmt < 0 || *rightAmt < 0 ||
                *leftAmt + *rightAmt + 1 != (int64_t)cc.getNumResults())
              return nullptr;
            int64_t m = ty.getDimSize(dim);
            int64_t origShift = *leftAmt - idx;
            int64_t newAmt = (((origShift - lo) % m) + m) % m;
            int64_t signedShift = (newAmt <= m / 2) ? newAmt : (newAmt - m);
            if (signedShift >= -*rightAmt && signedShift <= *leftAmt) {
              res = cc.getResult(*leftAmt - signedShift);
              break;
            }
            res = composeRotate(op, cc.getOperand(0), v, dim, newAmt,
                                *leftAmt > 0, *rightAmt > 0, loc);
            if (!res)
              return nullptr;
            break;
          }
          case SpmdInternalOpKind::Wrap:
          default:
            // A wrap along the widened dimension itself.
            return nullptr;
          }
        } else {
          // Along another dimension: the same call on the widened operand.
          // Every result widens with it; a multislice's window grows along
          // the widened dimension by what was added.
          if (shifted)
            return nullptr;
          Value x = widen(cc.getOperand(0), dim, lo, hi);
          if (!x)
            return nullptr;
          std::string newCfg = cfg.getValue().str();
          if (spmdKind == SpmdInternalOpKind::MultiSlice) {
            auto limits =
                parseMultiSliceConfigList(cfg.getValue(), "limit_indices");
            if (!limits || dim >= (int64_t)limits->size())
              return nullptr;
            (*limits)[dim] += lo + hi;
            size_t pos = newCfg.find("limit_indices=[");
            size_t end = newCfg.find(']', pos);
            if (pos == std::string::npos || end == std::string::npos)
              return nullptr;
            std::string list;
            for (auto [i, l] : llvm::enumerate(*limits))
              list += (i ? ", " : "") + std::to_string(l);
            newCfg.replace(pos + strlen("limit_indices=["),
                           end - pos - strlen("limit_indices=["), list);
          }
          SmallVector<Type> resTys;
          for (Value r : cc.getResults())
            resTys.push_back(
                widenedType(cast<RankedTensorType>(r.getType()), dim, lo, hi));
          OperationState state(loc, cc->getName());
          state.addOperands(x);
          state.addTypes(resTys);
          for (NamedAttribute attr : cc->getAttrs())
            if (attr.getName() == "backend_config")
              state.addAttribute(attr.getName(),
                                 rewriter.getStringAttr(newCfg));
            else
              state.addAttribute(attr.getName(), attr.getValue());
          Operation *ncc = rewriter.create(state);
          if (Operation *existing = findExisting(ncc)) {
            rewriter.eraseOp(ncc);
            ncc = existing;
          } else {
            track(ncc->getResult(0));
          }
          // The other results are widened by the same call.
          for (auto [j, r] : llvm::enumerate(cc.getResults()))
            if ((int64_t)j != idx)
              aliases[std::make_tuple(r, dim, lo, hi)] = ncc->getResult(j);
          res = ncc->getResult(idx);
          cacheByExtent = true;
        }
      } else if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
        // A pad is not recomputed on a shifted window: the shifted copy would
        // be a new anchor of this pattern, whose own operands are then shifted
        // in turn, and so on up the levels of a stencil. `widenSlice` rotates
        // the pad itself instead.
        if (shifted || !allowPadDus || pad.getInteriorPadding()[dim] != 0)
          return nullptr;
        SmallVector<int64_t> low(pad.getEdgePaddingLow()),
            high(pad.getEdgePaddingHigh());
        low[dim] += lo;
        high[dim] += hi;
        res = stablehlo::PadOp::create(rewriter, loc, pad.getOperand(),
                                       pad.getPaddingValue(), low, high,
                                       pad.getInteriorPadding());
        copySharding(v, res);
        res = finish(res);
        cacheByExtent = true;
      } else if (auto bcast = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
        Value x = bcast.getOperand();
        auto xTy = cast<RankedTensorType>(x.getType());
        int64_t srcDim = -1;
        for (auto [i, d] : llvm::enumerate(bcast.getBroadcastDimensions()))
          if (d == dim)
            srcDim = i;
        if (srcDim >= 0 && xTy.getDimSize(srcDim) != 1) {
          x = widen(x, srcDim, lo, hi);
          if (!x)
            return nullptr;
        }
        res = stablehlo::BroadcastInDimOp::create(
            rewriter, loc, newTy, x, bcast.getBroadcastDimensions());
        copySharding(v, res);
        res = finish(res);
      } else if (auto iota = dyn_cast<stablehlo::IotaOp>(op)) {
        int64_t iotaDim = iota.getIotaDimension();
        res = shiftedIota(loc, newTy, iotaDim, iotaDim == dim ? lo : 0, v);
      } else if (auto reshape = dyn_cast<stablehlo::ReshapeOp>(op)) {
        // A reshape that only inserts or removes unit dimensions: the
        // widened dimension maps to the operand's dimension of the same
        // size, in order among the non-unit dimensions.
        auto inTy = cast<RankedTensorType>(reshape.getOperand().getType());
        int64_t srcDim = -1;
        {
          int64_t j = 0;
          bool ok = true;
          for (int64_t i = 0; i < ty.getRank() && ok; i++) {
            if (ty.getDimSize(i) == 1)
              continue;
            while (j < inTy.getRank() && inTy.getDimSize(j) == 1)
              j++;
            if (j >= inTy.getRank() || inTy.getDimSize(j) != ty.getDimSize(i))
              ok = false;
            else if (i == dim)
              srcDim = j;
            j++;
          }
          for (; j < inTy.getRank() && ok; j++)
            if (inTy.getDimSize(j) != 1)
              ok = false;
          if (!ok || srcDim < 0)
            return nullptr;
        }
        Value x = widen(reshape.getOperand(), srcDim, lo, hi);
        if (!x)
          return nullptr;
        res = stablehlo::ReshapeOp::create(rewriter, loc, newTy, x);
        copySharding(v, res);
        res = finish(res);
      } else if (auto concat = dyn_cast<stablehlo::ConcatenateOp>(op)) {
        bool along = (int64_t)concat.getDimension() == dim;
        if (along && (lo < 0 || hi < 0))
          return nullptr;
        SmallVector<Value> operands;
        if (!along) {
          for (Value operand : concat.getOperands()) {
            Value w = widen(operand, dim, lo, hi);
            if (!w)
              return nullptr;
            operands.push_back(w);
          }
        } else {
          int64_t last = concat.getNumOperands() - 1;
          int64_t maxDimSize = 0;
          for (Value operand : concat.getOperands())
            maxDimSize = std::max(
                maxDimSize,
                cast<RankedTensorType>(operand.getType()).getDimSize(dim));
          auto makeZeroMargin = [&](int64_t width) -> Value {
            SmallVector<int64_t> shape(ty.getShape());
            shape[dim] = width;
            auto marginTy = RankedTensorType::get(shape, ty.getElementType());
            auto zeroAttr =
                dyn_cast_or_null<ElementsAttr>(rewriter.getZeroAttr(marginTy));
            if (!zeroAttr)
              return nullptr;
            Value zero = stablehlo::ConstantOp::create(rewriter, loc, zeroAttr);
            copySharding(v, zero);
            return finish(zero);
          };
          for (auto [i, operand] : llvm::enumerate(concat.getOperands())) {
            int64_t leftMargin = (i == 0) ? lo : 0;
            int64_t rightMargin = ((int64_t)i == last) ? hi : 0;
            if (leftMargin == 0 && rightMargin == 0) {
              operands.push_back(operand);
              continue;
            }
            // Only widen an outer operand when it has the largest extent along
            // the concat dim; pad narrow boundary pieces with zero-margin
            // constants instead to avoid synthesizing padding or shifting inner
            // DUS indices on them.
            if (cast<RankedTensorType>(operand.getType()).getDimSize(dim) ==
                maxDimSize) {
              Value w = widen(operand, dim, leftMargin, rightMargin);
              if (!w)
                return nullptr;
              operands.push_back(w);
              continue;
            }
            if (leftMargin > 0) {
              Value margin = makeZeroMargin(leftMargin);
              if (!margin)
                return nullptr;
              operands.push_back(margin);
            }
            operands.push_back(operand);
            if (rightMargin > 0) {
              Value margin = makeZeroMargin(rightMargin);
              if (!margin)
                return nullptr;
              operands.push_back(margin);
            }
          }
        }
        res = stablehlo::ConcatenateOp::create(rewriter, loc, operands,
                                               concat.getDimension());
        copySharding(v, res);
        res = finish(res);
        cacheByExtent = true;
      } else if (auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op)) {
        // The widened DUS writes the same update at a shifted window; it is
        // then a candidate for this pattern itself. As a pad, it is not
        // recomputed on a shifted window.
        if (shifted || !allowPadDus)
          return nullptr;
        int64_t off;
        if (!getConstantDUSIndex(dus.getStartIndices()[dim], off))
          return nullptr;
        off = std::clamp<int64_t>(
            off, 0,
            ty.getDimSize(dim) - dus.getUpdate().getType().getDimSize(dim));
        if (off + lo < 0 ||
            off + lo + dus.getUpdate().getType().getDimSize(dim) >
                newTy.getDimSize(dim))
          return nullptr;
        Value base = widen(dus.getOperand(), dim, lo, hi);
        if (!base)
          return nullptr;
        SmallVector<Value> starts(dus.getStartIndices());
        auto idxTy = cast<RankedTensorType>(starts[dim].getType());
        starts[dim] = finish(stablehlo::ConstantOp::create(
            rewriter, loc, cast<ElementsAttr>(makeAttr(idxTy, off + lo))));
        res = stablehlo::DynamicUpdateSliceOp::create(rewriter, loc, base,
                                                      dus.getUpdate(), starts);
        copySharding(v, res);
        res = finish(res);
        cacheByExtent = true;
      } else if (APInt offset; matchShiftedIota(v, dim, lo, offset)) {
        // A constant-shifted iota widens to an iota with a single constant
        // shift, instead of gaining one more shift each time it is widened.
        res = shiftedIota(loc, newTy, dim, offset, v);
      } else if (op->getNumResults() == 1 && op->getNumRegions() == 0 &&
                 (op->hasTrait<OpTrait::Elementwise>() ||
                  isa<stablehlo::SelectOp, stablehlo::ClampOp>(op))) {
        SmallVector<Value> operands;
        for (Value operand : op->getOperands()) {
          auto oTy = dyn_cast<RankedTensorType>(operand.getType());
          if (!oTy)
            return nullptr;
          if (oTy.getRank() == 0) {
            operands.push_back(operand);
            continue;
          }
          if (oTy.getShape() != ty.getShape())
            return nullptr;
          Value w = widen(operand, dim, lo, hi);
          if (!w)
            return nullptr;
          operands.push_back(w);
        }
        OperationState state(loc, op->getName());
        state.addOperands(operands);
        state.addTypes(newTy);
        state.addAttributes(op->getAttrs());
        res = finish(rewriter.create(state)->getResult(0));
        cacheByExtent = true;
      } else {
        return nullptr;
      }
      if (res && cacheByExtent && !shifted && !isConstantExpression(v))
        wideByExtent.try_emplace(extentKey, lo, res);
      return res;
    }

    // Whether the users of `v` outside the widened chain can read a slice of
    // `wide`, its widening by `lo` and `hi`, instead: a shifted version does
    // not contain the narrow one.
    static bool containsNarrow(Value v, Value wide, int64_t lo, int64_t hi) {
      return wide && wide != v && lo >= 0 && hi >= 0 && v.getDefiningOp() &&
             !isConstantValue(v);
    }

    // Whether `v` has a user after the anchor, or in another block, that is
    // outside the widened chain: not the anchor, not created, and not one of
    // `narrowOps`.
    bool hasUserAfterAnchor(Value v,
                            const SetVector<Operation *> &narrowOps) const {
      for (Operation *user : v.getUsers())
        if (user != anchor && !createdSet.contains(user) &&
            !narrowOps.contains(user) &&
            (user->getBlock() != anchor->getBlock() ||
             isBeforeInBlock(anchor, user)))
          return true;
      return false;
    }

    // Adds to `cost` what it costs to hand the users of `v` outside the chain
    // the slice of `wide` at offset `lo` along `dim`, as `sinkOtherUses` does.
    //
    // That redirect slice is a read of `wide` where it stays in the program:
    // for a user after the anchor, which has been visited, and for a pad that
    // is not a pending `PadSinkSlicesComm` anchor, which keeps reading it. Any
    // other user before the anchor is taken to be the update of an anchor yet
    // to be sunk (for pending pads, that the later sink succeeds is an
    // assumption).
    //
    // Where XLA's algebraic simplifier runs before the SPMD partitioner (such
    // as GPU and TPU pipelines), it folds unit-strided `slice` users of `v`
    // directly onto `wide`, while positive-padding `pad` users remain on the
    // redirected slice (lowered to a `dynamic-slice` or `copy` on a sharded
    // dim). Because `ResolveWindow` in XLA's `collective_permute_cse.cc` joins
    // halos only through static unit-strided slices of one root, on each side
    // where a pad and a folded slice both move rows and the redirect slice
    // itself does not already pay for an exchange on `wide` from that side,
    // they exchange halos separately (+1 collective). Only `pad` users are
    // tracked here as readers that stay (other communicating readers such as a
    // DUS update or rotation are not modeled), and only the extra collective
    // count is charged (not extra rows) so one additional halo row in an
    // existing exchange does not block a rewrite that saves a collective.
    void addRedirectCost(CommCost &cost, Value v, Value wide, int64_t dim,
                         int64_t lo,
                         const SetVector<Operation *> &narrowOps) const {
      auto vTy = cast<RankedTensorType>(v.getType());
      int64_t vExtent = vTy.getDimSize(dim);
      int64_t wideExtent =
          cast<RankedTensorType>(wide.getType()).getDimSize(dim);
      int64_t devices = 1;
      if (sdy::TensorShardingAttr sharding = getEffectiveSharding(v))
        devices = getNumDevicesAlongDimension(sharding, dim, anchor);
      bool redirectStays = false;
      // What the folded slices of `v` read from `wide`, and what the pads of
      // `v` read from `v`.
      ReadHalo wideSlices, pads;
      for (Operation *user : v.getUsers()) {
        if (user == anchor || createdSet.contains(user) ||
            narrowOps.contains(user))
          continue;
        bool beforeAnchor = user->getBlock() == anchor->getBlock() &&
                            isBeforeInBlock(user, anchor);
        redirectStays |= !beforeAnchor;
        if (auto slice = dyn_cast<stablehlo::SliceOp>(user)) {
          // XLA folds a slice of a slice only if neither has a stride.
          if (!slice.getType().hasStaticShape() ||
              !isUnitStrided(slice.getStrides()))
            continue;
          int64_t extent = slice.getType().getDimSize(dim);
          int64_t start = slice.getStartIndices()[dim];
          wideSlices = maxHalo(wideSlices, readHaloRows(wideExtent, extent,
                                                        lo + start, devices));
        } else if (auto pad = dyn_cast<stablehlo::PadOp>(user)) {
          if (!hasPositivePadding(pad))
            continue;
          // Anchors are visited bottom-up: a pad before `anchor` that
          // `PadSinkSlicesComm` matches is assumed to become a select.
          if (beforeAnchor && isPadSinkSlicesAnchor(pad, maxExtraPercent))
            continue;
          redirectStays = true;
          if (!pad.getType().hasStaticShape() ||
              pad.getInteriorPadding()[dim] != 0)
            continue;
          pads = maxHalo(pads,
                         readHaloRows(vExtent, pad.getType().getDimSize(dim),
                                      -pad.getEdgePaddingLow()[dim], devices));
        }
      }
      if (!redirectStays)
        return;
      addReadCost(cost, anchor, wide, dim, vExtent, lo);
      if (devices <= 1 || vTy.getNumElements() == 0)
        return;
      ReadHalo redirect = readHaloRows(wideExtent, vExtent, lo, devices);
      int64_t collectives = 0;
      if (pads.fromLower > 0 && wideSlices.fromLower > 0 &&
          redirect.fromLower == 0)
        collectives++;
      if (pads.fromHigher > 0 && wideSlices.fromHigher > 0 &&
          redirect.fromHigher == 0)
        collectives++;
      // `sinkOtherUses` leaves the users of a constant expression alone.
      if (collectives == 0 || isConstantExpression(v))
        return;
      cost.collectives += collectives;
    }

    // The narrow slices that `communicatesNoMore` found cheaper to keep for
    // their outside users than to redirect; `sinkOtherUses` leaves them alone.
    DenseSet<Value> unredirected;

    // Whether `a` communicates no more than `b` in collectives and in elements,
    // and less in one of the two.
    static bool isCheaper(CommCost a, CommCost b) {
      return a.collectives <= b.collectives && a.elements <= b.elements &&
             (a.collectives < b.collectives || a.elements < b.elements);
    }

    // Whether the update communicates no more wide than narrow: neither in
    // more collectives nor in more elements. The anchor and the widened ops
    // that the rewrite removes are compared with the ops that widening them
    // created (plus any redirect slices handed by `sinkOtherUses` to users
    // after the anchor); the anchor then writes a slice of the wide update at
    // its own window, which moves no data. The fallbacks of `widenSlice` are
    // judged here, with the rest: a rotation or a pad of a leaf moves data
    // that its slice may not have moved, and pays off or not with what else
    // the update reads.
    //
    // A widened op stays, and what it is computed from with it, if a created
    // op reads it or if it keeps a user outside the chain after the anchor
    // that `sinkOtherUses` cannot give a slice of its wide version. Where
    // `sinkOtherUses` can redirect such a user after the anchor, that slice
    // stays in the program and is charged on the wide side. Users before the
    // anchor are excluded from both checks: anchors are visited bottom-up, so
    // a user before it is, as a rule, the update of an anchor yet to be sunk.
    // A pad is the exception (see `addRedirectCost`). An op that was created
    // counts also where it was widened again along another dimension and is
    // dead by now, which errs on the side of leaving the update alone.
    //
    // A narrow slice of a value that is not itself widened is the one narrow
    // op that can stay for its outside users without computing anything
    // twice. It stays, and its users are not redirected, where the slice
    // communicates less than its redirect would (`isCheaper`); this only
    // lowers the wide side against the narrow one.
    bool communicatesNoMore() {
      SetVector<Operation *> narrowOps;
      for (const auto &[key, wide] : cache) {
        Value v = std::get<0>(key);
        if (Operation *op = v.getDefiningOp(); op && !createdSet.contains(op))
          narrowOps.insert(op);
      }
      // A user that keeps reading a narrow value is handed a slice of the wide
      // version by `sinkOtherUses`. That is counted per widening of the value,
      // along the dimension of that widening: the read that the slice of the
      // widest version makes along a later dimension is not counted, and a
      // value widened at two windows is counted twice.
      DenseSet<Value> redirected;
      DenseMap<Value, CommCost> redirectCosts;
      for (const auto &[key, wide] : cache) {
        auto [v, dim, lo, hi] = key;
        if (!containsNarrow(v, wide, lo, hi))
          continue;
        redirected.insert(v);
        if (getEffectiveSharding(wide))
          addRedirectCost(redirectCosts[v], v, wide, dim, lo, narrowOps);
      }
      unredirected.clear();
      for (Operation *op : narrowOps) {
        auto slice = dyn_cast<stablehlo::SliceOp>(op);
        if (!slice)
          continue;
        Value v = slice.getResult();
        if (!redirected.contains(v) || isConstantExpression(v))
          continue;
        if (Operation *srcOp = slice.getOperand().getDefiningOp();
            srcOp && narrowOps.contains(srcOp))
          continue;
        CommCost sliceCost;
        addCommCost(sliceCost, slice);
        if (isCheaper(sliceCost, redirectCosts.lookup(v))) {
          unredirected.insert(v);
          redirected.erase(v);
        }
      }
      // The narrow ops that stay: one that a created op reads, one with a
      // result that keeps a user after the anchor and cannot be redirected (or
      // was kept unredirected), and what such an op is computed from.
      SmallVector<Value> worklist;
      for (Operation *op : created)
        llvm::append_range(worklist, op->getOperands());
      for (Operation *op : narrowOps)
        for (Value result : op->getResults())
          if (!redirected.contains(result) &&
              (unredirected.contains(result) ||
               hasUserAfterAnchor(result, narrowOps)))
            worklist.push_back(result);
      DenseSet<Operation *> kept;
      while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val().getDefiningOp();
        if (op && narrowOps.contains(op) && kept.insert(op).second)
          llvm::append_range(worklist, op->getOperands());
      }

      CommCost narrowCost, wideCost;
      addCommCost(narrowCost, anchor);
      for (Operation *op : narrowOps)
        if (!kept.contains(op))
          addCommCost(narrowCost, op);
      // The rotations that are created are charged as the one call they
      // become (see addCreatedCommCost). The narrow rotations that go stay
      // charged one each, which favours a sink that trades them for the same
      // rotations of a widened value: those count the rows the value gained,
      // so a narrow side charged as one call as well refuses that sink at
      // equal collectives, and on sharded stencils further sinks depend on it.
      addCreatedCommCost(wideCost, created, createdSet, narrowOps, kept, anchor,
                         blockOrder);
      for (Operation *op : narrowOps)
        for (Value result : op->getResults())
          if (redirected.contains(result)) {
            CommCost rc = redirectCosts.lookup(result);
            wideCost.collectives += rc.collectives;
            wideCost.elements += rc.elements;
          }
      return wideCost.collectives <= narrowCost.collectives &&
             wideCost.elements <= narrowCost.elements;
    }

    // Redirects the users of a narrow intermediate outside the widened chain
    // to a slice of its final wide version (chaining across multi-dimensional
    // widenings so intermediate 1D-widened ops die), so that the narrow chain
    // dies and nothing is computed twice. Called once widening has succeeded.
    void sinkOtherUses() {
      DenseSet<Operation *> narrowOps;
      DenseMap<Value, std::tuple<int64_t, int64_t, Value>> nextWide;
      for (auto &[key, wide] : cache) {
        auto [v, dim, lo, hi] = key;
        if (Operation *op = v.getDefiningOp())
          narrowOps.insert(op);
        // `widen` returns `v` when `lo == hi == 0`, so every non-negative entry
        // strictly grows the tensor and cannot form a cycle.
        if (lo >= 0 && hi >= 0)
          nextWide.try_emplace(v, dim, lo, wide);
      }
      auto inChain = [&](Operation *user) {
        return user == anchor || createdSet.contains(user) ||
               narrowOps.contains(user);
      };
      for (auto &[key, wide] : cache) {
        auto [v, dim, lo, hi] = key;
        if (!containsNarrow(v, wide, lo, hi) || unredirected.contains(v))
          continue;
        // A value computed from constants costs its other users nothing where
        // it is; a slice of the wide one would be read across devices.
        if (isConstantExpression(v))
          continue;
        Operation *op = v.getDefiningOp();
        if (llvm::none_of(v.getUsers(), std::not_fn(inChain)))
          continue;
        auto ty = cast<RankedTensorType>(v.getType());
        SmallVector<int64_t> starts(ty.getRank(), 0), limits(ty.getShape()),
            strides(ty.getRank(), 1);
        Value cur = v;
        while (true) {
          auto it = nextWide.find(cur);
          if (it == nextWide.end())
            break;
          auto [stepDim, stepLo, stepWide] = it->second;
          starts[stepDim] += stepLo;
          limits[stepDim] += stepLo;
          cur = stepWide;
        }
        OpBuilder::InsertionGuard guard(rewriter);
        if (Operation *wideOp = cur.getDefiningOp())
          rewriter.setInsertionPointAfter(wideOp);
        else
          rewriter.setInsertionPointToStart(
              cast<BlockArgument>(cur).getOwner());
        Value narrow = stablehlo::SliceOp::create(rewriter, op->getLoc(), cur,
                                                  starts, limits, strides);
        copySharding(v, narrow);
        track(narrow);
        rewriter.replaceUsesWithIf(v, narrow, [&](OpOperand &use) {
          return !inChain(use.getOwner());
        });
      }
    }

    // Erases dead intermediates created by earlier dimensions of a multi-dim
    // widening before `dedupe` runs so they do not linger or get matched as
    // duplicates.
    void eraseDeadCreated() {
      for (Operation *op : llvm::reverse(created)) {
        if (op->use_empty()) {
          createdSet.erase(op);
          rewriter.eraseOp(op);
        }
      }
    }
  };

  // A constant (sdy or stablehlo): nothing feeding it to sink.
  static bool isConstantValue(Value v) {
    Operation *op = v.getDefiningOp();
    return op && isa<stablehlo::ConstantOp, sdy::ConstantOp>(op);
  }

  // The sharded dimensions `update` is narrower in than `ty`: only there
  // does the window's position cost communication. Narrow unsharded
  // dimensions stay narrow.
  static bool narrowShardedDims(Operation *anchor, RankedTensorType ty,
                                RankedTensorType updTy,
                                sdy::TensorShardingAttr sharding,
                                int maxExtraPercent,
                                SmallVectorImpl<int64_t> &dims) {
    int64_t wideSize = 1, narrowSize = 1;
    for (int64_t d = 0; d < ty.getRank(); d++) {
      if (updTy.getDimSize(d) == ty.getDimSize(d) ||
          getNumDevicesAlongDimension(sharding, d, anchor) <= 1)
        continue;
      dims.push_back(d);
      wideSize *= ty.getDimSize(d);
      narrowSize *= updTy.getDimSize(d);
    }
    if (dims.empty())
      return false;
    return (wideSize - narrowSize) * 100 <=
           (int64_t)maxExtraPercent * narrowSize;
  }

  // Matches a `stablehlo.pad` that `PadSinkSlicesComm` is statically eligible
  // to rewrite (before attempting `sinkUpdate`), populating `sharding`,
  // `splat`, `operandSplat`, and `dims`.
  static bool matchPadSinkSlicesAnchor(stablehlo::PadOp pad,
                                       int maxExtraPercent,
                                       sdy::TensorShardingAttr &sharding,
                                       SplatElementsAttr &splat,
                                       SplatElementsAttr &operandSplat,
                                       SmallVectorImpl<int64_t> &dims) {
    if (pad->getParentOfType<sdy::ManualComputationOp>())
      return false;
    sharding = mlir::sdy::getSharding(pad);
    if (!sharding)
      return false;
    splat = matchSplatEdgePad(pad);
    if (!splat)
      return false;
    auto ty = pad.getType();
    auto updTy = pad.getOperand().getType();
    if (!ty.hasStaticShape() || !updTy.hasStaticShape())
      return false;
    // A wider splat is no more work than a narrow one: the bound on the extra
    // work is for an operand that has to be computed.
    operandSplat = getSplatConstant(pad.getOperand());
    dims.clear();
    bool withinBound =
        narrowShardedDims(pad, ty, updTy, sharding, maxExtraPercent, dims);
    if (dims.empty() || (!withinBound && !operandSplat))
      return false;
    if (!operandSplat) {
      // A pad of any other constant has nothing to sink, and neither has a pad
      // of a slice of one. The widener widens a non-splat constant by padding
      // it, and shifts one by slicing and padding it: sinking either would
      // build this pad again, forever.
      Value operand = pad.getOperand();
      while (auto operandSlice = operand.getDefiningOp<stablehlo::SliceOp>())
        operand = operandSlice.getOperand();
      if (isConstantValue(operand))
        return false;
    }
    return true;
  }

  static bool isPadSinkSlicesAnchor(stablehlo::PadOp pad, int maxExtraPercent) {
    sdy::TensorShardingAttr sharding;
    SplatElementsAttr splat, operandSplat;
    SmallVector<int64_t> dims;
    return matchPadSinkSlicesAnchor(pad, maxExtraPercent, sharding, splat,
                                    operandSplat, dims);
  }

  // Widens `update`, written at `starts` into a value of type `ty` by
  // `anchor`, along `dims`, and returns the slice of the wide value at the
  // window; null when the update cannot be widened, or would communicate
  // more wide than narrow.
  static Value sinkUpdate(Operation *anchor, Value update, RankedTensorType ty,
                          ArrayRef<int64_t> starts, ArrayRef<int64_t> dims,
                          PatternRewriter &rewriter,
                          OptimizeCommBlockOrder *blockOrder,
                          int maxExtraPercent) {
    auto updTy = cast<RankedTensorType>(update.getType());
    Widener widener(rewriter, anchor, blockOrder, maxExtraPercent);
    Value wide = update;
    for (int64_t d : dims) {
      wide = widener.widen(wide, d, starts[d],
                           ty.getDimSize(d) - starts[d] - updTy.getDimSize(d));
      if (!wide)
        break;
    }
    if (!wide || !widener.communicatesNoMore()) {
      widener.rollback();
      return nullptr;
    }
    SmallVector<int64_t> sliceStarts(ty.getRank(), 0), limits(updTy.getShape()),
        strides(ty.getRank(), 1);
    for (int64_t d : dims) {
      sliceStarts[d] = starts[d];
      limits[d] += starts[d];
    }
    Value res = stablehlo::SliceOp::create(rewriter, anchor->getLoc(), wide,
                                           sliceStarts, limits, strides);
    Widener::copySharding(update, res);

    widener.sinkOtherUses();
    widener.eraseDeadCreated();
    widener.dedupe();
    return res;
  }

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {
    if (dus->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto sharding = mlir::sdy::getSharding(dus);
    if (!sharding)
      return failure();
    auto ty = dus.getType();
    auto updTy = dus.getUpdate().getType();
    SmallVector<int64_t> starts;
    if (!getDUSWindow(dus, starts))
      return failure();
    SmallVector<int64_t> dims;
    if (!narrowShardedDims(dus, ty, updTy, sharding, maxExtraPercent, dims) ||
        isSliceAtDUSWindow(dus, starts, dims) ||
        isConstantValue(dus.getUpdate()))
      return failure();
    Value update = sinkUpdate(dus, dus.getUpdate(), ty, starts, dims, rewriter,
                              blockOrder, maxExtraPercent);
    if (!update)
      return failure();
    rewriter.modifyOpInPlace(dus,
                             [&] { dus.getUpdateMutable().assign(update); });
    return success();
  }
};

// Whether what `pad` adds along dimension `d` is never read: `pad` is the base
// of a chain of `dynamic_update_slice` ops, each the only user of the one
// before, whose updates write every entry along `d` outside the operand's
// window. Only an update that spans every other dimension counts.
static bool isPadMarginOverwritten(stablehlo::PadOp pad, int64_t d) {
  auto ty = pad.getType();
  int64_t low = pad.getEdgePaddingLow()[d];
  llvm::BitVector written(ty.getDimSize(d));
  written.set(low, low + pad.getOperand().getType().getDimSize(d));
  for (Value cur = pad.getResult(); cur.hasOneUse();) {
    OpOperand &use = *cur.use_begin();
    auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(use.getOwner());
    SmallVector<int64_t> starts;
    if (!dus || use.getOperandNumber() != 0 || !getDUSWindow(dus, starts))
      return false;
    auto updTy = dus.getUpdate().getType();
    bool spansOthers = true;
    for (int64_t k = 0; k < ty.getRank(); k++)
      if (k != d && updTy.getDimSize(k) != ty.getDimSize(k))
        spansOthers = false;
    if (spansOthers)
      written.set(starts[d], starts[d] + updTy.getDimSize(d));
    if (written.all())
      return true;
    cur = dus.getResult();
  }
  return false;
}

// The same for a pad with a splat padding value: `pad(u, c, low, high)` is
// `dus(broadcast(c), u, low)`, which is how the main pipeline's
// `select_pad_to_dus` wrote it before a DUS of a constant became a pad. The
// slices feeding `u` move down the same way, and the pad becomes a DUS of a
// slice of the wide value at its own window, which the partitioner handles
// without moving data, written into the broadcast constant.
//
// A splat `u` has nothing feeding it, and is rewritten all the same: the pad
// of a splat is a constant that takes one value inside the window and another
// outside, which every device can build from an iota, but the partitioner
// pads the splat like any other operand and exchanges its halo.
struct PadSinkSlicesComm : public OpRewritePattern<stablehlo::PadOp> {
  using Widener = DUSSinkSlicesComm::Widener;
  int maxExtraPercent;
  OptimizeCommBlockOrder *blockOrder;
  PadSinkSlicesComm(MLIRContext *context, int maxExtraPercent,
                    OptimizeCommBlockOrder *blockOrder,
                    PatternBenefit benefit = 1)
      : OpRewritePattern<stablehlo::PadOp>(context, benefit),
        maxExtraPercent(maxExtraPercent), blockOrder(blockOrder) {}

  LogicalResult matchAndRewrite(stablehlo::PadOp pad,
                                PatternRewriter &rewriter) const override {
    sdy::TensorShardingAttr sharding;
    SplatElementsAttr splat, operandSplat;
    SmallVector<int64_t> dims;
    if (!DUSSinkSlicesComm::matchPadSinkSlicesAnchor(
            pad, maxExtraPercent, sharding, splat, operandSplat, dims))
      return failure();
    auto ty = pad.getType();
    auto updTy = pad.getOperand().getType();
    SmallVector<int64_t> starts(pad.getEdgePaddingLow());
    auto loc = pad.getLoc();
    // The wide value, at the pad's extent along the sharded dimensions and
    // the operand's along the others, and the slice of it that stands for the
    // operand, if one was made.
    Value wide;
    stablehlo::SliceOp slice;
    if (operandSplat) {
      SmallVector<int64_t> wideShape(updTy.getShape());
      for (int64_t d : dims)
        wideShape[d] = ty.getDimSize(d);
      wide = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(SplatElementsAttr::get(
              RankedTensorType::get(wideShape, updTy.getElementType()),
              operandSplat.getSplatValue<Attribute>())));
      sdy::setSharding(wide, sharding);
      wide = blockOrder->deduplicateZeroOperandOp(wide, rewriter);
    } else {
      Value update =
          DUSSinkSlicesComm::sinkUpdate(pad, pad.getOperand(), ty, starts, dims,
                                        rewriter, blockOrder, maxExtraPercent);
      if (!update)
        return failure();
      slice = update.getDefiningOp<stablehlo::SliceOp>();
      wide = slice ? slice.getOperand() : update;
    }
    // The pad becomes a select of the wide value against the padding value
    // inside the window (no data moves for an elementwise op), then a pad
    // along the unsharded dimensions only. The ops built here stand for the
    // pad and take its sharding, whatever the wide value carries. Where what
    // the pad adds along the sharded dimensions is overwritten before anything
    // reads it, there is nothing to select: the wide value stands for the pad
    // as it is, if it has the pad's sharding.
    auto wideTy = cast<RankedTensorType>(wide.getType());
    bool overwritten = getEffectiveSharding(wide) == sharding;
    for (int64_t d : dims)
      overwritten = overwritten && isPadMarginOverwritten(pad, d);
    Value res = wide;
    if (!overwritten) {
      Value mask;
      auto i32Ty =
          RankedTensorType::get(wideTy.getShape(), rewriter.getI32Type());
      for (int64_t d : dims) {
        Value iota = stablehlo::IotaOp::create(rewriter, loc, i32Ty, d);
        sdy::setSharding(iota, sharding);
        iota = blockOrder->deduplicateZeroOperandOp(iota, rewriter);
        Value lo = stablehlo::ConstantOp::create(
            rewriter, loc, cast<ElementsAttr>(makeAttr(i32Ty, starts[d])));
        sdy::setSharding(lo, sharding);
        lo = blockOrder->deduplicateZeroOperandOp(lo, rewriter);
        Value hi = stablehlo::ConstantOp::create(
            rewriter, loc,
            cast<ElementsAttr>(
                makeAttr(i32Ty, starts[d] + updTy.getDimSize(d))));
        sdy::setSharding(hi, sharding);
        hi = blockOrder->deduplicateZeroOperandOp(hi, rewriter);
        Value ge = stablehlo::CompareOp::create(
            rewriter, loc, iota, lo, stablehlo::ComparisonDirection::GE);
        sdy::setSharding(ge, sharding);
        Value lt = stablehlo::CompareOp::create(
            rewriter, loc, iota, hi, stablehlo::ComparisonDirection::LT);
        sdy::setSharding(lt, sharding);
        Value in = stablehlo::AndOp::create(rewriter, loc, ge, lt);
        sdy::setSharding(in, sharding);
        if (mask) {
          mask = stablehlo::AndOp::create(rewriter, loc, mask, in);
          sdy::setSharding(mask, sharding);
        } else {
          mask = in;
        }
      }
      Value fill = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(SplatElementsAttr::get(
              wideTy, splat.getSplatValue<Attribute>())));
      sdy::setSharding(fill, sharding);
      fill = blockOrder->deduplicateZeroOperandOp(fill, rewriter);
      res = stablehlo::SelectOp::create(rewriter, loc, mask, wide, fill);
      sdy::setSharding(res, sharding);
    }
    if (wideTy.getShape() != ty.getShape()) {
      SmallVector<int64_t> low(pad.getEdgePaddingLow()),
          high(pad.getEdgePaddingHigh()), interior(ty.getRank(), 0);
      for (int64_t d : dims)
        low[d] = high[d] = 0;
      res = stablehlo::PadOp::create(rewriter, loc, res, pad.getPaddingValue(),
                                     low, high, interior);
      Widener::copySharding(pad, res);
    }
    if (slice)
      rewriter.eraseOp(slice);
    rewriter.replaceOp(pad, res);
    return success();
  }
};

/// Decomposes a sharded `dynamic_update_slice(base, pad(x, padVal, low, high,
/// 0), starts)` with a single-use `pad` into a fill update for `padVal`
/// followed by an update for `x` at `clamp(starts, 0, base - pad) + low`.
struct DUSOfPadComm : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {
    if (dus->getParentOfType<sdy::ManualComputationOp>())
      return failure();
    auto sharding = mlir::sdy::getSharding(dus);
    if (!sharding)
      return failure();
    auto pad = dus.getUpdate().getDefiningOp<stablehlo::PadOp>();
    if (!pad || !pad->hasOneUse())
      return failure();
    auto baseTy = dyn_cast<RankedTensorType>(dus.getOperand().getType());
    auto padTy = dyn_cast<RankedTensorType>(pad.getType());
    auto srcTy = dyn_cast<RankedTensorType>(pad.getOperand().getType());
    if (!baseTy || !padTy || !srcTy || !baseTy.hasStaticShape() ||
        !padTy.hasStaticShape() || !srcTy.hasStaticShape())
      return failure();

    ArrayRef<int64_t> low = pad.getEdgePaddingLow();
    ArrayRef<int64_t> high = pad.getEdgePaddingHigh();
    if (llvm::any_of(pad.getInteriorPadding(),
                     [](int64_t p) { return p != 0; }) ||
        llvm::any_of(low, [](int64_t p) { return p < 0; }) ||
        llvm::any_of(high, [](int64_t p) { return p < 0; }))
      return failure();

    bool hasAnyPad = false;
    bool hasNarrowShardedDim = false;
    SmallVector<Value> srcStarts(dus.getStartIndices());
    SmallVector<std::optional<APInt>> shiftedStarts(baseTy.getRank());
    for (int64_t d = 0; d < baseTy.getRank(); ++d) {
      if (padTy.getDimSize(d) < baseTy.getDimSize(d) &&
          getNumDevicesAlongDimension(sharding, d, dus) > 1)
        hasNarrowShardedDim = true;
      if (low[d] == 0 && high[d] == 0)
        continue;
      hasAnyPad = true;
      auto idxTy = cast<RankedTensorType>(srcStarts[d].getType());
      auto intTy = dyn_cast<IntegerType>(idxTy.getElementType());
      if (!intTy)
        return failure();
      DenseIntElementsAttr cst;
      if (auto sdyConst = srcStarts[d].getDefiningOp<sdy::ConstantOp>())
        cst = dyn_cast<DenseIntElementsAttr>(sdyConst.getValue());
      else
        matchPattern(srcStarts[d], m_Constant(&cst));
      if (!cst)
        return failure();
      int64_t maxStart = baseTy.getDimSize(d) - padTy.getDimSize(d);
      int64_t clampedStart;
      if (intTy.isUnsigned()) {
        uint64_t uval = (*cst.begin()).getZExtValue();
        clampedStart = static_cast<int64_t>(
            std::min<uint64_t>(uval, static_cast<uint64_t>(maxStart)));
      } else {
        clampedStart =
            std::clamp<int64_t>((*cst.begin()).getSExtValue(), 0, maxStart);
      }
      int64_t newStart = clampedStart + low[d];
      unsigned bitWidth = intTy.getWidth();
      if (intTy.isUnsigned()) {
        if (!llvm::isUIntN(bitWidth, static_cast<uint64_t>(newStart)))
          return failure();
      } else if (!llvm::isIntN(bitWidth, newStart)) {
        return failure();
      }
      shiftedStarts[d] = APInt(bitWidth, static_cast<uint64_t>(newStart),
                               /*isSigned=*/!intTy.isUnsigned());
    }
    if (!hasAnyPad || !hasNarrowShardedDim)
      return failure();

    Location loc = dus.getLoc();
    Value fill;
    SplatElementsAttr padSplat;
    if (auto sdyConst = pad.getPaddingValue().getDefiningOp<sdy::ConstantOp>())
      padSplat = dyn_cast<SplatElementsAttr>(sdyConst.getValue());
    else
      matchPattern(pad.getPaddingValue(), m_Constant(&padSplat));
    if (padSplat) {
      fill = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(SplatElementsAttr::get(
              padTy, padSplat.getSplatValue<Attribute>())));
    } else {
      fill = stablehlo::BroadcastInDimOp::create(
          rewriter, loc, padTy, pad.getPaddingValue(),
          rewriter.getDenseI64ArrayAttr({}));
    }
    if (auto padSharding = sdy::getSharding(pad))
      sdy::setSharding(fill, padSharding);

    Value filled = stablehlo::DynamicUpdateSliceOp::create(
        rewriter, loc, dus.getOperand(), fill, dus.getStartIndices());
    sdy::setSharding(filled, sharding);

    if (llvm::any_of(srcTy.getShape(), [](int64_t dim) { return dim == 0; })) {
      rewriter.replaceOp(dus, filled);
      return success();
    }

    for (int64_t d = 0; d < baseTy.getRank(); ++d) {
      if (!shiftedStarts[d])
        continue;
      auto idxTy = cast<RankedTensorType>(srcStarts[d].getType());
      auto intTy = cast<IntegerType>(idxTy.getElementType());
      srcStarts[d] = stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(
              idxTy, rewriter.getIntegerAttr(intTy, *shiftedStarts[d])));
    }

    auto res = rewriter.replaceOpWithNewOp<stablehlo::DynamicUpdateSliceOp>(
        dus, filled, pad.getOperand(), srcStarts);
    sdy::setSharding(res, sharding);
    return success();
  }
};

// A `_SPMDInternalOp_MultiRotate` call: result `left - s` is the operand
// rotated by `s` rows along `dim`, for every `-right <= s <= left`.
struct MultiRotateCall {
  stablehlo::CustomCallOp op;
  int64_t dim = 0;
  int64_t left = 0;
  int64_t right = 0;
  int64_t bufferize = 0;
  sdy::TensorShardingAttr sharding;
  // Where the operand starts in the value it is a window of, and the rows by
  // which it is rotated along `dim` against that window (see
  // multiRotateWindowRoot).
  SmallVector<int64_t> starts;
  int64_t shift = 0;
};

static bool matchMultiRotateCall(stablehlo::CustomCallOp op,
                                 MultiRotateCall &call) {
  if (classifySpmdInternalOp(op) != SpmdInternalOpKind::MultiRotate ||
      op.getNumOperands() != 1)
    return false;
  auto ty = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  auto config = op->getAttrOfType<StringAttr>("backend_config");
  if (!ty || !ty.hasStaticShape() || !config)
    return false;
  for (Type resultTy : op->getResultTypes())
    if (resultTy != ty)
      return false;
  auto dim = parseMultiSliceConfigInt(config.getValue(), "dimension");
  auto left = parseMultiSliceConfigInt(config.getValue(), "left_amount");
  auto right = parseMultiSliceConfigInt(config.getValue(), "right_amount");
  auto bufferize = parseMultiSliceConfigInt(config.getValue(), "bufferize");
  if (!dim || !left || !right || !bufferize || *dim < 0 ||
      *dim >= ty.getRank() || ty.getDimSize(*dim) <= 0 || *left < 0 ||
      *right < 0 || *left + *right + 1 != (int64_t)op.getNumResults())
    return false;
  call.op = op;
  call.dim = *dim;
  call.left = *left;
  call.right = *right;
  call.bufferize = *bufferize;
  return true;
}

// Looks through unit-stride slices and through MultiRotate calls: `v` is the
// window of the returned value that starts at `starts`, rotated by `shift`
// rows along `dim`. A call is looked through from its neutral result, which
// is its operand, and from another result if it rotates along `dim` what `v`
// has the extent of: a rotation of a window along `dim` wraps around at other
// rows.
static Value multiRotateWindowRoot(Value v, int64_t dim,
                                   SmallVectorImpl<int64_t> &starts,
                                   int64_t &shift) {
  int64_t extent = cast<RankedTensorType>(v.getType()).getDimSize(dim);
  starts.assign(cast<RankedTensorType>(v.getType()).getRank(), 0);
  shift = 0;
  while (Operation *def = v.getDefiningOp()) {
    MultiRotateCall call;
    if (auto slice = dyn_cast<stablehlo::SliceOp>(def)) {
      for (int64_t stride : slice.getStrides())
        if (stride != 1)
          return v;
      for (size_t d = 0; d < starts.size(); d++)
        starts[d] += slice.getStartIndices()[d];
      v = slice.getOperand();
    } else if (auto op = dyn_cast<stablehlo::CustomCallOp>(def);
               op && matchMultiRotateCall(op, call)) {
      int64_t amount = call.left - cast<OpResult>(v).getResultNumber();
      if (amount != 0 &&
          (call.dim != dim ||
           cast<RankedTensorType>(v.getType()).getDimSize(dim) != extent))
        break;
      shift += amount;
      v = op.getOperand(0);
    } else {
      break;
    }
  }
  return v;
}

// Does a user of `v` read across devices, by the cost model of addCommCost?
static bool hasCommunicatingUser(Value v) {
  for (Operation *user : v.getUsers()) {
    CommCost cost;
    addCommCost(cost, user);
    if (cost.collectives > 0)
      return true;
  }
  return false;
}

// The rows by which result `i` of `narrow` rotates the operand of `wide`,
// where the two are calls on one window of a value along `dim`: the fewest
// rows that give that rotation. When `extent` is even, a half-turn is equal in
// either direction; pick the side `wide` already reaches further on.
static int64_t rotationRead(const MultiRotateCall &narrow,
                            const MultiRotateCall &wide, int64_t i) {
  int64_t extent = cast<RankedTensorType>(wide.op->getOperand(0).getType())
                       .getDimSize(wide.dim);
  int64_t shift = narrow.shift - wide.shift + narrow.left - i;
  shift = ((shift % extent) + extent) % extent;
  if (shift > extent / 2 ||
      (extent % 2 == 0 && shift == extent / 2 && wide.right > wide.left))
    shift -= extent;
  return shift;
}

// Can the results `narrow` is used for be read from `wide`, a call on a
// window of the same value (see multiRotateWindowRoot), without moving more
// data? The window of `wide` has to be that of `narrow` along the rotated
// dimension, as a rotation wraps around at the ends of its operand, and to
// contain it along the others, where each device has to hold the rows of
// `wide` that the slice of them reads. Sets `offsets` to where the operand of
// `narrow` starts in that of `wide`, `shifts` to the rotation of `wide`'s
// operand for each result of `narrow`, and `left` and `right` to the widest
// rotations of the operand of `wide` that are read, which `wide` has to
// compute.
//
// A slice along a sharded dimension is local then, but it hides what it
// slices from XLA: the partitioner emits a copy or a dynamic-slice for it,
// and XLA's CollectivePermuteCSE joins the halos of readers only where it can
// trace them to one value through static slices. The users of different
// results of `narrow` are such readers, of its operand with the halo. So at
// most one result with a user that communicates may go behind such a slice.
static bool canReuseMultiRotate(const MultiRotateCall &narrow,
                                const MultiRotateCall &wide,
                                SmallVectorImpl<int64_t> &offsets,
                                SmallVectorImpl<int64_t> &shifts, int64_t &left,
                                int64_t &right) {
  if (narrow.dim != wide.dim || narrow.bufferize != wide.bufferize ||
      narrow.sharding != wide.sharding)
    return false;
  auto ty = cast<RankedTensorType>(narrow.op->getOperand(0).getType());
  auto wideTy = cast<RankedTensorType>(wide.op->getOperand(0).getType());
  bool slicesSharded = false;
  offsets.clear();
  for (int64_t d = 0; d < ty.getRank(); d++) {
    int64_t offset = narrow.starts[d] - wide.starts[d];
    int64_t extent = ty.getDimSize(d), wideExtent = wideTy.getDimSize(d);
    offsets.push_back(offset);
    if (offset == 0 && extent == wideExtent)
      continue;
    if (d == wide.dim || offset < 0 || offset + extent > wideExtent)
      return false;
    int64_t devices = getNumDevicesAlongDimension(wide.sharding, d, wide.op);
    if (rowsMovedByRead(wideExtent, extent, offset, devices) != 0)
      return false;
    slicesSharded |= devices > 1;
  }
  int64_t communicating = 0;
  left = right = 0;
  shifts.assign(narrow.op->getNumResults(), 0);
  for (int64_t i = 0; i < (int64_t)narrow.op->getNumResults(); i++) {
    Value result = narrow.op->getResult(i);
    if (result.use_empty())
      continue;
    int64_t shift = rotationRead(narrow, wide, i);
    shifts[i] = shift;
    left = std::max(left, shift);
    right = std::max(right, -shift);
    if (slicesSharded && hasCommunicatingUser(result))
      communicating++;
  }
  return communicating < 2;
}

// Can `wide` be extended to compute rotations up to `left` and `right` in
// order to subsume `narrow`? Only calls on the same window are extended (a
// narrower window moves fewer elements per row), without moving more rows or
// adding a halo exchange, and within XLA's per-shard halo limit.
static bool canExtendMultiRotate(const MultiRotateCall &narrow,
                                 const MultiRotateCall &wide, int64_t left,
                                 int64_t right) {
  auto wideTy = cast<RankedTensorType>(wide.op->getOperand(0).getType());
  if (narrow.op->getOperand(0).getType() != wideTy)
    return false;
  int64_t newLeft = std::max(left, wide.left);
  int64_t newRight = std::max(right, wide.right);
  if (newLeft + newRight > wide.left + wide.right + narrow.left + narrow.right)
    return false;
  int64_t beforeExchanges = (wide.left > 0) + (wide.right > 0) +
                            (narrow.left > 0) + (narrow.right > 0);
  int64_t afterExchanges = (newLeft > 0) + (newRight > 0);
  if (afterExchanges > beforeExchanges)
    return false;
  int64_t fullSize = wideTy.getDimSize(wide.dim);
  int64_t numDevices =
      getNumDevicesAlongDimension(wide.sharding, wide.dim, wide.op);
  auto bounds = getSpmdHaloShardBounds(fullSize, numDevices);
  return bounds.lastShardSize > 0 && newLeft <= bounds.lastShardSize &&
         newRight <= bounds.lastShardSize;
}

// Erases `call` and the slices that only it read.
static void eraseMultiRotate(MultiRotateCall &call) {
  Value operand = call.op.getOperand(0);
  call.op->erase();
  call.op = stablehlo::CustomCallOp();
  while (auto slice = operand.getDefiningOp<stablehlo::SliceOp>()) {
    if (!slice->use_empty())
      break;
    operand = slice.getOperand();
    slice->erase();
  }
}

// Replaces the results of `narrow` by the same rotations of `wide`, sliced
// at `offsets` where the two operands differ.
static void replaceMultiRotate(MultiRotateCall &narrow,
                               const MultiRotateCall &wide,
                               ArrayRef<int64_t> offsets,
                               ArrayRef<int64_t> shifts) {
  auto ty = cast<RankedTensorType>(narrow.op.getOperand(0).getType());
  bool sliced = ty != wide.op->getOperand(0).getType();
  SmallVector<int64_t> limits, strides(ty.getRank(), 1);
  for (int64_t d = 0; d < ty.getRank(); d++)
    limits.push_back(offsets[d] + ty.getDimSize(d));
  OpBuilder builder(narrow.op);
  for (int64_t i = 0; i < (int64_t)narrow.op.getNumResults(); i++) {
    Value result = narrow.op.getResult(i);
    if (result.use_empty())
      continue;
    Value rotated = wide.op->getResult(wide.left - shifts[i]);
    if (sliced) {
      auto slice = stablehlo::SliceOp::create(
          builder, narrow.op.getLoc(), rotated, offsets, limits, strides);
      sdy::setSharding(slice, narrow.sharding);
      rotated = slice.getResult();
    }
    result.replaceAllUsesWith(rotated);
  }
  eraseMultiRotate(narrow);
}

// Replaces `wide` by a call that also computes the rotations by up to `left`
// rows one way and `right` rows the other.
static void extendMultiRotate(MultiRotateCall &wide, int64_t left,
                              int64_t right) {
  left = std::max(left, wide.left);
  right = std::max(right, wide.right);
  std::string config = "dimension=" + std::to_string(wide.dim) +
                       ",left_amount=" + std::to_string(left) +
                       ",right_amount=" + std::to_string(right) +
                       ",bufferize=" + std::to_string(wide.bufferize);
  OpBuilder builder(wide.op);
  OperationState state(wide.op->getLoc(), wide.op->getName());
  state.addOperands(wide.op->getOperand(0));
  state.addTypes(
      SmallVector<Type>(left + right + 1, wide.op->getOperand(0).getType()));
  for (NamedAttribute attr : wide.op->getAttrs())
    if (attr.getName() == "backend_config")
      state.addAttribute(attr.getName(), builder.getStringAttr(config));
    else
      state.addAttribute(attr.getName(), attr.getValue());
  Operation *extended = builder.create(state);
  SmallVector<sdy::TensorShardingAttr> shardings(left + right + 1,
                                                 wide.sharding);
  sdy::setShardings(extended, sdy::TensorShardingPerValueAttr::get(
                                  extended->getContext(), shardings));
  for (int64_t i = 0; i < (int64_t)wide.op->getNumResults(); i++)
    wide.op->getResult(i).replaceAllUsesWith(
        extended->getResult(left - wide.left + i));
  wide.op->erase();
  wide.op = cast<stablehlo::CustomCallOp>(extended);
  wide.left = left;
  wide.right = right;
}

static bool hasMoreElements(const MultiRotateCall &a,
                            const MultiRotateCall &b) {
  return cast<ShapedType>(a.op->getOperand(0).getType()).getNumElements() >
         cast<ShapedType>(b.op->getOperand(0).getType()).getNumElements();
}

// XLA's partitioner exchanges a halo for every `_SPMDInternalOp_MultiRotate`
// call, whether or not another call rotates the same rows. The patterns of
// this pass create the calls one at a time, so a block ends up with calls on
// a value, on windows of it, and on the results of another call:
//
//   %s = slice %x [0:4, 0:111, 0:112]
//   %a:2 = MultiRotate(%x) {dimension=2, left_amount=0, right_amount=1}
//   %b:2 = MultiRotate(%s) {dimension=2, left_amount=0, right_amount=1}
//   %c:2 = MultiRotate(%a#1) {dimension=2, left_amount=0, right_amount=1}
//
// `%b` rotates rows that `%a` rotates as well, and `%c` rotates `%x` by one
// and by two rows. Where the slice between the two operands moves no data
// (see canReuseMultiRotate), the results of `%b` are read from those of `%a`.
// So are those of `%c`, once `%a` computes the rotation by two rows as well,
// and one halo exchange is left:
//
//   %a:3 = MultiRotate(%x) {dimension=2, left_amount=0, right_amount=2}
//   %b0 = slice %a#0 [0:4, 0:111, 0:112]
//   %b1 = slice %a#1 [0:4, 0:111, 0:112]
static void reuseMultiRotateCallsInBlock(Block *block) {
  // A replaced call leaves the users of its results on another value, which
  // can have calls of its own, so this repeats until no call is replaced.
  bool changed = true;
  while (changed) {
    changed = false;
    // The calls by the value their operand is a window of.
    llvm::MapVector<Value, SmallVector<MultiRotateCall, 2>> callsByRoot;
    for (Operation &op : *block) {
      auto custom = dyn_cast<stablehlo::CustomCallOp>(&op);
      MultiRotateCall call;
      if (!custom || !matchMultiRotateCall(custom, call) ||
          custom->getParentOfType<sdy::ManualComputationOp>())
        continue;
      // The slices that replace results take the sharding of the results,
      // which is that of the operand (see isValidSpmdHaloOperand).
      call.sharding = getEffectiveSharding(custom.getOperand(0));
      auto shardings = sdy::getShardingPerValue(custom);
      if (!call.sharding || !shardings)
        continue;
      bool sameSharding = true;
      for (sdy::TensorShardingAttr sharding : shardings.getShardings())
        sameSharding &= sharding == call.sharding;
      if (!sameSharding)
        continue;
      Value root = multiRotateWindowRoot(custom.getOperand(0), call.dim,
                                         call.starts, call.shift);
      callsByRoot[root].push_back(call);
    }
    for (auto &entry : callsByRoot) {
      SmallVectorImpl<MultiRotateCall> &calls = entry.second;
      // The widest call first: a call reads the widest call that can take
      // it, not one that is replaced in turn.
      llvm::stable_sort(calls, hasMoreElements);
      for (MultiRotateCall &narrow : calls) {
        // The only user of a call can have been a call on its neutral result
        // that is replaced by now.
        if (narrow.op->use_empty()) {
          eraseMultiRotate(narrow);
          changed = true;
          continue;
        }
        for (MultiRotateCall &wide : calls) {
          if (!wide.op || &wide == &narrow)
            continue;
          // `wide` has to come first. It can move up to `narrow` if its
          // operand is defined before that.
          bool moveUp = !wide.op->isBeforeInBlock(narrow.op);
          if (moveUp) {
            Operation *def = wide.op.getOperand(0).getDefiningOp();
            if (def && def->getBlock() == block &&
                !def->isBeforeInBlock(narrow.op))
              continue;
          }
          SmallVector<int64_t> offsets, shifts;
          int64_t left, right;
          if (!canReuseMultiRotate(narrow, wide, offsets, shifts, left, right))
            continue;
          if (left > wide.left || right > wide.right) {
            if (!canExtendMultiRotate(narrow, wide, left, right))
              continue;
            extendMultiRotate(wide, left, right);
          }
          if (moveUp)
            wide.op->moveBefore(narrow.op);
          replaceMultiRotate(narrow, wide, offsets, shifts);
          changed = true;
          break;
        }
      }
    }
  }
}

struct OptimizeCommunicationPass
    : public enzyme::impl::OptimizeCommunicationBase<
          OptimizeCommunicationPass> {
  using Base::Base;

  void runOnOperation() override {
    auto context = getOperation()->getContext();
    OptimizeCommBlockOrder blockOrder;
    RewritePatternSet patterns(context);

    int channel_id = 1;

    getOperation()->walk([&](stablehlo::CollectivePermuteOp perm) {
      if (auto attr = perm.getChannelHandle())
        channel_id = std::max(channel_id, (int)attr->getHandle() + 1);
    });

    if (periodic_concat > 0)
      patterns.add<PeriodicConcatSimplify>(channel_id, context,
                                           PatternBenefit(periodic_concat));

    if (concat_to_pad_comm > 0)
      patterns.add<ConcatToPadCommOptimize>(context,
                                            PatternBenefit(concat_to_pad_comm));

    if (concat_to_dus > 0)
      patterns.add<ConcatToDUSOptimize<false>>(context,
                                               PatternBenefit(concat_to_dus));

    if (concat_to_dus_any > 0)
      patterns.add<ConcatToDUSOptimize<true>>(
          context, PatternBenefit(concat_to_dus_any));

    if (concat_to_rotatepad > 0)
      patterns.add<ConcatToRotatePadOptimize>(
          context, PatternBenefit(concat_to_rotatepad));

    if (concat_two_operands_comm > 0)
      patterns.add<ConcatTwoOperandsCommOptimize>(
          channel_id, context, PatternBenefit(concat_two_operands_comm));

    if (rotate_comm > 0)
      patterns.add<RotateCommOptimize>(channel_id, context,
                                       PatternBenefit(rotate_comm));

    if (rotate_spmd > 0)
      patterns.add<RotateSpmdOptimize>(multi_buffer, context, &blockOrder,
                                       PatternBenefit(rotate_spmd));

    if (multirotate_spmd > 0)
      patterns.add<MultiRotateSpmdOptimize>(context,
                                            PatternBenefit(multirotate_spmd));

    if (multirotate_custom_call > 0)
      patterns.add<MultiRotateCustomCallOptimize>(
          multi_buffer, context, PatternBenefit(multirotate_custom_call));

    if (multislice_custom_call > 0)
      patterns.add<MultiSliceCustomCallOptimize>(
          multi_buffer, context, PatternBenefit(multislice_custom_call));

    if (multipad_custom_call > 0)
      patterns.add<MultiPadCustomCallOptimize>(
          multi_buffer, context, PatternBenefit(multipad_custom_call));

    if (rotate_to_pad_comm > 0)
      patterns.add<RotateToPadCommOptimize>(context,
                                            PatternBenefit(rotate_to_pad_comm));

    if (wrap_custom_call > 0)

      patterns.add<WrapCustomCallOptimize>(context,
                                           PatternBenefit(wrap_custom_call));

    if (wrap_comm > 0)
      patterns.add<WrapCommOptimize>(channel_id, context,
                                     PatternBenefit(wrap_comm));

    if (wrap_to_pad_comm > 0)
      patterns.add<WrapToPadCommOptimize>(context,
                                          PatternBenefit(wrap_to_pad_comm));

    if (wrap_to_rotate > 0)
      patterns.add<WrapToRotateOptimize>(context,
                                         PatternBenefit(wrap_to_rotate));

    if (extend_comm > 0)
      patterns.add<ExtendCommOptimize>(channel_id, context,
                                       PatternBenefit(extend_comm));

    if (extend_to_pad_comm > 0)
      patterns.add<ExtendToPadCommOptimize>(context,
                                            PatternBenefit(extend_to_pad_comm));

    if (extend_to_pad_comm2 > 0)
      patterns.add<ExtendToPadCommOptimize2>(
          context, PatternBenefit(extend_to_pad_comm2));

    if (updatewithoutcorners_to_select > 0)
      patterns.add<UpdateWithoutCornersToSelect>(
          context, PatternBenefit(updatewithoutcorners_to_select));

    if (dus_of_concat_slices > 0)
      patterns.add<DUSOfConcatSlicesOptimize>(
          context, PatternBenefit(dus_of_concat_slices));

    if (dus_to_pad_manual_comp_comm > 0)
      patterns.add<DUSToPadManualCompComm>(
          channel_id, context, PatternBenefit(dus_to_pad_manual_comp_comm));

    if (concat_two_dus_like > 0)
      patterns.add<ConcatTwoDUSLike>(channel_id, context,
                                     PatternBenefit(concat_two_dus_like));

    if (extend_dus_like > 0)
      patterns.add<ExtendDUSLike>(channel_id, context,
                                  PatternBenefit(extend_dus_like));

    if (dus_to_pad_comm > 0)
      patterns.add<DUSToPadComm>(context, PatternBenefit(dus_to_pad_comm));

    if (dus_sink_slices_comm > 0)
      patterns.add<DUSSinkSlicesComm>(
          context, dus_sink_slices_max_extra_percent, &blockOrder,
          PatternBenefit(dus_sink_slices_comm));

    if (dus_sink_slices_comm > 0)
      patterns.add<PadSinkSlicesComm>(
          context, dus_sink_slices_max_extra_percent, &blockOrder,
          PatternBenefit(dus_sink_slices_comm));

    if (dus_of_pad_comm > 0)
      patterns.add<DUSOfPadComm>(context, PatternBenefit(dus_of_pad_comm));

    if (reorder_associative > 0) {
      patterns.add<ReorderAssociativeOp<stablehlo::AddOp>,
                   ReorderAssociativeOp<stablehlo::MulOp>,
                   ReorderAssociativeOp<stablehlo::MinOp>,
                   ReorderAssociativeOp<stablehlo::MaxOp>,
                   ReorderAssociativeOp<stablehlo::AndOp>,
                   ReorderAssociativeOp<stablehlo::OrOp>,
                   ReorderAssociativeOp<stablehlo::XorOp>>(
          context, PatternBenefit(reorder_associative));
    }

    GreedyRewriteConfig config;
    config.enableFolding();
    config.setListener(&blockOrder);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }

    if (multirotate_custom_call > 0 || rotate_spmd > 0)
      getOperation()->walk(reuseMultiRotateCallsInBlock);

    SmallVector<stablehlo::SliceOp> slices;
    getOperation()->walk([&](stablehlo::SliceOp slice) {
      bool needed = false;
      for (auto u : slice.getResult().getUsers()) {
        if (!isa<stablehlo::DynamicUpdateSliceOp>(u))
          continue;
        if (u->getParentOp() == slice->getParentOp())
          continue;
        needed = true;
        break;
      }
      if (needed)
        slices.push_back(slice);
    });
    for (auto slice : slices) {
      DenseMap<Block *, Value> map;
      for (auto &u : llvm::make_early_inc_range(slice.getResult().getUses())) {
        auto blk = u.getOwner()->getBlock();
        if (blk == slice->getBlock())
          continue;
        if (!map.contains(blk)) {
          OpBuilder b(u.getOwner());
          b.setInsertionPointToStart(blk);
          map[blk] = b.clone(*slice)->getResult(0);
        }
        u.assign(map[blk]);
      }
    }
  }
};
