//===- SdyAutoDiffOpInterfaceImpl.cpp - Interface external model ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation and batching op interfaces for the MLIR sdy dialect.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Implementations/SHLOGenericBatchOpInterface.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {

// Prepends `numBatchDims` open dimension shardings to `sharding` when batching
// or vector-differentiating a ranked tensor on a non-single-device mesh.
sdy::TensorShardingAttr getBatchedSharding(sdy::TensorShardingAttr sharding,
                                           Operation *op, int64_t numBatchDims,
                                           Type newType) {
  if (numBatchDims == 0)
    return sharding;
  auto shapedTy = dyn_cast<ShapedType>(newType);
  if (!shapedTy || !shapedTy.hasRank())
    return sharding;
  if (sdy::MeshAttr mesh = sharding.getMesh(op); mesh && mesh.isSingleDevice())
    return sharding;
  if (sharding.getRank() + numBatchDims != shapedTy.getRank())
    return sharding;

  MLIRContext *ctx = sharding.getContext();
  SmallVector<sdy::DimensionShardingAttr> newDimShardings;
  newDimShardings.reserve(sharding.getRank() + numBatchDims);
  auto openDim = sdy::DimensionShardingAttr::get(
      ctx, ArrayRef<sdy::AxisRefAttr>{}, /*is_closed=*/false);
  newDimShardings.append(numBatchDims, openDim);
  llvm::append_range(newDimShardings, sharding.getDimShardings());
  return sdy::TensorShardingAttr::get(
      ctx, sharding.getMeshOrRef(), newDimShardings,
      sharding.getReplicatedAxes(), sharding.getUnreducedAxes(),
      sharding.getReductionOp());
}

Value getShadowOperand(Value operand, Type resTy, Location loc,
                       OpBuilder &builder, MGradientUtils *gutils) {
  if (!gutils->isConstantValue(operand))
    return gutils->invertPointerM(operand, builder);
  Type shadowTy = gutils->getShadowType(resTy);
  return cast<AutoDiffTypeInterface>(shadowTy).createNullValue(builder, loc);
}

struct AutoDiffShardingConstraintFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffShardingConstraintFwd,
                                                sdy::ShardingConstraintOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<sdy::ShardingConstraintOp>(orig);
    gutils->eraseIfUnused(orig);
    if (gutils->isConstantInstruction(orig))
      return success();

    if (gutils->isConstantValue(op.getResult())) {
      // A dangling sharding_constraint constrains its input directly.
      if (op.getResult().use_empty() &&
          !gutils->isConstantValue(op.getInput())) {
        Value shadowIn = gutils->invertPointerM(op.getInput(), builder);
        sdy::TensorShardingAttr shadowSharding =
            getBatchedSharding(op.getSharding(), orig,
                               gutils->width > 1 ? 1 : 0, shadowIn.getType());
        sdy::ShardingConstraintOp::create(builder, op.getLoc(), shadowIn,
                                          shadowSharding);
      }
      return success();
    }

    Value shadowIn = getShadowOperand(op.getInput(), op.getResult().getType(),
                                      op.getLoc(), builder, gutils);
    sdy::TensorShardingAttr shadowSharding = getBatchedSharding(
        op.getSharding(), orig, gutils->width > 1 ? 1 : 0, shadowIn.getType());
    auto shadowOp = sdy::ShardingConstraintOp::create(builder, op.getLoc(),
                                                      shadowIn, shadowSharding);
    gutils->setDiffe(op.getResult(), shadowOp.getResult(), builder);
    return success();
  }
};

struct AutoDiffShardingConstraintRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffShardingConstraintRev, sdy::ShardingConstraintOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<sdy::ShardingConstraintOp>(orig);
    if (gutils->isConstantValue(op.getResult()))
      return success();

    Value inDiffe = gutils->diffe(op.getResult(), builder);
    gutils->zeroDiffe(op.getResult(), builder);
    if (!gutils->isConstantValue(op.getInput())) {
      sdy::TensorShardingAttr shadowSharding = getBatchedSharding(
          op.getSharding(), orig, gutils->width > 1 ? 1 : 0, inDiffe.getType());
      Value outDiffe = sdy::ShardingConstraintOp::create(
          builder, op.getLoc(), inDiffe, shadowSharding);
      gutils->addToDiffe(op.getInput(), outDiffe, builder);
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

struct AutoDiffReshardFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffReshardFwd,
                                                sdy::ReshardOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<sdy::ReshardOp>(orig);
    gutils->eraseIfUnused(orig);
    if (gutils->isConstantInstruction(orig) ||
        gutils->isConstantValue(op.getResult()))
      return success();

    Value shadowIn = getShadowOperand(op.getInput(), op.getResult().getType(),
                                      op.getLoc(), builder, gutils);
    sdy::TensorShardingAttr shadowSharding = getBatchedSharding(
        op.getSharding(), orig, gutils->width > 1 ? 1 : 0, shadowIn.getType());
    auto shadowOp =
        sdy::ReshardOp::create(builder, op.getLoc(), shadowIn, shadowSharding);
    gutils->setDiffe(op.getResult(), shadowOp.getResult(), builder);
    return success();
  }
};

struct AutoDiffReshardRev
    : public ReverseAutoDiffOpInterface::ExternalModel<AutoDiffReshardRev,
                                                       sdy::ReshardOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<sdy::ReshardOp>(orig);
    if (gutils->isConstantValue(op.getResult()))
      return success();

    Value inDiffe = gutils->diffe(op.getResult(), builder);
    gutils->zeroDiffe(op.getResult(), builder);
    if (!gutils->isConstantValue(op.getInput())) {
      Value outDiffe = inDiffe;
      if (sdy::TensorShardingAttr inSharding =
              sdy::getSharding(op.getInput())) {
        sdy::TensorShardingAttr shadowSharding = getBatchedSharding(
            inSharding, orig, gutils->width > 1 ? 1 : 0, inDiffe.getType());
        outDiffe = sdy::ReshardOp::create(builder, op.getLoc(), inDiffe,
                                          shadowSharding);
      }
      gutils->addToDiffe(op.getInput(), outDiffe, builder);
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

struct AutoDiffPropagationBarrierFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffPropagationBarrierFwd,
                                                sdy::PropagationBarrierOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<sdy::PropagationBarrierOp>(orig);
    gutils->eraseIfUnused(orig);
    if (gutils->isConstantInstruction(orig) ||
        gutils->isConstantValue(op.getResult()))
      return success();

    Value shadowIn = getShadowOperand(op.getInput(), op.getResult().getType(),
                                      op.getLoc(), builder, gutils);
    auto shadowOp = sdy::PropagationBarrierOp::create(
        builder, op.getLoc(), shadowIn, op.getAllowedDirection());
    gutils->setDiffe(op.getResult(), shadowOp.getResult(), builder);
    return success();
  }
};

struct AutoDiffPropagationBarrierRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffPropagationBarrierRev, sdy::PropagationBarrierOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<sdy::PropagationBarrierOp>(orig);
    if (gutils->isConstantValue(op.getResult()))
      return success();

    Value inDiffe = gutils->diffe(op.getResult(), builder);
    gutils->zeroDiffe(op.getResult(), builder);
    if (!gutils->isConstantValue(op.getInput())) {
      sdy::PropagationDirection revDir = op.getAllowedDirection();
      switch (revDir) {
      case sdy::PropagationDirection::FORWARD:
        revDir = sdy::PropagationDirection::BACKWARD;
        break;
      case sdy::PropagationDirection::BACKWARD:
        revDir = sdy::PropagationDirection::FORWARD;
        break;
      case sdy::PropagationDirection::NONE:
      case sdy::PropagationDirection::BOTH:
        break;
      }
      Value outDiffe = sdy::PropagationBarrierOp::create(builder, op.getLoc(),
                                                         inDiffe, revDir);
      gutils->addToDiffe(op.getInput(), outDiffe, builder);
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

// Whether every manual axis splits a dimension of a value with this sharding.
// The shards along any other axis are copies or terms of a sum, whose transpose
// is not a permutation.
bool isSplitByManualAxes(sdy::TensorShardingAttr sharding,
                         ArrayRef<sdy::AxisRefAttr> manualAxes) {
  return sharding.getUnreducedAxes().empty() &&
         llvm::all_of(manualAxes, [&](sdy::AxisRefAttr axis) {
           return llvm::any_of(sharding.getDimShardings(),
                               [&](sdy::DimensionShardingAttr dim) {
                                 return llvm::is_contained(dim.getAxes(), axis);
                               });
         });
}

// Returns, for each result of `op`, the collective permute of a block argument
// that computes it, or failure if the results are anything else.
FailureOr<SmallVector<stablehlo::CollectivePermuteOp>>
getShardPermutes(sdy::ManualComputationOp op) {
  for (auto shardings : {op.getInShardings(), op.getOutShardings()})
    for (sdy::TensorShardingAttr sharding : shardings.getShardings())
      if (!isSplitByManualAxes(sharding, op.getManualAxes()))
        return failure();

  SmallVector<stablehlo::CollectivePermuteOp> permutes;
  for (Value returned : op.getBody().front().getTerminator()->getOperands()) {
    auto permute = returned.getDefiningOp<stablehlo::CollectivePermuteOp>();
    if (!permute || !isa<BlockArgument>(permute.getOperand()))
      return failure();
    permutes.push_back(permute);
  }
  return permutes;
}

DenseIntElementsAttr reversedPairs(DenseIntElementsAttr pairs) {
  SmallVector<APInt> values(pairs.getValues<APInt>());
  for (size_t i = 0; i + 1 < values.size(); i += 2)
    std::swap(values[i], values[i + 1]);
  return DenseIntElementsAttr::get(pairs.getType(), values);
}

// The transpose of a permutation of shards is the permutation with every pair
// (source, target) reversed. Shards that are not sent get a zero cotangent.
struct AutoDiffManualComputationRev
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AutoDiffManualComputationRev, sdy::ManualComputationOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<sdy::ManualComputationOp>(orig);
    if (llvm::all_of(op.getResults(), [&](Value result) {
          return gutils->isConstantValue(result);
        }))
      return success();

    if (gutils->width > 1)
      return op.emitError()
             << "reverse mode of manual computations supports only width 1";
    auto resultPermutes = getShardPermutes(op);
    if (failed(resultPermutes))
      return op.emitError()
             << "reverse mode supports only manual computations that are "
                "collective permutes of shards";

    SmallVector<Value> cotangents, operands;
    SmallVector<stablehlo::CollectivePermuteOp> permutes;
    SmallVector<sdy::TensorShardingAttr> inShardings, outShardings;
    for (auto [i, permute] : llvm::enumerate(*resultPermutes)) {
      unsigned argNumber =
          cast<BlockArgument>(permute.getOperand()).getArgNumber();
      Value result = op.getResult(i), operand = op.getTensors()[argNumber];
      if (gutils->isConstantValue(result))
        continue;
      Value cotangent = gutils->diffe(result, builder);
      gutils->zeroDiffe(result, builder);
      if (gutils->isConstantValue(operand))
        continue;
      cotangents.push_back(cotangent);
      operands.push_back(operand);
      permutes.push_back(permute);
      inShardings.push_back(op.getOutShardings().getShardings()[i]);
      outShardings.push_back(op.getInShardings().getShardings()[argNumber]);
    }

    if (cotangents.empty())
      return success();

    MLIRContext *context = op.getContext();
    auto transposed = sdy::ManualComputationOp::create(
        builder, op.getLoc(), ValueRange(operands).getTypes(), cotangents,
        sdy::TensorShardingPerValueAttr::get(context, inShardings),
        sdy::TensorShardingPerValueAttr::get(context, outShardings),
        op.getManualAxes());

    {
      OpBuilder::InsertionGuard guard(builder);
      SmallVector<Type> shards;
      for (stablehlo::CollectivePermuteOp permute : permutes)
        shards.push_back(permute.getType());
      Block *body = builder.createBlock(
          &transposed.getBody(), transposed.getBody().begin(), shards,
          SmallVector<Location>(shards.size(), op.getLoc()));

      SmallVector<Value> returned;
      for (auto [shard, permute] :
           llvm::zip_equal(body->getArguments(), permutes)) {
        IRMapping mapping;
        mapping.map(permute.getOperand(), shard);
        auto reversed = cast<stablehlo::CollectivePermuteOp>(
            builder.clone(*permute, mapping));
        reversed.setSourceTargetPairsAttr(
            reversedPairs(permute.getSourceTargetPairs()));
        returned.push_back(reversed);
      }
      sdy::ReturnOp::create(builder, op.getLoc(), returned);
    }

    for (auto [operand, cotangent] :
         llvm::zip_equal(operands, transposed.getResults()))
      gutils->addToDiffe(operand, cotangent, builder);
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

struct ShardingGroupActivity
    : public ActivityOpInterface::ExternalModel<ShardingGroupActivity,
                                                sdy::ShardingGroupOp> {
  bool isInactive(Operation *op) const { return true; }
  bool isArgInactive(Operation *op, size_t idx) const { return true; }
};

struct AutoDiffShardingGroupFwd
    : public AutoDiffOpInterface::ExternalModel<AutoDiffShardingGroupFwd,
                                                sdy::ShardingGroupOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    return success();
  }
};

template <typename OpTy>
struct SdyUnaryShardingBatchInterface
    : public BatchOpInterface::ExternalModel<
          SdyUnaryShardingBatchInterface<OpTy>, OpTy> {
  LogicalResult createBatch(Operation *src, OpBuilder &builder,
                            IRMapping &mapper,
                            ArrayRef<int64_t> batchSizes) const {
    auto op = cast<OpTy>(src);
    Value newInput = mapper.lookup(op.getInput());
    sdy::TensorShardingAttr newSharding = getBatchedSharding(
        op.getSharding(), src, batchSizes.size(), newInput.getType());
    auto newOp = OpTy::create(builder, op.getLoc(), newInput, newSharding);
    mapper.map(op.getResult(), newOp.getResult());
    return success();
  }
};

struct SdyPropagationBarrierBatchInterface
    : public BatchOpInterface::ExternalModel<
          SdyPropagationBarrierBatchInterface, sdy::PropagationBarrierOp> {
  LogicalResult createBatch(Operation *src, OpBuilder &builder,
                            IRMapping &mapper,
                            ArrayRef<int64_t> batchSizes) const {
    auto op = cast<sdy::PropagationBarrierOp>(src);
    Value newInput = mapper.lookup(op.getInput());
    auto newOp = sdy::PropagationBarrierOp::create(
        builder, op.getLoc(), newInput, op.getAllowedDirection());
    mapper.map(op.getResult(), newOp.getResult());
    return success();
  }
};

struct SdyShardingGroupBatchInterface
    : public BatchOpInterface::ExternalModel<SdyShardingGroupBatchInterface,
                                             sdy::ShardingGroupOp> {
  LogicalResult createBatch(Operation *src, OpBuilder &builder,
                            IRMapping &mapper,
                            ArrayRef<int64_t> batchSizes) const {
    auto op = cast<sdy::ShardingGroupOp>(src);
    Value newInput = mapper.lookup(op.getInput());
    sdy::ShardingGroupOp::create(builder, op.getLoc(), newInput,
                                 op.getGroupIdAttr());
    return success();
  }
};

} // namespace

void mlir::enzyme::registerSdyDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, sdy::SdyDialect *) {
    sdy::ShardingConstraintOp::attachInterface<AutoDiffShardingConstraintFwd>(
        *context);
    sdy::ShardingConstraintOp::attachInterface<AutoDiffShardingConstraintRev>(
        *context);
    sdy::ShardingConstraintOp::attachInterface<
        SdyUnaryShardingBatchInterface<sdy::ShardingConstraintOp>>(*context);

    sdy::ReshardOp::attachInterface<AutoDiffReshardFwd>(*context);
    sdy::ReshardOp::attachInterface<AutoDiffReshardRev>(*context);
    sdy::ReshardOp::attachInterface<
        SdyUnaryShardingBatchInterface<sdy::ReshardOp>>(*context);

    sdy::PropagationBarrierOp::attachInterface<AutoDiffPropagationBarrierFwd>(
        *context);
    sdy::PropagationBarrierOp::attachInterface<AutoDiffPropagationBarrierRev>(
        *context);
    sdy::PropagationBarrierOp::attachInterface<
        SdyPropagationBarrierBatchInterface>(*context);

    sdy::ManualComputationOp::attachInterface<AutoDiffManualComputationRev>(
        *context);

    sdy::ShardingGroupOp::attachInterface<ShardingGroupActivity>(*context);
    sdy::ShardingGroupOp::attachInterface<AutoDiffShardingGroupFwd>(*context);
    sdy::ShardingGroupOp::attachInterface<
        detail::NoopRevAutoDiffInterface<sdy::ShardingGroupOp>>(*context);
    sdy::ShardingGroupOp::attachInterface<SdyShardingGroupBatchInterface>(
        *context);

    sdy::ConstantOp::attachInterface<
        HLOConstantOpBatchInterface<sdy::ConstantOp>>(*context);

    context->loadDialect<stablehlo::StablehloDialect>();
  });
}
