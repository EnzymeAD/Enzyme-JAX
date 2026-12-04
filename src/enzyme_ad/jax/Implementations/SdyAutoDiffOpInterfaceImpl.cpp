//===- SdyAutoDiffOpInterfaceImpl.cpp - Interface external model ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the Shardy (sdy) dialect.
//
// sdy.sharding_constraint and sdy.reshard are identities that pin the sharding
// of their result, so each derivative is the same op applied to the tangent or
// adjoint. The adjoint shardings follow the transpose rules JAX uses:
// - sharding_constraint: the adjoint is constrained to the op's own sharding.
// - reshard: the adjoint is resharded back to the operand's sharding.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"
#include "mlir/IR/DialectRegistry.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"

#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {

// Returns the sharding for a shadow of `width` copies of a value sharded as
// `sharding`. A batched shadow (width > 1) has an extra leading dimension,
// which is left open and unsharded so only the primal's dimensions are pinned.
sdy::TensorShardingAttr getShadowSharding(sdy::TensorShardingAttr sharding,
                                          int64_t width) {
  if (width == 1)
    return sharding;
  MLIRContext *context = sharding.getContext();
  SmallVector<sdy::DimensionShardingAttr> dimShardings = {
      sdy::DimensionShardingAttr::get(context, /*axes=*/{},
                                      /*isClosed=*/false)};
  llvm::append_range(dimShardings, sharding.getDimShardings());
  return sdy::TensorShardingAttr::get(
      context, sharding.getMeshOrRef(), dimShardings,
      sharding.getReplicatedAxes(), sharding.getUnreducedAxes(),
      sharding.getReductionOp());
}

// Returns `sharding` without its unreduced axes.
sdy::TensorShardingAttr withoutUnreducedAxes(sdy::TensorShardingAttr sharding) {
  return sdy::TensorShardingAttr::get(
      sharding.getContext(), sharding.getMeshOrRef(),
      sharding.getDimShardings(), sharding.getReplicatedAxes(),
      /*unreducedAxes=*/{});
}

// The sharding of the tangent of a value sharded as `sharding`. The tangent of
// a value holding partial sums along an unreduced axis holds partial sums
// too, so it keeps the unreduced axes. Partial maxima or minima have no such
// tangent, so the unreduced axes are dropped for those.
sdy::TensorShardingAttr getTangentSharding(sdy::TensorShardingAttr sharding) {
  if (sharding.getReductionOp() == sdy::ReductionOp::SUM)
    return sharding;
  return withoutUnreducedAxes(sharding);
}

// The sharding of the adjoint flowing back to the operand, before unreduced
// axes are dropped.
sdy::TensorShardingAttr getAdjointSharding(sdy::ShardingConstraintOp op) {
  return op.getSharding();
}

// The operand's sharding when it has one: the defining op's sharding or the
// function argument's `sdy.sharding`. Otherwise the op's own sharding, the
// only sharding known for the value.
//
// `sdy::getSharding` maps every block argument of a function's region to the
// function argument at the same index, so it is only asked about block
// arguments of an entry block.
sdy::TensorShardingAttr getAdjointSharding(sdy::ReshardOp op) {
  Value input = op.getInput();
  auto blockArgument = dyn_cast<BlockArgument>(input);
  if (!blockArgument || blockArgument.getOwner()->isEntryBlock())
    if (sdy::TensorShardingAttr operandSharding = sdy::getSharding(input))
      return operandSharding;
  return op.getSharding();
}

template <typename OpTy>
struct ShardingIdentityFwd
    : public AutoDiffOpInterface::ExternalModel<ShardingIdentityFwd<OpTy>,
                                                OpTy> {
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto shardingOp = cast<OpTy>(op);
    gutils->eraseIfUnused(op);
    // sdy.sharding_constraint is not Pure, so the activity analysis treats it
    // as active whenever its operand is, even when its result is unused or
    // only feeds non-differentiable uses. Such a result has no tangent.
    if (gutils->isConstantInstruction(op) ||
        gutils->isConstantValue(shardingOp.getResult()))
      return success();
    Value tangent = gutils->invertPointerM(shardingOp.getInput(), builder);
    auto shadow = OpTy::create(
        builder, op->getLoc(), tangent,
        getShadowSharding(getTangentSharding(shardingOp.getSharding()),
                          gutils->width));
    gutils->setDiffe(shardingOp.getResult(), shadow, builder);
    return success();
  }
};

template <typename OpTy>
struct ShardingIdentityRev : public ReverseAutoDiffOpInterface::ExternalModel<
                                 ShardingIdentityRev<OpTy>, OpTy> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto shardingOp = cast<OpTy>(op);
    // As in forward mode, an active op can have an inactive result, which has
    // no adjoint. The dataflow activity analysis can also mark the result of
    // sdy.sharding_constraint active when its operand is not.
    if (gutils->isConstantValue(shardingOp.getResult()) ||
        gutils->isConstantValue(shardingOp.getInput()))
      return success();
    Value adjoint = gutils->diffe(shardingOp.getResult(), builder);
    gutils->zeroDiffe(shardingOp.getResult(), builder);
    auto shadow = OpTy::create(
        builder, op->getLoc(), adjoint,
        getShadowSharding(withoutUnreducedAxes(getAdjointSharding(shardingOp)),
                          gutils->width));
    gutils->addToDiffe(shardingOp.getInput(), shadow, builder);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

template <typename OpTy>
void attachShardingIdentityModels(MLIRContext &context) {
  OpTy::template attachInterface<ShardingIdentityFwd<OpTy>>(context);
  OpTy::template attachInterface<ShardingIdentityRev<OpTy>>(context);
}

} // namespace

void mlir::enzyme::registerSdyDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, sdy::SdyDialect *) {
    attachShardingIdentityModels<sdy::ShardingConstraintOp>(*context);
    attachShardingIdentityModels<sdy::ReshardOp>(*context);
  });
}
