//===- CommAutoDiffOpInterfaceImpl.cpp - Interface external model ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the comm dialect.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Ops.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {
#include "src/enzyme_ad/jax/Implementations/CommDerivatives.inc"
} // namespace

namespace {
// barrier => barrier
struct MpiBarrierRev
    : public ReverseAutoDiffOpInterface::ExternalModel<MpiBarrierRev,
                                                       comm::MpiBarrierOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<comm::MpiBarrierOp>(orig);
    Value comm = gutils->popCache(caches[0], builder);
    comm::MpiBarrierOp::create(builder, op.getLoc(), comm);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<comm::MpiBarrierOp>(orig);
    OpBuilder cacheBuilder(gutils->getNewFromOriginal(orig));
    return {gutils->initAndPushCache(gutils->getNewFromOriginal(op.getComm()),
                                     cacheBuilder)};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct MpiSendFwd
    : public AutoDiffOpInterface::ExternalModel<MpiSendFwd, comm::MpiSendOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<comm::MpiSendOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return success();

    Value tangent = gutils->invertPointerM(op.getBuffer(), builder);
    comm::MpiSendOp::create(builder, op.getLoc(), tangent,
                            gutils->getNewFromOriginal(op.getDest()),
                            gutils->getNewFromOriginal(op.getTag()),
                            gutils->getNewFromOriginal(op.getComm()));
    return success();
  }
};

// send x to dest => recv dx from dest
struct MpiSendRev
    : public ReverseAutoDiffOpInterface::ExternalModel<MpiSendRev,
                                                       comm::MpiSendOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<comm::MpiSendOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return success();

    Value dest = gutils->popCache(caches[0], builder);
    Value tag = gutils->popCache(caches[1], builder);
    Value comm = gutils->popCache(caches[2], builder);
    Type shadowTy = gutils->getShadowType(op.getBuffer().getType());
    Value adjoint = comm::MpiRecvOp::create(builder, op.getLoc(), shadowTy,
                                            dest, tag, comm);
    gutils->addToDiffe(op.getBuffer(), adjoint, builder);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<comm::MpiSendOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return {};

    OpBuilder cacheBuilder(gutils->getNewFromOriginal(orig));
    SmallVector<Value> caches;
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getDest()), cacheBuilder));
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getTag()), cacheBuilder));
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getComm()), cacheBuilder));
    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct MpiRecvFwd
    : public AutoDiffOpInterface::ExternalModel<MpiRecvFwd, comm::MpiRecvOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<comm::MpiRecvOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return success();

    Type shadowTy = gutils->getShadowType(op.getBuffer().getType());
    Value tangent =
        comm::MpiRecvOp::create(builder, op.getLoc(), shadowTy,
                                gutils->getNewFromOriginal(op.getSource()),
                                gutils->getNewFromOriginal(op.getTag()),
                                gutils->getNewFromOriginal(op.getComm()));
    gutils->setDiffe(op.getBuffer(), tangent, builder);
    return success();
  }
};

// recv x from src => send dx to src
struct MpiRecvRev
    : public ReverseAutoDiffOpInterface::ExternalModel<MpiRecvRev,
                                                       comm::MpiRecvOp> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<comm::MpiRecvOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return success();

    Value source = gutils->popCache(caches[0], builder);
    Value tag = gutils->popCache(caches[1], builder);
    Value comm = gutils->popCache(caches[2], builder);
    Value adjoint = gutils->diffe(op.getBuffer(), builder);
    gutils->zeroDiffe(op.getBuffer(), builder);
    comm::MpiSendOp::create(builder, op.getLoc(), adjoint, source, tag, comm);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<comm::MpiRecvOp>(orig);
    if (gutils->isConstantValue(op.getBuffer()))
      return {};

    OpBuilder cacheBuilder(gutils->getNewFromOriginal(orig));
    SmallVector<Value> caches;
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getSource()), cacheBuilder));
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getTag()), cacheBuilder));
    caches.push_back(gutils->initAndPushCache(
        gutils->getNewFromOriginal(op.getComm()), cacheBuilder));
    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};
} // namespace

void mlir::enzyme::registerCommDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, comm::CommDialect *) {
    registerInterfaces(context);

    comm::MpiBarrierOp::attachInterface<MpiBarrierRev>(*context);
    comm::MpiSendOp::attachInterface<MpiSendFwd>(*context);
    comm::MpiSendOp::attachInterface<MpiSendRev>(*context);
    comm::MpiRecvOp::attachInterface<MpiRecvFwd>(*context);
    comm::MpiRecvOp::attachInterface<MpiRecvRev>(*context);
  });
}
