//===- TritonAutoDiffOpInterfaceImpl.cpp - Interface external model -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the MLIR tt dialect.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_ENABLE_TRITON
#define ENZYME_JAX_ENABLE_TRITON 1
#endif

#if ENZYME_JAX_ENABLE_TRITON

#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

#include "src/enzyme_ad/jax/Dialect/TritonExt/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/TritonMathUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonReductionUtils.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::triton;

namespace {

// The pullback casts the result cotangent back to the operand type.
// Triton requires rounding on narrowing casts and forbids it on widening casts.
static triton::RoundingModeAttr reverseFpToFpRounding(triton::FpToFpOp op) {
  unsigned srcWidth =
      getElementTypeOrSelf(op.getType()).getIntOrFloatBitWidth();
  unsigned dstWidth = getElementTypeOrSelf(op.getSrc()).getIntOrFloatBitWidth();
  if (dstWidth > srcWidth)
    return {};
  if (dstWidth < srcWidth)
    return triton::RoundingModeAttr::get(op.getContext(),
                                         triton::RoundingMode::RTNE);
  return op.getRoundingAttr();
}

#include "src/enzyme_ad/jax/Implementations/TritonDerivatives.inc"

class TritonPointerTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<TritonPointerTypeInterface,
                                                  triton::PointerType> {
public:
  mlir::Attribute createNullAttr(mlir::Type self) const {
    llvm_unreachable("TODO");
  }
  mlir::Value createNullValue(mlir::Type self, OpBuilder &builder,
                              Location loc) const {
    llvm_unreachable("TODO");
  }

  Value createAddOp(Type self, OpBuilder &builder, Location loc, Value a,
                    Value b) const {
    llvm_unreachable("TODO");
  }

  Value createConjOp(Type self, OpBuilder &builder, Location loc,
                     Value a) const {
    llvm_unreachable("TODO");
  }

  Type getShadowType(Type self, unsigned width) const {
    assert(width == 1 && "unsupported width != 1");
    return self;
  }

  bool isMutable(Type self) const { return true; }

  LogicalResult zeroInPlace(Type self, OpBuilder &builder, Location loc,
                            Value val) const {
    // TODO inspect val and memset corresponding size
    return failure();
  }

  bool isZero(Type self, Value val) const { return false; }
  bool isZeroAttr(Type self, Attribute attr) const { return false; }
};

class TritonTensorDescTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<TritonTensorDescTypeInterface,
                                                  triton::TensorDescType> {
public:
  mlir::Attribute createNullAttr(mlir::Type self) const {
    llvm_unreachable("TODO");
  }
  mlir::Value createNullValue(mlir::Type self, OpBuilder &builder,
                              Location loc) const {
    llvm_unreachable("TODO");
  }

  Value createAddOp(Type self, OpBuilder &builder, Location loc, Value a,
                    Value b) const {
    llvm_unreachable("TODO");
  }

  Value createConjOp(Type self, OpBuilder &builder, Location loc,
                     Value a) const {
    llvm_unreachable("TODO");
  }

  Type getShadowType(Type self, unsigned width) const {
    assert(width == 1 && "unsupported width != 1");
    return self;
  }

  bool isMutable(Type self) const { return true; }

  LogicalResult zeroInPlace(Type self, OpBuilder &builder, Location loc,
                            Value val) const {
    return failure();
  }

  bool isZero(Type self, Value val) const { return false; }
  bool isZeroAttr(Type self, Attribute attr) const { return false; }
};

class AutoDiffTritonFuncFunctionInterface
    : public AutoDiffFunctionInterface::ExternalModel<
          AutoDiffTritonFuncFunctionInterface, triton::FuncOp> {
public:
  void transformResultTypes(Operation *self,
                            SmallVectorImpl<Type> &returnTypes) const {}

  // A tt.func has no comdat or linkage group to leave behind.
  void detachFromPrimalDefinition(Operation *self) const {}

  Operation *createCall(Operation *self, OpBuilder &builder, Location loc,
                        ValueRange args) const {
    return triton::CallOp::create(builder, loc, cast<triton::FuncOp>(self),
                                  args);
  }

  Operation *createReturn(Operation *self, OpBuilder &builder, Location loc,
                          ValueRange retArgs) const {
    return triton::ReturnOp::create(builder, loc, retArgs);
  }
};

// Helpers shared by the forward and reverse TTIR rules. Preserve the original
// attributes when cloning (in particular layout, precision and cache policy).
static Value zero(OpBuilder &b, Location loc, Type type) {
  return cast<AutoDiffTypeInterface>(type).createNullValue(b, loc);
}

static Value tangent(Value value, OpBuilder &b, MGradientUtils *g) {
  return g->isConstantValue(value) ? zero(b, value.getLoc(), value.getType())
                                   : g->invertPointerM(value, b);
}

static Operation *cloneWithOperands(Operation *op, OpBuilder &b,
                                    ValueRange operands) {
  Operation *copy = b.clone(*op);
  copy->setOperands(operands);
  return copy;
}

static bool isHandle(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  return isa<triton::PointerType, triton::TensorDescType>(type);
}

using triton_detail::expandReduction;
using triton_detail::sum;
using StableSigmoidOp = enzymexla::triton_ext::StableSigmoidOp;
using LogSoftmaxOp = enzymexla::triton_ext::LogSoftmaxOp;

// The log and exponential base factors cancel. Both modes need only the
// normalized result, including when Enzyme must tape it across a loop.
static Value normalizationGradient(OpBuilder &b, LogSoftmaxOp op,
                                   MGradientUtils *g, Value y, Value seed,
                                   bool reverse) {
  Location loc = op.getLoc();
  Value p;
  if (op.getBase2())
    p = math::Exp2Op::create(b, loc, y);
  else
    p = math::ExpOp::create(b, loc, y);
  p = g->broadcastToWidth(b, loc, p);
  auto type = cast<RankedTensorType>(seed.getType());
  unsigned axis = op.getAxis() + (g->width != 1);
  auto weight = [&](Value v) -> Value {
    Value product = arith::MulFOp::create(b, loc, p, v);
    if (!g->strongZero)
      return product;
    Value z = zero(b, loc, type);
    Value inactive =
        arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, v, z);
    return arith::SelectOp::create(b, loc, inactive, z, product);
  };
  // J dx = dx - sum(p * dx), J^T dy = dy - p * sum(dy).
  Value total = sum(b, loc, reverse ? seed : weight(seed), axis);
  Value correction = expandReduction(b, loc, total, type, axis);
  return arith::SubFOp::create(b, loc, seed,
                               reverse ? weight(correction) : correction);
}

// For either sign of x the derivative is z / (1 + z)^2 with
// z = exp(-abs(x)). Using the input preserves the small positive
// gradient even when the primal rounds to one.
static Value normalizationGradient(OpBuilder &b, StableSigmoidOp op,
                                   MGradientUtils *g, Value x, Value seed,
                                   bool) {
  Location loc = op.getLoc();
  Value one = arith::ConstantOp::create(b, loc, b.getOneAttr(x.getType()));
  Value magnitude = math::AbsFOp::create(b, loc, x);
  Value exponent = arith::NegFOp::create(b, loc, magnitude);
  Value z = math::ExpOp::create(b, loc, exponent);
  Value den = arith::AddFOp::create(b, loc, z, one);
  Value reciprocal = arith::DivFOp::create(b, loc, one, den);
  Value square = arith::MulFOp::create(b, loc, reciprocal, reciprocal);
  Value slope = arith::MulFOp::create(b, loc, z, square);
  Value grad =
      arith::MulFOp::create(b, loc, seed, g->broadcastToWidth(b, loc, slope));
  if (!g->strongZero)
    return grad;
  Value zeros = zero(b, loc, seed.getType());
  Value inactive =
      arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, seed, zeros);
  return arith::SelectOp::create(b, loc, inactive, zeros, grad);
}

static Value normalizationResidual(LogSoftmaxOp op) { return op.getResult(); }
static Value normalizationResidual(StableSigmoidOp op) { return op.getInput(); }

template <typename Op>
struct NormalizationFwd
    : AutoDiffOpInterface::ExternalModel<NormalizationFwd<Op>, Op> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &b,
                                         MGradientUtils *g) const {
    auto op = cast<Op>(orig);
    if (g->isConstantValue(op.getResult()))
      return success();
    Value saved = g->getNewFromOriginal(normalizationResidual(op));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointAfter(g->getNewFromOriginal(orig));
    Value dx = tangent(op.getInput(), b, g);
    g->setDiffe(op.getResult(),
                normalizationGradient(b, op, g, saved, dx, /*reverse=*/false),
                b);
    return success();
  }
};

template <typename Op>
struct NormalizationRev
    : ReverseAutoDiffOpInterface::ExternalModel<NormalizationRev<Op>, Op> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<Op>(orig);
    if (g->isConstantValue(op.getResult()))
      return {};
    Value saved = g->getNewFromOriginal(normalizationResidual(op));
    OpBuilder b(g->getNewFromOriginal(orig));
    b.setInsertionPointAfter(g->getNewFromOriginal(orig));
    return {g->initAndPushCache(saved, b)};
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<Op>(orig);
    if (g->isConstantValue(op.getResult()))
      return success();
    Value dy = g->diffe(op.getResult(), b);
    g->zeroDiffe(op.getResult(), b);
    Value saved = g->popCache(caches.front(), b);
    if (!g->isConstantValue(op.getInput()))
      g->addToDiffe(
          op.getInput(),
          normalizationGradient(b, op, g, saved, dy, /*reverse=*/true), b);
    return success();
  }
};

// Pointer transformations construct their shadows in the primal sweep. Value
// transformations instead pull the result adjoint back through the shape map.
template <typename OpTy>
struct ShapeRev
    : ReverseAutoDiffOpInterface::ExternalModel<ShapeRev<OpTy>, OpTy> {
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *g) const {
    if (!isHandle(op->getResult(0).getType()) ||
        g->isConstantValue(op->getResult(0)))
      return success();
    SmallVector<Value> operands = g->getNewFromOriginal(op->getOperands());
    operands[0] = g->invertPointerM(op->getOperand(0), b);
    auto *shadow = cloneWithOperands(op, b, operands);
    g->setInvertedPointer(op->getResult(0), shadow->getResult(0));
    return success();
  }
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value>) const {
    Value input = op->getOperand(0), result = op->getResult(0);
    if (isHandle(result.getType()) || g->isConstantValue(result) ||
        g->isConstantValue(input))
      return success();
    Value grad = g->diffe(result, b);
    g->zeroDiffe(result, b);
    auto loc = op->getLoc();
    if constexpr (std::is_same_v<OpTy, triton::SplatOp>) {
      while (auto type = dyn_cast<RankedTensorType>(grad.getType()))
        grad = sum(b, loc, grad, type.getRank() - 1);
    } else if constexpr (std::is_same_v<OpTy, triton::BroadcastOp>) {
      auto type = cast<RankedTensorType>(input.getType());
      auto out = cast<RankedTensorType>(result.getType());
      for (int axis = type.getRank() - 1; axis >= 0; --axis)
        if (type.getDimSize(axis) != out.getDimSize(axis)) {
          grad = sum(b, loc, grad, axis);
          if (isa<RankedTensorType>(grad.getType()))
            grad = triton::ExpandDimsOp::create(b, loc, grad, axis);
          else
            grad = triton::SplatOp::create(b, loc, type, grad);
        }
    } else if constexpr (std::is_same_v<OpTy, triton::ExpandDimsOp>) {
      grad = sum(b, loc, grad, cast<triton::ExpandDimsOp>(op).getAxis());
    } else if constexpr (std::is_same_v<OpTy, triton::ReshapeOp>) {
      grad = triton::ReshapeOp::create(b, loc, input.getType(), grad,
                                       /*allowReorder=*/false);
    } else if constexpr (std::is_same_v<OpTy, triton::TransOp>) {
      auto order = cast<triton::TransOp>(op).getOrder();
      SmallVector<int32_t> inverse(order.size());
      for (auto [i, axis] : llvm::enumerate(order))
        inverse[axis] = i;
      grad = triton::TransOp::create(b, loc, grad, inverse);
    }
    g->addToDiffe(input, grad, b);
    return success();
  }
};

// Join and split are transposes of one another. The two lanes can have
// different activities and a join may use the same input twice.
template <typename OpTy>
struct PairRev
    : ReverseAutoDiffOpInterface::ExternalModel<PairRev<OpTy>, OpTy> {
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *g) const {
    if (!isHandle(op->getResult(0).getType()) ||
        llvm::all_of(op->getResults(),
                     [&](Value v) { return g->isConstantValue(v); }))
      return success();
    SmallVector<Value> operands;
    for (Value input : op->getOperands()) {
      if (g->isConstantValue(input))
        return op->emitError("cannot join active and inactive pointer tensors");
      operands.push_back(g->invertPointerM(input, b));
    }
    Operation *shadow = cloneWithOperands(op, b, operands);
    for (auto [value, diff] :
         llvm::zip_equal(op->getResults(), shadow->getResults()))
      if (!g->isConstantValue(value))
        g->setInvertedPointer(value, diff);
    return success();
  }
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value>) const {
    if (isHandle(op->getResult(0).getType()))
      return success();
    auto loc = op->getLoc();
    auto take = [&](Value value) -> Value {
      if (g->isConstantValue(value))
        return zero(b, loc, value.getType());
      Value grad = g->diffe(value, b);
      g->zeroDiffe(value, b);
      return grad;
    };
    if constexpr (std::is_same_v<OpTy, triton::JoinOp>) {
      auto join = cast<triton::JoinOp>(op);
      if (g->isConstantValue(join.getResult()))
        return success();
      auto parts = triton::SplitOp::create(b, loc, take(join.getResult()));
      for (auto [input, grad] :
           llvm::zip_equal(op->getOperands(), parts->getResults()))
        if (!g->isConstantValue(input))
          g->addToDiffe(input, grad, b);
    } else {
      auto split = cast<triton::SplitOp>(op);
      if (g->isConstantValue(split.getSrc()))
        return success();
      Value lhs = take(split.getOutLHS());
      Value rhs = take(split.getOutRHS());
      Value grad = triton::JoinOp::create(b, loc, lhs, rhs);
      g->addToDiffe(split.getSrc(), grad, b);
    }
    return success();
  }
};

// Keep the libdevice call in the primal. Both derivatives reuse the
// original FP32 result, including tanh at saturation.
static Value libdeviceDerivative(OpBuilder &b, triton::ExternElementwiseOp op,
                                 MGradientUtils *g, Value y, Value seed) {
  Location loc = op.getLoc();
  Value grad;
  if (op.getSymbol() == "__nv_rsqrtf") {
    grad =
        triton_detail::rsqrtDerivative(b, loc, g->broadcastToWidth(b, loc, y),
                                       seed, arith::FastMathFlags::none);
  } else {
    Value one = arith::ConstantOp::create(b, loc, b.getOneAttr(y.getType()));
    Value square = arith::MulFOp::create(b, loc, y, y);
    Value slope = arith::SubFOp::create(b, loc, one, square);
    grad =
        arith::MulFOp::create(b, loc, seed, g->broadcastToWidth(b, loc, slope));
  }
  if (g->strongZero) {
    Value z = zero(b, loc, seed.getType());
    Value inactive =
        arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, seed, z);
    grad = arith::SelectOp::create(b, loc, inactive, z, grad);
  }
  return grad;
}

struct ExternElementwiseRev
    : ReverseAutoDiffOpInterface::ExternalModel<ExternElementwiseRev,
                                                triton::ExternElementwiseOp> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<triton::ExternElementwiseOp>(orig);
    if (!triton_detail::hasLibdeviceDerivative(op) ||
        g->isConstantValue(op.getResult()))
      return {};
    Value y = g->getNewFromOriginal(op.getResult());
    OpBuilder b(y.getDefiningOp());
    b.setInsertionPointAfter(y.getDefiningOp());
    return {g->initAndPushCache(y, b)};
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::ExternElementwiseOp>(orig);
    // Only the original expression contributes to the derivative.
    // Keep the first operand live until its adjoint has been constructed.
    if (triton_detail::isSavedValue(op)) {
      if (!g->isConstantValue(op.getResult())) {
        Value seed = g->diffe(op.getResult(), b);
        g->zeroDiffe(op.getResult(), b);
        if (!g->isConstantValue(op.getOperand(0)))
          g->addToDiffe(op.getOperand(0), seed, b);
      }
      return success();
    }
    if (!triton_detail::hasLibdeviceDerivative(op))
      return op.emitError("no reverse derivative for external function ")
             << op.getSymbol();
    if (g->isConstantValue(op.getResult()))
      return success();
    Value seed = g->diffe(op.getResult(), b);
    g->zeroDiffe(op.getResult(), b);
    Value y = g->popCache(caches.front(), b);
    if (!g->isConstantValue(op.getOperand(0)))
      g->addToDiffe(op.getOperand(0), libdeviceDerivative(b, op, g, y, seed),
                    b);
    return success();
  }
};

struct LoadActivity
    : ActivityOpInterface::ExternalModel<LoadActivity, triton::LoadOp> {
  bool isInactive(Operation *) const { return false; }
  bool isArgInactive(Operation *, size_t index) const { return index == 1; }
};

struct AtomicRMWActivity
    : ActivityOpInterface::ExternalModel<AtomicRMWActivity,
                                         triton::AtomicRMWOp> {
  bool isInactive(Operation *) const { return false; }
  bool isArgInactive(Operation *, size_t index) const { return index == 2; }
};

// For an atomic reduction y += x, each participating x gets dy. The same
// dy flows through to the previous y, so all contributors can read it and
// none may clear it. An observed old value would also need a pullback in
// the original serialization order, which TTIR does not record.
struct AtomicRMWRev
    : ReverseAutoDiffOpInterface::ExternalModel<AtomicRMWRev,
                                                triton::AtomicRMWOp> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<triton::AtomicRMWOp>(orig);
    if (g->isConstantValue(op.getPtr()) || g->isConstantValue(op.getVal()) ||
        op.getAtomicRmwOp() != triton::RMWOp::FADD)
      return {};
    OpBuilder b(g->getNewFromOriginal(orig));
    SmallVector<Value> caches{
        g->initAndPushCache(g->invertPointerM(op.getPtr(), b), b)};
    if (Value mask = op.getMask())
      caches.push_back(g->initAndPushCache(g->getNewFromOriginal(mask), b));
    return caches;
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::AtomicRMWOp>(orig);
    if (g->isConstantValue(op.getPtr()))
      return success();
    if (op.getAtomicRmwOp() != triton::RMWOp::FADD ||
        !isa<FloatType>(getElementTypeOrSelf(op.getVal())))
      return op.emitOpError(
          "reverse mode only supports floating-point atomic add");
    if (!op.getResult().use_empty() && !g->isConstantValue(op.getResult()))
      return op.emitOpError("cannot differentiate an active atomic add return "
                            "value without the original atomic order");

    // An unobserved, relaxed reduction into a discarded output needs
    // only the seed read below. Check every view of the destination:
    // another contributor could read the running sum or synchronize.
    Value root = triton_detail::pointerRoot(op.getPtr());
    auto reduction = [](Operation *use) {
      auto update = dyn_cast<triton::AtomicRMWOp>(use);
      return update && update.getAtomicRmwOp() == triton::RMWOp::FADD &&
             update.getSem() == triton::MemSemantic::RELAXED &&
             update.getResult().use_empty();
    };
    if (g->primalStoreElidable(root) &&
        !triton_detail::findInvalidUse(root, reduction))
      g->erase(g->getNewFromOriginal(orig));

    if (g->isConstantValue(op.getVal()))
      return success();

    Value ptr = g->popCache(caches[0], b);
    Value mask = op.getMask() ? g->popCache(caches[1], b) : Value();
    Value other = mask ? zero(b, op.getLoc(), op.getVal().getType()) : Value();
    Value grad = triton::LoadOp::create(b, op.getLoc(), ptr, mask, other);
    g->addToDiffe(op.getVal(), grad, b);
    return success();
  }
};

struct ExternElementwiseFwd
    : AutoDiffOpInterface::ExternalModel<ExternElementwiseFwd,
                                         triton::ExternElementwiseOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &b,
                                         MGradientUtils *g) const {
    auto op = cast<triton::ExternElementwiseOp>(orig);
    if (!triton_detail::hasLibdeviceDerivative(op))
      return op.emitError("no forward derivative for external function ")
             << op.getSymbol();

    if (g->isConstantValue(op.getResult()))
      return success();

    Value y = g->getNewFromOriginal(op.getResult());
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointAfter(y.getDefiningOp());
    Value dx = tangent(op.getOperand(0), b, g);
    g->setDiffe(op.getResult(), libdeviceDerivative(b, op, g, y, dx), b);
    return success();
  }
};

struct LoadFwd : AutoDiffOpInterface::ExternalModel<LoadFwd, triton::LoadOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &b,
                                         MGradientUtils *g) const {
    auto op = cast<triton::LoadOp>(orig);
    if (g->isConstantValue(op.getResult()))
      return success();
    Value other = op.getOther() ? tangent(op.getOther(), b, g)
                                : zero(b, op.getLoc(), op.getType());
    Value mask = op.getMask() ? g->getNewFromOriginal(op.getMask()) : Value();
    Value result;
    if (g->isConstantValue(op.getPtr())) {
      result = zero(b, op.getLoc(), op.getType());
      if (mask)
        result = arith::SelectOp::create(b, op.getLoc(), mask, result, other);
    } else {
      auto *copy = b.clone(*g->getNewFromOriginal(orig));
      auto load = cast<triton::LoadOp>(copy);
      load.getPtrMutable().assign(g->invertPointerM(op.getPtr(), b));
      if (op.getOther())
        load.getOtherMutable().assign(other);
      result = load.getResult();
    }
    g->setDiffe(op.getResult(), result, b);
    return success();
  }
};

// Caches include the shadow address and predicates: a later store or loop
// iteration may overwrite the original values before the reverse sweep.
template <typename OpTy, bool IsLoad, bool Descriptor = false>
struct MemoryRev : ReverseAutoDiffOpInterface::ExternalModel<
                       MemoryRev<OpTy, IsLoad, Descriptor>, OpTy> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *g) const {
    if constexpr (IsLoad)
      if (g->isConstantValue(op->getResult(0)))
        return {};
    OpBuilder b(g->getNewFromOriginal(op));
    SmallVector<Value> caches;
    if (!g->isConstantValue(op->getOperand(0)))
      caches.push_back(
          g->initAndPushCache(g->invertPointerM(op->getOperand(0), b), b));
    // Loads: descriptor indices or mask; stores: indices or mask after value.
    unsigned start = IsLoad ? 1 : 2;
    unsigned end = Descriptor
                       ? op->getNumOperands()
                       : std::min<unsigned>(op->getNumOperands(), start + 1);
    for (unsigned i = start; i < end; ++i)
      caches.push_back(
          g->initAndPushCache(g->getNewFromOriginal(op->getOperand(i)), b));
    return caches;
  }
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto loc = orig->getLoc();
    if constexpr (IsLoad)
      if (g->isConstantValue(orig->getResult(0)))
        return success();
    unsigned next = 0;
    Value ptr;
    if (!g->isConstantValue(orig->getOperand(0)))
      ptr = g->popCache(caches[next++], b);
    SmallVector<Value> indices;
    while (next < caches.size())
      indices.push_back(g->popCache(caches[next++], b));
    Value mask = !Descriptor && !indices.empty() ? indices[0] : Value();
    if constexpr (IsLoad) {
      Value grad = g->diffe(orig->getResult(0), b);
      g->zeroDiffe(orig->getResult(0), b);
      if (ptr) {
        if constexpr (Descriptor) {
          triton::DescriptorReduceOp::create(
              b, loc, triton::DescriptorReduceKind::ADD, ptr, grad, indices);
        } else {
          // Multiple lanes and CTAs may load the same address.
          triton::AtomicRMWOp::create(
              b, loc, grad.getType(), triton::RMWOp::FADD, ptr, grad, mask,
              triton::MemSemantic::RELAXED, triton::MemSyncScope::GPU);
        }
      }
      if constexpr (!Descriptor) {
        auto op = cast<triton::LoadOp>(orig);
        if (op.getOther() && !g->isConstantValue(op.getOther())) {
          Value fallback = arith::SelectOp::create(
              b, loc, mask, zero(b, loc, grad.getType()), grad);
          g->addToDiffe(op.getOther(), fallback, b);
        }
      }
    } else if (ptr) {
      Value input = orig->getOperand(1);
      Value z = zero(b, loc, input.getType());
      Value grad;
      auto address = [](Operation *op) {
        return triton_detail::isAddressOp(op) ||
               (Descriptor && isa<triton::MakeTensorDescOp>(op));
      };
      bool clear = !g->shadowClearElidable(orig, orig->getOperand(0), address);
      if constexpr (Descriptor) {
        if (!g->isConstantValue(input))
          grad = triton::DescriptorLoadOp::create(b, loc, input.getType(), ptr,
                                                  indices,
                                                  /*cachePolicy=*/Attribute());
        if (clear)
          triton::DescriptorStoreOp::create(b, loc, ptr, z, indices);
      } else {
        mlir::gpu::BarrierOp barrier;
        if (!g->isConstantValue(input)) {
          grad = triton::LoadOp::create(b, loc, ptr, mask, mask ? z : Value());
          // A layout may replicate a seed across warps. Every reader must
          // finish before a representative lane clears the global address.
          if (clear)
            barrier = mlir::gpu::BarrierOp::create(b, loc);
        }
        if (clear) {
          auto store = triton::StoreOp::create(b, loc, ptr, z, mask);
          // The caller can discard the final shadow while preserving
          // the primal, e.g. for a saved output. Tag only the reverse
          // clear. A later launch-wide proof checks for live readers.
          auto base = dyn_cast<BlockArgument>(
              triton_detail::pointerRoot(orig->getOperand(0)));
          if (base &&
              base.getOwner() == &g->oldFunc.getFunctionBody().front() &&
              g->mode == DerivativeMode::ReverseModeCombined &&
              base.getArgNumber() < g->deadShadowArgs.size() &&
              g->deadShadowArgs[base.getArgNumber()]) {
            store->setAttr(triton_detail::deadSeedClear, b.getUnitAttr());
            if (barrier)
              barrier->setAttr(triton_detail::seedBarrier, b.getUnitAttr());
          }
        }
      }
      if (!g->isConstantValue(input))
        g->addToDiffe(input, grad, b);

      if constexpr (Descriptor) {
        // Only a device descriptor exposes a pointer argument. A read
        // through any other view of that argument needs the primal store.
        auto desc =
            orig->getOperand(0).getDefiningOp<triton::MakeTensorDescOp>();
        if (desc) {
          Value root = triton_detail::pointerRoot(desc.getBase());
          auto writeOnly = [](Operation *op) {
            return isa<triton::MakeTensorDescOp>(op) &&
                   llvm::all_of(op->getUsers(), [](Operation *use) {
                     return isa<triton::DescriptorStoreOp>(use);
                   });
          };
          if (g->primalStoreElidable(root) &&
              !triton_detail::findInvalidUse(root, writeOnly))
            g->erase(g->getNewFromOriginal(orig));
        }
      } else {
        // Activity belongs to the original argument, even for a tile of
        // pointers. A readback or escape can still need the primal store.
        Value root = triton_detail::pointerRoot(orig->getOperand(0));
        if (g->primalStoreElidable(root) &&
            !triton_detail::findInvalidUse<triton::StoreOp>(root))
          g->erase(g->getNewFromOriginal(orig));
      }
    }
    return success();
  }
};

// TTG barriers order memory without an SSA data dependence. Conservatively
// model their memory effects so the reverse pass cannot classify the
// synchronization as a read-only operation with inactive results.
struct BarrierEffects
    : MemoryEffectOpInterface::ExternalModel<BarrierEffects,
                                             triton::gpu::BarrierOp> {
  void
  getEffects(Operation *,
             SmallVectorImpl<MemoryEffects::EffectInstance> &effects) const {
    effects.emplace_back(MemoryEffects::Read::get());
    effects.emplace_back(MemoryEffects::Write::get());
  }
};

// A store becomes a read and a read may accumulate into another warp's
// shadow. Separate those accesses at the corresponding reverse boundary.
struct BarrierRev
    : ReverseAutoDiffOpInterface::ExternalModel<BarrierRev,
                                                triton::gpu::BarrierOp> {
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *,
                                         SmallVector<Value>) const {
    auto barrier = cast<triton::gpu::BarrierOp>(orig);
    using Space = triton::gpu::AddrSpace;
    auto spaces = barrier.getAddrSpace();
    if (barrier.hasGlobalRead() || barrier.hasGlobalWrite())
      spaces = spaces | Space::GlobalRead | Space::GlobalWrite;
    if (barrier.hasTensorRead() || barrier.hasTensorWrite())
      spaces = spaces | Space::TensorRead | Space::TensorWrite;
    triton::gpu::BarrierOp::create(b, orig->getLoc(), spaces,
                                   barrier.getScope());
    return success();
  }
};

struct GatherRev
    : ReverseAutoDiffOpInterface::ExternalModel<GatherRev, triton::GatherOp> {
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *g) const {
    // A gather of pointers permutes the shadow pointers in the primal sweep.
    return ShapeRev<triton::GatherOp>().createShadowValues(op, b, g);
  }

  static bool needsAdjoint(triton::GatherOp op, MGradientUtilsReverse *g) {
    return !isHandle(op.getType()) && !g->isConstantValue(op.getResult()) &&
           !g->isConstantValue(op.getSrc());
  }

  struct Shift {
    uint32_t amount;
    bool clamped;
  };

  static std::optional<Shift> inverseShift(triton::GatherOp op) {
    auto type = op.getIndices().getType();
    if (type.getRank() != 1 || !type.getElementType().isInteger(32) ||
        type.getShape() != op.getSrc().getType().getShape())
      return std::nullopt;
    int64_t n = type.getDimSize(0);
    if (n < 2 || n > INT32_MAX || !llvm::isPowerOf2_64(n))
      return std::nullopt;
    auto fullRange = [n](Value v) {
      auto range = v.getDefiningOp<triton::MakeRangeOp>();
      return range && range.getStart() == 0 && range.getEnd() == n;
    };
    APInt c;
    // max(i - k, 0) maps lanes 0 through k to the same source.
    if (auto clamp = op.getIndices().getDefiningOp<arith::MaxSIOp>()) {
      Value diff = clamp.getLhs(), lower = clamp.getRhs();
      if (matchPattern(diff, m_Zero()))
        std::swap(diff, lower);
      auto sub = diff.getDefiningOp<arith::SubIOp>();
      if (!matchPattern(lower, m_Zero()) || !sub || !fullRange(sub.getLhs()) ||
          !matchPattern(sub.getRhs(), m_ConstantInt(&c)) || c.uge(n))
        return std::nullopt;
      return Shift{static_cast<uint32_t>(c.getZExtValue()), true};
    }

    // A cyclic shift of a full vector is a permutation. Match
    // (arange(0, n) + offset) % n, including (i + n - k) % n.
    // Compute the offset in i32 modular arithmetic just like the indices.
    Operation *wrap = op.getIndices().getDefiningOp();
    if (!isa_and_nonnull<arith::RemSIOp, arith::RemUIOp, arith::AndIOp>(wrap))
      return std::nullopt;
    if (!matchPattern(wrap->getOperand(1), m_ConstantInt(&c)) ||
        c.getSExtValue() != (isa<arith::AndIOp>(wrap) ? n - 1 : n))
      return std::nullopt;

    uint32_t offset = 0;
    Value v = wrap->getOperand(0);
    while (auto *def = v.getDefiningOp()) {
      if (!isa<arith::AddIOp, arith::SubIOp>(def))
        break;
      if (!matchPattern(def->getOperand(1), m_ConstantInt(&c)))
        return std::nullopt;
      if (isa<arith::AddIOp>(def))
        offset += c.getZExtValue();
      else
        offset -= c.getZExtValue();
      v = def->getOperand(0);
    }
    if (!fullRange(v))
      return std::nullopt;
    // A signed remainder can be negative. Every dividend must be
    // nonnegative, including the last lane after i32 addition.
    if (isa<arith::RemSIOp>(wrap) && offset > INT32_MAX - (n - 1))
      return std::nullopt;
    return Shift{-offset & static_cast<uint32_t>(n - 1), false};
  }

  // A slice start + arange(width) has at most one contributing lane for
  // any source element. It can be shared across rows by a broadcast.
  // Cache only the start, which is often a loop induction variable.
  static Value windowStart(triton::GatherOp op) {
    auto idx = op.getIndices().getType();
    auto src = op.getSrc().getType();
    unsigned axis = op.getAxis();
    int64_t width = idx.getDimSize(axis);
    if (!idx.getElementType().isInteger(32) || width <= 1 ||
        !llvm::isPowerOf2_64(width) || width >= src.getDimSize(axis) ||
        src.getDimSize(axis) > INT32_MAX || idx.getRank() > 2)
      return {};
    Value range = op.getIndices();
    if (idx.getRank() == 2) {
      if (idx.getDimSize(1 - axis) != src.getDimSize(1 - axis))
        return {};
      if (auto rows = range.getDefiningOp<triton::BroadcastOp>())
        range = rows.getSrc();
      auto expand = range.getDefiningOp<triton::ExpandDimsOp>();
      if (!expand || expand.getAxis() != 1 - axis)
        return {};
      range = expand.getSrc();
    }
    auto add = range.getDefiningOp<arith::AddIOp>();
    if (!add)
      return {};
    Value i = add.getLhs(), start = add.getRhs();
    if (i.getDefiningOp<triton::SplatOp>())
      std::swap(i, start);
    auto lanes = i.getDefiningOp<triton::MakeRangeOp>();
    auto offset = start.getDefiningOp<triton::SplatOp>();
    if (!lanes || !offset || lanes.getStart() != 0 || lanes.getEnd() != width)
      return {};
    return offset.getSrc();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<triton::GatherOp>(orig);
    if (!needsAdjoint(op, g) || inverseShift(op))
      return {};
    OpBuilder b(g->getNewFromOriginal(orig));
    if (Value start = windowStart(op))
      return {g->initAndPushCache(g->getNewFromOriginal(start), b)};
    return {g->initAndPushCache(g->getNewFromOriginal(op.getIndices()), b)};
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::GatherOp>(orig);
    if (!needsAdjoint(op, g))
      return success();
    auto srcTy = op.getSrc().getType();
    auto idxTy = op.getIndices().getType();
    if (g->width != 1 || !isa<FloatType>(srcTy.getElementType()) ||
        !srcTy.hasStaticShape() || !idxTy.hasStaticShape() ||
        srcTy.getEncoding() || idxTy.getEncoding())
      return op.emitError("expected a width-one gather pullback on static, "
                          "unencoded floating-point TTIR tensors");

    Location loc = op.getLoc();
    unsigned axis = op.getAxis();
    int64_t size = srcTy.getDimSize(axis);
    Value grad = g->diffe(op.getResult(), b);
    g->zeroDiffe(op.getResult(), b);
    if (auto shift = inverseShift(op)) {
      // Undo the shift without caching indices or reducing once per lane.
      if (shift->amount) {
        auto splat = [&](int32_t value) {
          return arith::ConstantOp::create(
              b, loc,
              DenseElementsAttr::get(idxTy, b.getI32IntegerAttr(value)));
        };
        Value lane = triton::MakeRangeOp::create(b, loc, idxTy, 0, size);
        Value k = splat(shift->amount);
        Value shifted = arith::AddIOp::create(b, loc, lane, k);
        Value inverse = arith::AndIOp::create(b, loc, shifted, splat(size - 1));
        Value incoming = triton::GatherOp::create(b, loc, grad, inverse, axis);
        if (shift->clamped) {
          // Only lane zero needs a sum. Use the same reduction as the
          // generic scatter and discard the wrapped tail of the gather.
          using Pred = arith::CmpIPredicate;
          Value zeros = zero(b, loc, srcTy);
          Value prefix = arith::CmpIOp::create(b, loc, Pred::ule, lane, k);
          Value terms = arith::SelectOp::create(b, loc, prefix, grad, zeros);
          Value total =
              triton::SplatOp::create(b, loc, srcTy, sum(b, loc, terms, axis));
          Value valid =
              arith::CmpIOp::create(b, loc, Pred::ult, shifted, splat(size));
          Value rest = arith::SelectOp::create(b, loc, valid, incoming, zeros);
          Value first = arith::CmpIOp::create(b, loc, Pred::eq, lane, splat(0));
          incoming = arith::SelectOp::create(b, loc, first, total, rest);
        }
        grad = incoming;
      }
      g->addToDiffe(op.getSrc(), grad, b);
      return success();
    }
    Value indices = g->popCache(caches.front(), b);

    // Match Triton's unsigned conversion of gather indices to i32.
    auto indexType = idxTy.clone(b.getI32Type());
    unsigned bits = idxTy.getElementTypeBitWidth();
    if (bits < 32)
      indices = arith::ExtUIOp::create(b, loc, indexType, indices);
    else if (bits > 32)
      indices = arith::TruncIOp::create(b, loc, indexType, indices);

    auto coordType = srcTy.clone(b.getI32Type());
    Value coord = triton::MakeRangeOp::create(
        b, loc, RankedTensorType::get({size}, b.getI32Type()), 0, size);
    for (unsigned dim = 0; dim < srcTy.getRank(); ++dim)
      if (dim != axis)
        coord = triton::ExpandDimsOp::create(b, loc, coord, dim);
    if (coord.getType() != coordType)
      coord = triton::BroadcastOp::create(b, loc, coordType, coord);

    if (windowStart(op)) {
      // lane - start (mod 2^32) is the unique inverse if it is in
      // [0, width). Also mask the index to keep every gather in bounds.
      auto constant = [&](int32_t n) {
        return arith::ConstantOp::create(
            b, loc, DenseElementsAttr::get(coordType, b.getI32IntegerAttr(n)));
      };
      int32_t width = idxTy.getDimSize(axis);
      Value start = triton::SplatOp::create(b, loc, coordType, indices);
      Value lane = arith::SubIOp::create(b, loc, coord, start);
      Value valid = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                          lane, constant(width));
      Value safe = arith::AndIOp::create(b, loc, lane, constant(width - 1));
      Value tile = triton::GatherOp::create(b, loc, grad, safe, axis);
      Value update =
          arith::SelectOp::create(b, loc, valid, tile, zero(b, loc, srcTy));
      g->addToDiffe(op.getSrc(), update, b);
      return success();
    }

    // A single index along the gather axis picks one source element
    // per slice. Broadcast its cotangent and select the matching lane.
    // No two contributions can collide, even on a batched gather.
    if (idxTy.getDimSize(axis) == 1) {
      if (indexType != coordType) {
        indices = triton::BroadcastOp::create(b, loc, coordType, indices);
        grad = triton::BroadcastOp::create(b, loc, srcTy, grad);
      }
      Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, coord,
                                        indices);
      Value update =
          arith::SelectOp::create(b, loc, hit, grad, zero(b, loc, srcTy));
      g->addToDiffe(op.getSrc(), update, b);
      return success();
    }

    // Gather's transpose is scatter-add. For each source coordinate, sum
    // every matching cotangent, including repeated indices. Looping keeps
    // the temporary tensors bounded by the input and output tile sizes.
    Value start = arith::ConstantIntOp::create(b, loc, 0, 32);
    Value end = arith::ConstantIntOp::create(b, loc, size, 32);
    Value step = arith::ConstantIntOp::create(b, loc, 1, 32);
    Value zeros = zero(b, loc, grad.getType());
    auto loop = scf::ForOp::create(
        b, loc, start, end, step, ValueRange{zero(b, loc, srcTy)},
        [&](OpBuilder &body, Location loc, Value i, ValueRange acc) {
          Value source = triton::SplatOp::create(body, loc, indexType, i);
          Value matches = arith::CmpIOp::create(
              body, loc, arith::CmpIPredicate::eq, indices, source);
          Value terms =
              arith::SelectOp::create(body, loc, matches, grad, zeros);
          Value reduced = sum(body, loc, terms, axis);
          Value update = expandReduction(body, loc, reduced, srcTy, axis);
          Value dest = triton::SplatOp::create(body, loc, coordType, i);
          Value active = arith::CmpIOp::create(
              body, loc, arith::CmpIPredicate::eq, coord, dest);
          Value next =
              arith::SelectOp::create(body, loc, active, update, acc[0]);
          scf::YieldOp::create(body, loc, next);
        });
    g->addToDiffe(op.getSrc(), loop.getResult(0), b);
    return success();
  }
};

static Value transposeMatrix(OpBuilder &b, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int32_t> order;
  for (int i = 0; i < type.getRank(); ++i)
    order.push_back(i);
  std::swap(order[order.size() - 1], order[order.size() - 2]);
  return triton::TransOp::create(b, loc, value, order);
}

static Value convertFloat(OpBuilder &b, Location loc, Value value, Type type) {
  if (value.getType() == type)
    return value;
  auto src = cast<FloatType>(getElementTypeOrSelf(value.getType()));
  auto dst = cast<FloatType>(getElementTypeOrSelf(type));
  if (src.getWidth() < dst.getWidth())
    return arith::ExtFOp::create(b, loc, type, value);
  return arith::TruncFOp::create(b, loc, type, value);
}

struct DotRev
    : ReverseAutoDiffOpInterface::ExternalModel<DotRev, triton::DotOp> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *g) const {
    if (g->isConstantValue(op->getResult(0)))
      return {};
    OpBuilder b(g->getNewFromOriginal(op));
    SmallVector<Value> caches;
    for (unsigned i = 0; i < 2; ++i)
      if (!g->isConstantValue(op->getOperand(i)))
        caches.push_back(g->initAndPushCache(
            g->getNewFromOriginal(op->getOperand(1 - i)), b));
    return caches;
  }
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::DotOp>(orig);
    if (g->isConstantValue(op.getResult()))
      return success();
    Value grad = g->diffe(op.getResult(), b);
    g->zeroDiffe(op.getResult(), b);
    unsigned next = 0;
    for (unsigned i = 0; i < 2; ++i) {
      Value input = op->getOperand(i);
      if (g->isConstantValue(input))
        continue;
      Value other =
          transposeMatrix(b, op.getLoc(), g->popCache(caches[next++], b));
      // Accumulate in the output precision, then cast to the input precision.
      auto accumElem = getElementTypeOrSelf(grad.getType());
      auto otherType = cast<RankedTensorType>(other.getType()).clone(accumElem);
      other = convertFloat(b, op.getLoc(), other, otherType);
      auto accumType = cast<RankedTensorType>(input.getType()).clone(accumElem);
      Value z = zero(b, op.getLoc(), accumType);
      Value result =
          triton::DotOp::create(b, op.getLoc(), accumType,
                                i == 0 ? grad : other, i == 0 ? other : grad, z,
                                getElementTypeOrSelf(input.getType()).isF32()
                                    ? op.getInputPrecision()
                                    : triton::InputPrecision::IEEE,
                                /*maxNumImpreciseAcc=*/0);
      result = convertFloat(b, op.getLoc(), result, input.getType());
      g->addToDiffe(input, result, b);
    }
    if (!g->isConstantValue(op.getC()))
      g->addToDiffe(op.getC(), grad, b);
    return success();
  }
};

enum class ReductionKind { Unsupported, Sum, Product, Extrema };

// Match both the scalar combiner and the value actually yielded.
template <typename OpTy> static ReductionKind classifyCombiner(OpTy op) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1)
    return ReductionKind::Unsupported;
  Block &block = op.getRegion().front();
  if (block.getOperations().size() != 2)
    return ReductionKind::Unsupported;
  Operation &combine = block.front();
  if (combine.getNumOperands() != 2 || combine.getNumResults() != 1 ||
      combine.getOperand(0) != block.getArgument(0) ||
      combine.getOperand(1) != block.getArgument(1) ||
      block.getTerminator()->getOperand(0) != combine.getResult(0))
    return ReductionKind::Unsupported;
  if (isa<arith::AddFOp>(combine))
    return ReductionKind::Sum;
  if (isa<arith::MulFOp>(combine))
    return ReductionKind::Product;
  if (isa<arith::MaxNumFOp, arith::MinNumFOp>(combine))
    return ReductionKind::Extrema;
  return ReductionKind::Unsupported;
}

// At extrema ties use the symmetric subgradient, in both AD modes.
static Value extremaWeights(OpBuilder &b, triton::ReduceOp op, Value input,
                            Value result) {
  auto loc = op.getLoc();
  auto type = cast<RankedTensorType>(input.getType());
  Value expanded = expandReduction(b, loc, result, type, op.getAxis());
  Value matches =
      arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, input, expanded);
  Value weights = arith::UIToFPOp::create(b, loc, type, matches);
  Value count = expandReduction(b, loc, sum(b, loc, weights, op.getAxis()),
                                type, op.getAxis());
  return arith::DivFOp::create(b, loc, weights, count);
}

struct ReduceFwd
    : AutoDiffOpInterface::ExternalModel<ReduceFwd, triton::ReduceOp> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &b,
                                         MGradientUtils *g) const {
    auto op = cast<triton::ReduceOp>(orig);
    if (llvm::all_of(op->getResults(),
                     [&](Value value) { return g->isConstantValue(value); }))
      return success();
    // Preserve the existing forward rule for NaN-propagating extrema.
    // The shared symmetric rule below covers maxnumf/minnumf.
    auto &combine = op.getRegion().front();
    if (combine.getOperations().size() == 2 &&
        isa<arith::MaximumFOp, arith::MinimumFOp>(combine.front())) {
      llvm::SmallDenseSet<unsigned> operands, results;
      for (auto [i, value] : llvm::enumerate(op->getOperands()))
        if (!g->isConstantValue(value))
          operands.insert(i);
      for (auto [i, value] : llvm::enumerate(op->getResults()))
        if (!g->isConstantValue(value))
          results.insert(i);
      return mlir::enzyme::detail::controlFlowForwardHandler(orig, b, g,
                                                             operands, results);
    }
    auto kind = classifyCombiner(op);
    if (kind == ReductionKind::Unsupported || kind == ReductionKind::Product)
      return op.emitError(
          "autodiff supports single-input addf/maxnumf/minnumf reductions");
    // Cloning reserves shadow block arguments and placeholders for all
    // active values. The primal combiner stays unchanged: its derivative is
    // built separately below, so discard those unused reservations.
    auto primal = cast<triton::ReduceOp>(g->getNewFromOriginal(op));
    auto &body = op.getRegion().front();
    for (Operation &nested : body) {
      for (Value result : nested.getResults()) {
        if (Value shadow = g->invertedPointers.lookupOrNull(result)) {
          g->invertedPointers.erase(result);
          g->erase(shadow.getDefiningOp());
        }
      }
    }
    llvm::BitVector erase(primal.getRegion().front().getNumArguments());
    for (BlockArgument arg : body.getArguments()) {
      if (auto shadow = dyn_cast_or_null<BlockArgument>(
              g->invertedPointers.lookupOrNull(arg))) {
        erase.set(shadow.getArgNumber());
        g->invertedPointers.erase(arg);
      }
    }
    primal.getRegion().front().eraseArguments(erase);
    // Extrema weights depend on the primal reduction result.
    b.setInsertionPointAfter(primal);
    Value grad = tangent(op.getOperand(0), b, g);
    if (kind == ReductionKind::Extrema) {
      Value weights =
          extremaWeights(b, op, g->getNewFromOriginal(op.getOperand(0)),
                         g->getNewFromOriginal(op->getResult(0)));
      grad = arith::MulFOp::create(b, op.getLoc(), weights, grad);
    }
    g->setDiffe(op->getResult(0), sum(b, op.getLoc(), grad, op.getAxis()), b);
    return success();
  }
};

// Scan a pair holding the product of a segment and its product excluding
// the last element. Concatenation (p, a) * (q, b) = (p*q, p*b) is associative.
// Each singleton starts with (x, 1), making the second result exclusive.
static Value exclusiveProduct(OpBuilder &b, Location loc, Value input,
                              unsigned axis, bool reverse) {
  Value one = arith::ConstantOp::create(b, loc, b.getOneAttr(input.getType()));
  auto scan =
      triton::ScanOp::create(b, loc, ValueRange{input, one}, axis, reverse);
  auto *block = new Block();
  scan.getRegion().push_back(block);
  Type elem = getElementTypeOrSelf(input);
  block->addArguments({elem, elem, elem, elem}, {loc, loc, loc, loc});
  OpBuilder body = OpBuilder::atBlockBegin(block);
  Value p = block->getArgument(0);
  Value product = arith::MulFOp::create(body, loc, p, block->getArgument(2));
  Value exclusive = arith::MulFOp::create(body, loc, p, block->getArgument(3));
  triton::ScanReturnOp::create(body, loc, ValueRange{product, exclusive});
  return scan->getResult(1);
}

struct ReduceRev
    : ReverseAutoDiffOpInterface::ExternalModel<ReduceRev, triton::ReduceOp> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<triton::ReduceOp>(orig);
    auto kind = classifyCombiner(op);
    if (kind == ReductionKind::Unsupported || kind == ReductionKind::Sum ||
        g->isConstantValue(op->getResult(0)))
      return {};
    OpBuilder b(g->getNewFromOriginal(op));
    b.setInsertionPointAfter(g->getNewFromOriginal(op));
    SmallVector<Value> caches{
        g->initAndPushCache(g->getNewFromOriginal(op.getOperand(0)), b)};
    if (kind == ReductionKind::Extrema)
      caches.push_back(
          g->initAndPushCache(g->getNewFromOriginal(op->getResult(0)), b));
    return caches;
  }
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::ReduceOp>(orig);
    if (llvm::all_of(op->getResults(),
                     [&](Value value) { return g->isConstantValue(value); }))
      return success();
    auto kind = classifyCombiner(op);
    if (kind == ReductionKind::Unsupported)
      return op.emitError("reverse mode supports single-input "
                          "addf/mulf/maxnumf/minnumf reductions");
    Value grad = g->diffe(op->getResult(0), b);
    g->zeroDiffe(op->getResult(0), b);
    auto type = cast<RankedTensorType>(op.getOperand(0).getType());
    grad = expandReduction(b, op.getLoc(), grad, type, op.getAxis());
    if (kind == ReductionKind::Product) {
      // The derivative at i is the product of every other element. Avoid
      // division by x[i], which fails at zeros and when the total underflows.
      Value input = g->popCache(caches[0], b);
      Value prefix =
          exclusiveProduct(b, op.getLoc(), input, op.getAxis(), false);
      Value suffix =
          exclusiveProduct(b, op.getLoc(), input, op.getAxis(), true);
      Value weights = arith::MulFOp::create(b, op.getLoc(), prefix, suffix);
      grad = arith::MulFOp::create(b, op.getLoc(), weights, grad);
    } else if (kind == ReductionKind::Extrema) {
      Value input = g->popCache(caches[0], b);
      Value result = g->popCache(caches[1], b);
      Value weights = extremaWeights(b, op, input, result);
      grad = arith::MulFOp::create(b, op.getLoc(), weights, grad);
    }
    g->addToDiffe(op.getOperand(0), grad, b);
    return success();
  }
};

// With y_i = y_{i-1} * x_i, the accumulated seed is
// a_i = dy_i + x_{i+1} * a_{i+1}, and dx_i = a_i * y_{i-1}.
// Scan in the opposite direction, summarizing each segment as (p, x, a):
// p is its product excluding the last element, x is its last element and
// a is the accumulated seed at that element. Concatenating segments then
// needs only products and addition, including at zeros.
static Value productScanAdjoint(OpBuilder &b, Location loc, Value x, Value seed,
                                unsigned axis, bool reverse) {
  Value one = arith::ConstantOp::create(b, loc, b.getOneAttr(x.getType()));
  auto scan =
      triton::ScanOp::create(b, loc, ValueRange{one, x, seed}, axis, !reverse);
  auto *block = new Block();
  scan.getRegion().push_back(block);
  Type elem = getElementTypeOrSelf(x);
  block->addArguments({elem, elem, elem, elem, elem, elem},
                      {loc, loc, loc, loc, loc, loc});
  OpBuilder body = OpBuilder::atBlockBegin(block);
  auto args = block->getArguments();
  Value factor = arith::MulFOp::create(body, loc, args[1], args[3]);
  Value product = arith::MulFOp::create(body, loc, args[0], factor);
  Value propagated = arith::MulFOp::create(body, loc, args[2], factor);
  Value total = arith::AddFOp::create(body, loc, args[5], propagated);
  triton::ScanReturnOp::create(body, loc, ValueRange{product, args[4], total});
  Value prefix = exclusiveProduct(b, loc, x, axis, reverse);
  return arith::MulFOp::create(b, loc, prefix, scan->getResult(2));
}

struct ScanRev
    : ReverseAutoDiffOpInterface::ExternalModel<ScanRev, triton::ScanOp> {
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *g) const {
    auto op = cast<triton::ScanOp>(orig);
    if (classifyCombiner(op) != ReductionKind::Product ||
        g->isConstantValue(op->getResult(0)))
      return {};
    OpBuilder b(g->getNewFromOriginal(orig));
    return {g->initAndPushCache(g->getNewFromOriginal(op.getOperand(0)), b)};
  }

  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &b,
                                         MGradientUtilsReverse *g,
                                         SmallVector<Value> caches) const {
    auto op = cast<triton::ScanOp>(orig);
    if (llvm::all_of(op->getResults(),
                     [&](Value value) { return g->isConstantValue(value); }))
      return success();
    auto kind = classifyCombiner(op);
    if (kind != ReductionKind::Sum && kind != ReductionKind::Product)
      return op.emitError(
          "reverse autodiff supports single-input addf/mulf scans");

    Value seed = g->diffe(op->getResult(0), b);
    g->zeroDiffe(op->getResult(0), b);
    Value grad;
    if (kind == ReductionKind::Sum) {
      // The transpose of an inclusive prefix sum is an inclusive suffix sum.
      auto scan = cast<triton::ScanOp>(cloneWithOperands(orig, b, seed));
      scan.setReverse(!op.getReverse());
      grad = scan->getResult(0);
    } else {
      Value x = g->popCache(caches.front(), b);
      grad = productScanAdjoint(b, op.getLoc(), x, seed, op.getAxis(),
                                op.getReverse());
    }
    if (!g->isConstantValue(op.getOperand(0)))
      g->addToDiffe(op.getOperand(0), grad, b);
    return success();
  }
};

/// Control flow interface for Triton ReduceOp (needed for max/min)
class AutoDiffTritonReduceCF
    : public ControlFlowAutoDiffOpInterface::ExternalModel<
          AutoDiffTritonReduceCF, triton::ReduceOp> {
public:
  Operation *createWithShadows(Operation *op, OpBuilder &builder,
                               MGradientUtils *gutils, Operation *original,
                               ValueRange remappedOperands,
                               TypeRange rettys) const {
    auto reduce = cast<triton::ReduceOp>(original);
    auto newOp = builder.create<triton::ReduceOp>(
        original->getLoc(), remappedOperands, reduce.getAxis());
    IRMapping mapping;
    reduce.getCombineOp().cloneInto(&newOp.getCombineOp(), mapping);
    return newOp;
  }
};

} // end anonymous namespace

void mlir::enzyme::registerTritonDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(
      +[](MLIRContext *context, enzymexla::triton_ext::TritonExtDialect *) {
        LogSoftmaxOp::attachInterface<NormalizationFwd<LogSoftmaxOp>,
                                      NormalizationRev<LogSoftmaxOp>>(*context);
        StableSigmoidOp::attachInterface<NormalizationFwd<StableSigmoidOp>,
                                         NormalizationRev<StableSigmoidOp>>(
            *context);
      });
  registry.addExtension(
      +[](MLIRContext *context, triton::gpu::TritonGPUDialect *) {
        triton::gpu::BarrierOp::attachInterface<BarrierEffects, BarrierRev>(
            *context);
      });
  registry.addExtension(+[](MLIRContext *context, triton::TritonDialect *) {
    context->getOrLoadDialect<mlir::gpu::GPUDialect>();
    context->getOrLoadDialect<scf::SCFDialect>();
    // Prefer the mixed-precision pullback to the generated same-type dot rule.
    // The generated forward rule is shared with the forward-mode PR.
    triton::DotOp::attachInterface<DotRev>(*context);
    registerInterfaces(context);
    triton::ExternElementwiseOp::attachInterface<ExternElementwiseRev,
                                                 ExternElementwiseFwd>(
        *context);
    triton::FuncOp::attachInterface<AutoDiffTritonFuncFunctionInterface>(
        *context);
    triton::PointerType::attachInterface<TritonPointerTypeInterface>(*context);
    triton::TensorDescType::attachInterface<TritonTensorDescTypeInterface>(
        *context);
    triton::LoadOp::attachInterface<LoadActivity, LoadFwd,
                                    MemoryRev<triton::LoadOp, true>>(*context);
    triton::AtomicRMWOp::attachInterface<AtomicRMWActivity, AtomicRMWRev>(
        *context);
    triton::StoreOp::attachInterface<MemoryRev<triton::StoreOp, false>>(
        *context);
    triton::DescriptorLoadOp::attachInterface<
        MemoryRev<triton::DescriptorLoadOp, true, true>>(*context);
    triton::DescriptorStoreOp::attachInterface<
        MemoryRev<triton::DescriptorStoreOp, false, true>>(*context);
    triton::ReduceOp::attachInterface<ReduceFwd, ReduceRev,
                                      AutoDiffTritonReduceCF>(*context);
    triton::ScanOp::attachInterface<ScanRev>(*context);
    triton::GatherOp::attachInterface<GatherRev>(*context);
    triton::AddPtrOp::attachInterface<ShapeRev<triton::AddPtrOp>>(*context);
    triton::MakeTensorDescOp::attachInterface<
        ShapeRev<triton::MakeTensorDescOp>>(*context);
    triton::SplatOp::attachInterface<ShapeRev<triton::SplatOp>>(*context);
    triton::BroadcastOp::attachInterface<ShapeRev<triton::BroadcastOp>>(
        *context);
    triton::ExpandDimsOp::attachInterface<ShapeRev<triton::ExpandDimsOp>>(
        *context);
    triton::ReshapeOp::attachInterface<ShapeRev<triton::ReshapeOp>>(*context);
    triton::TransOp::attachInterface<ShapeRev<triton::TransOp>>(*context);
    triton::JoinOp::attachInterface<PairRev<triton::JoinOp>>(*context);
    triton::SplitOp::attachInterface<PairRev<triton::SplitOp>>(*context);
  });
}

#else

#include "mlir/IR/DialectRegistry.h"

namespace mlir {
namespace enzyme {
void registerTritonDialectAutoDiffInterface(DialectRegistry &registry) {}
} // namespace enzyme
} // namespace mlir

#endif
