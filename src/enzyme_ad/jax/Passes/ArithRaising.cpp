//===- ArithRaising.cpp - Raise to Arith dialect --------------------------- //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// This file implements a pass to raise operations to arith dialect.
//
//===---------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"

#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_ARITHRAISINGPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

namespace {

// isnan %a -> and(not(is_finite %a), not(is_inf %a))
//
// Emitted inline instead of creating a math::IsNaNOp for RaiseIsNaN to pick up:
// the pass is a single walk, so ops created by a pattern are never revisited.
static Value emitIsNaN(OpBuilder &builder, Location loc, Value val) {
  return stablehlo::CompareOp::create(builder, loc, val, val,
                                      stablehlo::ComparisonDirection::NE,
                                      stablehlo::ComparisonType::FLOAT);
}

template <typename SrcOp, typename StableHLOOp, typename MHLOOp>
struct RaiseBinary : public OpRewritePattern<SrcOp> {
  RaiseBinary(bool useStablehlo, MLIRContext *context,
              PatternBenefit benefit = 1)
      : OpRewritePattern<SrcOp>(context, benefit), useStablehlo(useStablehlo) {}

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op->getResult(0).getType()))
      return failure();

    if (useStablehlo)
      rewriter.replaceOpWithNewOp<StableHLOOp>(op, op->getOperand(0),
                                               op->getOperand(1));
    else
      rewriter.replaceOpWithNewOp<MHLOOp>(op, op->getOperand(0),
                                          op->getOperand(1));
    return success();
  }

  bool useStablehlo;
};

template <typename SrcOp, typename StableHLOOp, typename MHLOOp>
struct RaiseUnsignedBinary : public OpRewritePattern<SrcOp> {
  RaiseUnsignedBinary(bool useStablehlo, MLIRContext *context,
                      PatternBenefit benefit = 1)
      : OpRewritePattern<SrcOp>(context, benefit), useStablehlo(useStablehlo) {}

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();
    auto elemType = dyn_cast<IntegerType>(resultType.getElementType());
    if (!elemType)
      return failure();

    Location loc = op.getLoc();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    unsigned width = elemType.getWidth();
    if (width == 1) {
      if constexpr (std::is_same_v<SrcOp, arith::DivUIOp>) {
        // Unsigned i1 division by 1 is identity (division by 0 is UB).
        rewriter.replaceOp(op, lhs);
        return success();
      } else if constexpr (std::is_same_v<SrcOp, arith::RemUIOp>) {
        // Unsigned i1 remainder mod 1 is 0 (mod 0 is UB).
        if (useStablehlo)
          rewriter.replaceOpWithNewOp<stablehlo::XorOp>(op, lhs, lhs);
        else
          rewriter.replaceOpWithNewOp<mhlo::XorOp>(op, lhs, lhs);
        return success();
      } else {
        // StableHLO/MHLO treat i1 as unsigned PRED (false < true).
        if (useStablehlo)
          rewriter.replaceOpWithNewOp<StableHLOOp>(op, lhs, rhs);
        else
          rewriter.replaceOpWithNewOp<MHLOOp>(op, lhs, rhs);
        return success();
      }
    }

    if (!llvm::is_contained({2u, 4u, 8u, 16u, 32u, 64u}, width))
      return failure();

    // When both operands are provably in [0, 2^(w-1) - 1], signed and unsigned
    // div/rem/max/min produce identical bits without bitcast_convert wrappers.
    if (getProvableIntegerRange(lhs).first.isNonNegative() &&
        getProvableIntegerRange(rhs).first.isNonNegative()) {
      if (useStablehlo)
        rewriter.replaceOpWithNewOp<StableHLOOp>(op, lhs, rhs);
      else
        rewriter.replaceOpWithNewOp<MHLOOp>(op, lhs, rhs);
      return success();
    }

    auto unsignedElemType =
        IntegerType::get(rewriter.getContext(), width, IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        resultType.getShape(), unsignedElemType, resultType.getEncoding());
    if (useStablehlo) {
      Value uLhs =
          stablehlo::BitcastConvertOp::create(rewriter, loc, unsignedType, lhs);
      Value uRhs = (rhs == lhs) ? uLhs
                                : stablehlo::BitcastConvertOp::create(
                                      rewriter, loc, unsignedType, rhs)
                                      .getResult();
      Value uRes = StableHLOOp::create(rewriter, loc, uLhs, uRhs);
      rewriter.replaceOpWithNewOp<stablehlo::BitcastConvertOp>(op, resultType,
                                                               uRes);
    } else {
      Value uLhs =
          mhlo::BitcastConvertOp::create(rewriter, loc, unsignedType, lhs);
      Value uRhs =
          (rhs == lhs)
              ? uLhs
              : mhlo::BitcastConvertOp::create(rewriter, loc, unsignedType, rhs)
                    .getResult();
      Value uRes = MHLOOp::create(rewriter, loc, uLhs, uRhs);
      rewriter.replaceOpWithNewOp<mhlo::BitcastConvertOp>(op, resultType, uRes);
    }
    return success();
  }

  bool useStablehlo;
};

template <typename SrcOp, typename StableHLOOp, typename MHLOOp>
struct RaiseUnary : public OpRewritePattern<SrcOp> {
  RaiseUnary(bool useStablehlo, MLIRContext *context,
             PatternBenefit benefit = 1)
      : OpRewritePattern<SrcOp>(context, benefit), useStablehlo(useStablehlo) {}

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()))
      return failure();

    if (useStablehlo)
      rewriter.replaceOpWithNewOp<StableHLOOp>(op, op->getOperand(0));
    else
      rewriter.replaceOpWithNewOp<MHLOOp>(op, op->getOperand(0));
    return success();
  }

  bool useStablehlo;
};

// Cast-like arith ops whose raised form is just a stablehlo.convert to the
// result type.
template <typename SrcOp>
struct RaiseToConvert : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!ty)
      return failure();

    // stablehlo.convert reads i1 as boolean (true -> 1), but a sign
    // extension of i1 means true -> -1: negate the boolean's conversion.
    if (std::is_same_v<SrcOp, arith::ExtSIOp> &&
        cast<RankedTensorType>(op.getIn().getType())
            .getElementType()
            .isInteger(1)) {
      Value conv =
          stablehlo::ConvertOp::create(rewriter, op.getLoc(), ty, op.getIn());
      rewriter.replaceOpWithNewOp<stablehlo::NegOp>(op, conv);
      return success();
    }

    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, ty, op.getIn());
    return success();
  }
};

struct RaiseExtUI : public OpRewritePattern<arith::ExtUIOp> {
  using OpRewritePattern<arith::ExtUIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ExtUIOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();

    auto inputType = cast<RankedTensorType>(op.getIn().getType());
    auto elementType = cast<IntegerType>(inputType.getElementType());
    if (elementType.getWidth() == 1) {
      // StableHLO treats i1 as a boolean and converts true to 1.
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        op.getIn());
      return success();
    }

    auto unsignedElementType = IntegerType::get(
        rewriter.getContext(), elementType.getWidth(), IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        inputType.getShape(), unsignedElementType, inputType.getEncoding());
    Value unsignedInput = stablehlo::BitcastConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedInput);
    return success();
  }
};

struct RaiseBitcast : public OpRewritePattern<arith::BitcastOp> {
  using OpRewritePattern<arith::BitcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!ty)
      return failure();

    size_t outSize =
        cast<AutoDiffTypeInterface>(ty.getElementType()).getApproxSize();
    size_t inSize =
        cast<AutoDiffTypeInterface>(
            cast<RankedTensorType>(op.getOperand().getType()).getElementType())
            .getApproxSize();

    Value res;
    if (outSize == inSize) {
      res = stablehlo::BitcastConvertOp::create(rewriter, op.getLoc(), ty,
                                                op.getIn());
    } else if (outSize < inSize) {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(inSize / outSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= inSize / outSize;
      }
      res = stablehlo::BitcastConvertOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(dims2, ty.getElementType()), op.getIn());
      bool anyDynamic = false;
      for (auto idx : dims2) {
        if (idx == ShapedType::kDynamic) {
          anyDynamic = true;
          break;
        }
      }
      if (anyDynamic) {
        SmallVector<Value> vals;
        for (size_t i = 0; i < ty.getShape().size(); i++) {
          auto val = stablehlo::GetDimensionSizeOp::create(
              rewriter, op.getLoc(), op.getIn(), i);
          Value vval = val;
          if (i == ty.getShape().size() - 1) {
            auto cst = stablehlo::ConstantOp::create(
                rewriter, op.getLoc(), val.getType(),
                cast<ElementsAttr>(makeAttr(val.getType(), inSize / outSize)));
            vval = stablehlo::MulOp::create(rewriter, op.getLoc(), vval, cst);
          }
          vval = stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get({1}, val.getType().getElementType()), vval);
          vals.push_back(vval);
        }

        auto idxs =
            stablehlo::ConcatenateOp::create(rewriter, op.getLoc(), vals, 0);
        res = stablehlo::DynamicReshapeOp::create(rewriter, op.getLoc(), ty,
                                                  res, idxs);
      } else {
        res = stablehlo::ReshapeOp::create(rewriter, op.getLoc(), ty, res);
      }
    } else {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(outSize / inSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= outSize / inSize;
      }
      res = stablehlo::ReshapeOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(
              dims2, cast<RankedTensorType>(op.getOperand().getType())
                         .getElementType()),
          op.getIn());
      res = stablehlo::BitcastConvertOp::create(rewriter, op.getLoc(), ty, res);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct RaiseSinCos : public OpRewritePattern<math::SincosOp> {
  using OpRewritePattern<math::SincosOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::SincosOp op,
                                PatternRewriter &rewriter) const override {

    Value x = op.getOperand();
    if (!isa<RankedTensorType>(x.getType()))
      return failure();

    auto loc = op.getLoc();
    auto sin = stablehlo::SineOp::create(rewriter, loc, op.getOperand());
    auto cos = stablehlo::CosineOp::create(rewriter, loc, op.getOperand());
    rewriter.replaceOp(op, {sin, cos});

    return success();
  }
};

// fmuladd only permits fusing, so the separate mul+add is a valid raising.
template <typename SrcOp> struct RaiseMulAdd : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp fma,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(fma.getResult().getType()))
      return failure();

    auto res = stablehlo::MulOp::create(rewriter, fma.getLoc(),
                                        fma.getOperand(0), fma.getOperand(1));
    rewriter.replaceOpWithNewOp<stablehlo::AddOp>(fma, res, fma.getOperand(2));
    return success();
  }
};

struct RaiseFma : public OpRewritePattern<math::FmaOp> {
  using OpRewritePattern<math::FmaOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {

    Value x = op.getResult();
    if (!isa<RankedTensorType>(x.getType()))
      return failure();
    auto res = stablehlo::FmaOp::create(rewriter, op.getLoc(), op.getOperand(0),
                                        op.getOperand(1), op.getOperand(2));

    rewriter.replaceOp(op, res);
    return success();
  }
};

struct RaiseCopySign : public OpRewritePattern<math::CopySignOp> {
  using OpRewritePattern<math::CopySignOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::CopySignOp copySignOp,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(copySignOp.getResult().getType());
    if (!ty)
      return failure();

    // The copysign returns a value with the magnitude of the first operand
    // and the sign of the second operand.
    auto loc = copySignOp.getLoc();
    Value val = copySignOp.getLhs();
    Value sign = copySignOp.getRhs();
    Attribute constAttr = FloatAttr::get(ty.getElementType(), 0);
    Value zero = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value signPositive = stablehlo::CompareOp::create(
        rewriter, loc, sign, zero, stablehlo::ComparisonDirection::GE);
    Value valPositive = stablehlo::CompareOp::create(
        rewriter, loc, val, zero, stablehlo::ComparisonDirection::GE);
    Value notSameSign =
        stablehlo::XorOp::create(rewriter, loc, signPositive, valPositive);
    Value negVal = stablehlo::NegOp::create(rewriter, loc, val);

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(copySignOp, notSameSign,
                                                     negVal, val);
    return success();
  }
};

struct RaiseTruncOp : public OpRewritePattern<math::TruncOp> {
  using OpRewritePattern<math::TruncOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::TruncOp truncOp,
                                PatternRewriter &rewriter) const override {
    // trunc(x) rounds towards zero: select(x >= 0, floor(x), ceil(x)).
    auto ty = dyn_cast<RankedTensorType>(truncOp.getResult().getType());
    if (!ty)
      return failure();

    auto loc = truncOp.getLoc();
    Value val = truncOp.getOperand();
    Attribute constAttr = FloatAttr::get(ty.getElementType(), 0);
    Value zero = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value isNonNegative = stablehlo::CompareOp::create(
        rewriter, loc, val, zero, stablehlo::ComparisonDirection::GE);
    Value flr = stablehlo::FloorOp::create(rewriter, loc, val);
    Value cl = stablehlo::CeilOp::create(rewriter, loc, val);

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(truncOp, isNonNegative,
                                                     flr, cl);
    return success();
  }
};

// stablehlo has natural and base-2 logarithms and exponentials but no base-10
// form, so math.log10 is rescaled onto the natural one. The libdevice raising
// hands us math.log10 for __nv_log10, so without this it reaches XLA export
// unraised. math.log2 and math.exp2 raise directly to stablehlo.log2 and
// stablehlo.exp2 (see the RaiseUnary list below).
struct RaiseLog10 : public OpRewritePattern<math::Log10Op> {
  using OpRewritePattern<math::Log10Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::Log10Op log10Op,
                                PatternRewriter &rewriter) const override {
    // log10(x) -> log(x) * (1 / ln(10))
    auto ty = dyn_cast<RankedTensorType>(log10Op.getResult().getType());
    if (!ty || !isa<FloatType>(ty.getElementType()))
      return failure();

    auto loc = log10Op.getLoc();
    // 1 / ln(10)
    Attribute constAttr =
        FloatAttr::get(ty.getElementType(), 0.43429448190325182765);
    Value scale = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value log = stablehlo::LogOp::create(rewriter, loc, log10Op.getOperand());

    rewriter.replaceOpWithNewOp<stablehlo::MulOp>(log10Op, log, scale);
    return success();
  }
};

struct RaiseMaxNumF : public OpRewritePattern<arith::MaxNumFOp> {
  using OpRewritePattern<arith::MaxNumFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MaxNumFOp maxOp,
                                PatternRewriter &rewriter) const override {
    // maxnumf %a,%b -> select(isnan(%a), %b, max(%a, %b))
    if (!isa<RankedTensorType>(maxOp.getResult().getType()))
      return failure();

    Value isLhsNaN = emitIsNaN(rewriter, maxOp.getLoc(), maxOp.getLhs());
    Value max = stablehlo::MaxOp::create(rewriter, maxOp.getLoc(),
                                         maxOp.getLhs(), maxOp.getRhs());
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(maxOp, isLhsNaN,
                                                     maxOp.getRhs(), max);
    return success();
  }
};

struct RaiseMinNumF : public OpRewritePattern<arith::MinNumFOp> {
  using OpRewritePattern<arith::MinNumFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MinNumFOp minOp,
                                PatternRewriter &rewriter) const override {
    // minnumf %a,%b -> select(isnan(%a), %b, min(%a, %b))
    if (!isa<RankedTensorType>(minOp.getResult().getType()))
      return failure();

    Value isLhsNaN = emitIsNaN(rewriter, minOp.getLoc(), minOp.getLhs());
    Value min = stablehlo::MinOp::create(rewriter, minOp.getLoc(),
                                         minOp.getLhs(), minOp.getRhs());
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(minOp, isLhsNaN,
                                                     minOp.getRhs(), min);
    return success();
  }
};

struct RaiseIsNaN : public OpRewritePattern<math::IsNaNOp> {
  using OpRewritePattern<math::IsNaNOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::IsNaNOp nanOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(nanOp.getResult().getType()))
      return failure();

    rewriter.replaceOp(nanOp,
                       emitIsNaN(rewriter, nanOp.getLoc(), nanOp.getOperand()));
    return success();
  }
};

struct RaiseConj : public OpRewritePattern<complex::ConjOp> {
  using OpRewritePattern<complex::ConjOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(complex::ConjOp conjOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(conjOp->getResultTypes()[0]))
      return failure();

    rewriter.replaceOpWithNewOp<chlo::ConjOp>(conjOp, conjOp->getOperand(0));
    return success();
  }
};

struct RaiseConstant : public OpRewritePattern<arith::ConstantOp> {
  using OpRewritePattern<arith::ConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ConstantOp constOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(constOp.getType()))
      return failure();

    auto valueAttr = constOp.getValueAttr();
    if (!isa<ElementsAttr>(valueAttr))
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(constOp, valueAttr);
    return success();
  }
};

struct RaiseFPToSI : public OpRewritePattern<arith::FPToSIOp> {
  using OpRewritePattern<arith::FPToSIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::FPToSIOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op->getResultTypes()[0]))
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(
        op, op->getOperand(0),
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType());
    return success();
  }
};

static bool isSupportedStablehloFloatType(Type type) {
  return isa<Float4E2M1FNType, Float6E2M3FNType, Float6E3M2FNType,
             Float8E3M4Type, Float8E4M3Type, Float8E4M3FNType,
             Float8E4M3FNUZType, Float8E4M3B11FNUZType, Float8E5M2Type,
             Float8E5M2FNUZType, Float8E5M3FNUType, Float8E8M0FNUType,
             Float16Type, BFloat16Type, Float32Type, Float64Type>(type);
}

struct RaiseFPToUI : public OpRewritePattern<arith::FPToUIOp> {
  using OpRewritePattern<arith::FPToUIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::FPToUIOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    auto inputType = dyn_cast<RankedTensorType>(op.getIn().getType());
    if (!resultType || !inputType ||
        !isSupportedStablehloFloatType(inputType.getElementType()))
      return failure();
    auto elementType = cast<IntegerType>(resultType.getElementType());
    unsigned width = elementType.getWidth();
    if (!llvm::is_contained({1u, 2u, 4u, 8u, 16u, 32u, 64u}, width))
      return failure();

    // stablehlo.convert to i1 tests whether the float is non-zero (0.5 -> 1),
    // whereas arith.fptoui truncates toward zero first (0.5 -> 0).
    if (width == 1) {
      auto ui8Type = RankedTensorType::get(
          resultType.getShape(),
          IntegerType::get(rewriter.getContext(), 8, IntegerType::Unsigned),
          resultType.getEncoding());
      Value truncated = stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                     ui8Type, op.getIn());
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        truncated);
      return success();
    }

    auto unsignedElementType =
        IntegerType::get(rewriter.getContext(), width, IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        resultType.getShape(), unsignedElementType, resultType.getEncoding());
    Value unsignedResult = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedResult);
    return success();
  }
};

struct RaiseSIToFP : public OpRewritePattern<arith::SIToFPOp> {
  using OpRewritePattern<arith::SIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op->getResultTypes()[0]))
      return failure();

    Value newOp = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op->getOperand(0),
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType());
    if (cast<RankedTensorType>(op.getOperand().getType())
            .getElementType()
            .isInteger(1)) {
      newOp = stablehlo::NegOp::create(rewriter, op.getLoc(), newOp);
    }
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct RaiseUIToFP : public OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern<arith::UIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();
    auto inputType = cast<RankedTensorType>(op.getIn().getType());
    auto elementType = cast<IntegerType>(inputType.getElementType());

    // stablehlo.convert reads a signless integer as signed. That is the
    // unsigned conversion for i1 (StableHLO treats it as a boolean, true -> 1)
    // and for an operand the nneg flag promises has its sign bit clear.
    if (elementType.getWidth() == 1 || op.getNonNeg()) {
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        op.getIn());
      return success();
    }

    // Otherwise reinterpret the bits as unsigned first, as RaiseExtUI does.
    auto unsignedElementType = IntegerType::get(
        rewriter.getContext(), elementType.getWidth(), IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        inputType.getShape(), unsignedElementType, inputType.getEncoding());
    Value unsignedInput = stablehlo::BitcastConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedInput);
    return success();
  }
};

struct RaiseBroadcast : public OpRewritePattern<enzyme::BroadcastOp> {
  RaiseBroadcast(bool useStablehlo, MLIRContext *context,
                 PatternBenefit benefit = 1)
      : OpRewritePattern<enzyme::BroadcastOp>(context, benefit),
        useStablehlo(useStablehlo) {}

  LogicalResult matchAndRewrite(enzyme::BroadcastOp broadcastOp,
                                PatternRewriter &rewriter) const override {
    assert(useStablehlo);
    SmallVector<int64_t> broadcastDims;
    auto shape = cast<TensorType>(broadcastOp.getInput().getType()).getShape();
    broadcastDims.reserve(shape.size());
    for (auto en : llvm::enumerate(shape)) {
      // original dimensions end up one further because the batch dimension
      // is prepended:
      broadcastDims.push_back(en.index() + 1);
    }
    rewriter.replaceOpWithNewOp<stablehlo::BroadcastInDimOp>(
        broadcastOp, broadcastOp.getType(), broadcastOp.getInput(),
        rewriter.getDenseI64ArrayAttr(broadcastDims));
    return success();
  }

  bool useStablehlo;
};

struct RaiseTranspose : public OpRewritePattern<enzyme::TransposeOp> {
  using OpRewritePattern<enzyme::TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<stablehlo::TransposeOp>(
        op, op.getType(), op.getInput(), op.getPermutation());
    return success();
  }
};

struct RaiseSelect : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern<arith::SelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp selectOp,
                                PatternRewriter &rewriter) const override {
    if (llvm::any_of(selectOp->getOperandTypes(),
                     [](Type ty) { return !isa<RankedTensorType>(ty); }))
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        selectOp, selectOp.getType(), selectOp.getCondition(),
        selectOp.getTrueValue(), selectOp.getFalseValue());
    return success();
  }
};

struct RaiseCmpI : public OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern<arith::CmpIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp cmpOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<TensorType>(cmpOp.getType()))
      return failure();

    auto operandType =
        dyn_cast<RankedTensorType>(cmpOp.getOperand(0).getType());
    if (!operandType)
      return failure();

    auto predicate = cmpOp.getPredicate();
    // Booleans (i1) and unsigned integers lower to PRED/unsigned HLO types,
    // which require an UNSIGNED comparison type regardless of the predicate.
    auto elemType = operandType.getElementType();
    bool unsignedPredicate = isUnsignedPredicate(predicate);
    stablehlo::ComparisonType compType =
        (unsignedPredicate || elemType.isUnsignedInteger() ||
         elemType.isInteger(1))
            ? stablehlo::ComparisonType::UNSIGNED
            : stablehlo::ComparisonType::SIGNED;

    stablehlo::ComparisonDirection direction;
    switch (predicate) {
    case arith::CmpIPredicate::eq:
      direction = stablehlo::ComparisonDirection::EQ;
      break;
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      direction = stablehlo::ComparisonDirection::GT;
      break;
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      direction = stablehlo::ComparisonDirection::GE;
      break;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      direction = stablehlo::ComparisonDirection::LT;
      break;
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      direction = stablehlo::ComparisonDirection::LE;
      break;
    case arith::CmpIPredicate::ne:
      direction = stablehlo::ComparisonDirection::NE;
      break;
    default:
      return failure();
    }

    Value lhs = cmpOp.getOperand(0);
    Value rhs = cmpOp.getOperand(1);
    if (unsignedPredicate &&
        (elemType.isSignlessInteger() || elemType.isSignedInteger())) {
      auto unsignedElemType = IntegerType::get(rewriter.getContext(),
                                               elemType.getIntOrFloatBitWidth(),
                                               IntegerType::Unsigned);
      auto unsignedType =
          RankedTensorType::get(operandType.getShape(), unsignedElemType);
      lhs = stablehlo::ConvertOp::create(rewriter, cmpOp.getLoc(), unsignedType,
                                         lhs);
      rhs = stablehlo::ConvertOp::create(rewriter, cmpOp.getLoc(), unsignedType,
                                         rhs);
    }
    rewriter.replaceOpWithNewOp<stablehlo::CompareOp>(cmpOp, lhs, rhs,
                                                      direction, compType);
    return success();
  }
};

struct RaiseCmpF : public OpRewritePattern<arith::CmpFOp> {
  RaiseCmpF(bool useStablehlo, MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern<arith::CmpFOp>(context, benefit),
        useStablehlo(useStablehlo) {}

  LogicalResult matchAndRewrite(arith::CmpFOp cmpOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<TensorType>(cmpOp.getType()))
      return failure();

    // TODO: check fast math flags?
    if (useStablehlo) {
      stablehlo::ComparisonDirection direction;
      bool negate = false;
      switch (cmpOp.getPredicate()) {
      case arith::CmpFPredicate::UEQ:
      case arith::CmpFPredicate::OEQ:
        direction = stablehlo::ComparisonDirection::EQ;
        break;
      case arith::CmpFPredicate::OGT:
        direction = stablehlo::ComparisonDirection::GT;
        break;
      case arith::CmpFPredicate::OGE:
        direction = stablehlo::ComparisonDirection::GE;
        break;
      case arith::CmpFPredicate::OLT:
        direction = stablehlo::ComparisonDirection::LT;
        break;
      case arith::CmpFPredicate::OLE:
        direction = stablehlo::ComparisonDirection::LE;
        break;
      case arith::CmpFPredicate::UNE:
      case arith::CmpFPredicate::ONE:
        direction = stablehlo::ComparisonDirection::NE;
        break;
      // An unordered comparison is true if an operand is NaN, where every
      // StableHLO inequality is false. Negate the opposite inequality instead.
      case arith::CmpFPredicate::UGT:
        direction = stablehlo::ComparisonDirection::LE;
        negate = true;
        break;
      case arith::CmpFPredicate::UGE:
        direction = stablehlo::ComparisonDirection::LT;
        negate = true;
        break;
      case arith::CmpFPredicate::ULT:
        direction = stablehlo::ComparisonDirection::GE;
        negate = true;
        break;
      case arith::CmpFPredicate::ULE:
        direction = stablehlo::ComparisonDirection::GT;
        negate = true;
        break;
      case arith::CmpFPredicate::UNO: {
        Value isNaNLHS = emitIsNaN(rewriter, cmpOp.getLoc(), cmpOp.getLhs());
        if (cmpOp.getLhs() == cmpOp.getRhs())
          rewriter.replaceAllUsesWith(cmpOp.getResult(), isNaNLHS);
        else {
          Value isNaNRHS = emitIsNaN(rewriter, cmpOp.getLoc(), cmpOp.getRhs());
          rewriter.replaceOpWithNewOp<stablehlo::OrOp>(cmpOp, isNaNLHS,
                                                       isNaNRHS);
        }
        return success();
      }
      default:
        return failure();
      }
      Value compare = stablehlo::CompareOp::create(
          rewriter, cmpOp.getLoc(), cmpOp.getLhs(), cmpOp.getRhs(), direction,
          stablehlo::ComparisonType::FLOAT);
      if (negate)
        compare = stablehlo::NotOp::create(rewriter, cmpOp.getLoc(), compare);
      rewriter.replaceOp(cmpOp, compare);
    } else {
      mhlo::ComparisonDirection direction;
      switch (cmpOp.getPredicate()) {
      case arith::CmpFPredicate::OEQ:
        direction = mhlo::ComparisonDirection::EQ;
        break;
      case arith::CmpFPredicate::OGT:
        direction = mhlo::ComparisonDirection::GT;
        break;
      case arith::CmpFPredicate::OGE:
        direction = mhlo::ComparisonDirection::GE;
        break;
      case arith::CmpFPredicate::OLT:
        direction = mhlo::ComparisonDirection::LT;
        break;
      case arith::CmpFPredicate::OLE:
        direction = mhlo::ComparisonDirection::LE;
        break;
      case arith::CmpFPredicate::ONE:
        direction = mhlo::ComparisonDirection::NE;
        break;
      default:
        return failure();
      }
      rewriter.replaceOpWithNewOp<mhlo::CompareOp>(
          cmpOp, cmpOp->getOperand(0), cmpOp->getOperand(1), direction);
    }
    return success();
  }

  bool useStablehlo;
};

struct ArithRaisingPass
    : public enzyme::impl::ArithRaisingPassBase<ArithRaisingPass> {
  using ArithRaisingPassBase::ArithRaisingPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    auto *context = patterns.getContext();

    // Ops with both a stablehlo and an mhlo raising.
    // clang-format off
    patterns.add<
        RaiseBinary<arith::AddFOp,     stablehlo::AddOp,       mhlo::AddOp>,
        RaiseBinary<arith::AddIOp,     stablehlo::AddOp,       mhlo::AddOp>,
        RaiseBinary<arith::SubFOp,     stablehlo::SubtractOp,  mhlo::SubtractOp>,
        RaiseBinary<arith::SubIOp,     stablehlo::SubtractOp,  mhlo::SubtractOp>,
        RaiseBinary<arith::MulFOp,     stablehlo::MulOp,       mhlo::MulOp>,
        RaiseBinary<arith::MulIOp,     stablehlo::MulOp,       mhlo::MulOp>,
        RaiseBinary<arith::DivFOp,     stablehlo::DivOp,       mhlo::DivOp>,
        RaiseBinary<arith::DivSIOp,    stablehlo::DivOp,       mhlo::DivOp>,
        RaiseUnsignedBinary<arith::DivUIOp, stablehlo::DivOp,  mhlo::DivOp>,
        RaiseBinary<arith::MaximumFOp, stablehlo::MaxOp,       mhlo::MaxOp>,
        RaiseBinary<arith::MaxSIOp,    stablehlo::MaxOp,       mhlo::MaxOp>,
        RaiseUnsignedBinary<arith::MaxUIOp, stablehlo::MaxOp,  mhlo::MaxOp>,
        RaiseBinary<arith::MinimumFOp, stablehlo::MinOp,       mhlo::MinOp>,
        RaiseBinary<arith::MinSIOp,    stablehlo::MinOp,       mhlo::MinOp>,
        RaiseUnsignedBinary<arith::MinUIOp, stablehlo::MinOp,  mhlo::MinOp>,
        RaiseBinary<complex::AddOp,    stablehlo::AddOp,       mhlo::AddOp>,
        RaiseBinary<arith::AndIOp,     stablehlo::AndOp,       mhlo::AndOp>,
        RaiseBinary<arith::OrIOp,      stablehlo::OrOp,        mhlo::OrOp>,
        RaiseBinary<arith::XOrIOp,     stablehlo::XorOp,       mhlo::XorOp>,
        RaiseBinary<math::PowFOp,      stablehlo::PowOp,       mhlo::PowOp>,
        RaiseBinary<arith::RemFOp,     stablehlo::RemOp,       mhlo::RemOp>,
        RaiseBinary<arith::RemSIOp,    stablehlo::RemOp,       mhlo::RemOp>,
        RaiseUnsignedBinary<arith::RemUIOp, stablehlo::RemOp,  mhlo::RemOp>,
        RaiseBinary<arith::ShLIOp,     stablehlo::ShiftLeftOp, mhlo::ShiftLeftOp>,
        RaiseBinary<arith::ShRSIOp,    stablehlo::ShiftRightArithmeticOp, mhlo::ShiftRightArithmeticOp>,
        RaiseBinary<arith::ShRUIOp,    stablehlo::ShiftRightLogicalOp, mhlo::ShiftRightLogicalOp>,
        RaiseBinary<math::Atan2Op,     stablehlo::Atan2Op,     mhlo::Atan2Op>,

        RaiseUnary<math::AcosOp,        chlo::AcosOp,          chlo::AcosOp>,
        RaiseUnary<math::AcoshOp,       chlo::AcoshOp,         chlo::AcoshOp>,
        RaiseUnary<math::AsinOp,        chlo::AsinOp,          chlo::AsinOp>,
        RaiseUnary<math::AsinhOp,       chlo::AsinhOp,         chlo::AsinhOp>,
        RaiseUnary<math::AtanOp,        chlo::AtanOp,          chlo::AtanOp>,
        RaiseUnary<math::AtanhOp,       chlo::AtanhOp,         chlo::AtanhOp>,
        RaiseUnary<math::SinOp,         stablehlo::SineOp,     mhlo::SineOp>,
        RaiseUnary<math::SinhOp,        chlo::SinhOp,          chlo::SinhOp>,
        RaiseUnary<math::CosOp,         stablehlo::CosineOp,   mhlo::CosineOp>,
        RaiseUnary<math::CoshOp,        chlo::CoshOp,          chlo::CoshOp>,
        RaiseUnary<math::LogOp,         stablehlo::LogOp,      mhlo::LogOp>,
        RaiseUnary<math::Log1pOp,       stablehlo::Log1pOp,    stablehlo::Log1pOp>,
        RaiseUnary<math::ExpOp,         stablehlo::ExpOp,      mhlo::ExpOp>,
        RaiseUnary<math::ExpM1Op,       stablehlo::Expm1Op,    stablehlo::Expm1Op>,
        RaiseUnary<math::Log2Op,        stablehlo::Log2Op,     mhlo::Log2Op>,
        RaiseUnary<math::Exp2Op,        stablehlo::Exp2Op,     mhlo::Exp2Op>,
        RaiseUnary<math::TanOp,         stablehlo::TanOp,      mhlo::TanOp>,
        RaiseUnary<math::TanhOp,        stablehlo::TanhOp,     stablehlo::TanhOp>,
        RaiseUnary<math::SqrtOp,        stablehlo::SqrtOp,     mhlo::SqrtOp>,
        RaiseUnary<math::RsqrtOp,       stablehlo::RsqrtOp,    mhlo::RsqrtOp>,
        RaiseUnary<math::CbrtOp,        stablehlo::CbrtOp,     mhlo::CbrtOp>,
        RaiseUnary<math::CountLeadingZerosOp, stablehlo::ClzOp, mhlo::ClzOp>,
        RaiseUnary<math::CtPopOp,       stablehlo::PopulationCountOp, mhlo::PopulationCountOp>,
        RaiseUnary<math::AbsFOp,        stablehlo::AbsOp,      mhlo::AbsOp>,
        RaiseUnary<math::AbsIOp,        stablehlo::AbsOp,      mhlo::AbsOp>,
        RaiseUnary<math::IsFiniteOp,    stablehlo::IsFiniteOp, mhlo::IsFiniteOp>,
        RaiseUnary<math::IsInfOp,       chlo::IsInfOp,         chlo::IsInfOp>,
        RaiseUnary<math::CeilOp,        stablehlo::CeilOp,     mhlo::CeilOp>,
        RaiseUnary<math::FloorOp,       stablehlo::FloorOp,    mhlo::FloorOp>,
        RaiseUnary<math::RoundEvenOp,   stablehlo::RoundNearestEvenOp, mhlo::RoundNearestEvenOp>,
        RaiseUnary<math::RoundOp,       stablehlo::RoundOp,    mhlo::RoundOp>,
        RaiseUnary<math::ErfOp,         chlo::ErfOp,           chlo::ErfOp>,
        RaiseUnary<math::ErfcOp,        chlo::ErfcOp,          chlo::ErfcOp>,
        RaiseUnary<arith::NegFOp,       stablehlo::NegOp,      mhlo::NegOp>,
        RaiseUnary<enzymexla::LGammaOp, chlo::LgammaOp,        chlo::LgammaOp>,

        RaiseCmpF,
        RaiseBroadcast>(use_stablehlo, context);
    // clang-format on

    // Ops always raised to chlo, regardless of the option.
    patterns.add<RaiseConj>(context);

    // Ops that only have a stablehlo raising.
    if (use_stablehlo)
      patterns.add<
          RaiseBitcast, RaiseToConvert<arith::ConvertFOp>,
          RaiseToConvert<arith::TruncFOp>, RaiseToConvert<arith::ExtFOp>,
          RaiseExtUI, RaiseToConvert<arith::ExtSIOp>,
          RaiseToConvert<arith::TruncIOp>, RaiseFma,
          RaiseMulAdd<enzymexla::FMulAddOp>, RaiseCopySign, RaiseTruncOp,
          RaiseLog10, RaiseMaxNumF, RaiseMinNumF, RaiseIsNaN, RaiseConstant,
          RaiseFPToSI, RaiseFPToUI, RaiseSIToFP, RaiseUIToFP, RaiseSelect,
          RaiseCmpI, RaiseSinCos, RaiseTranspose>(context);

    walkAndApplyPatterns(getOperation(), std::move(patterns));
  }
};

} // end anonymous namespace
