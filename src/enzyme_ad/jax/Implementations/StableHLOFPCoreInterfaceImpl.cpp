//===- StableHLOFPCoreInterfaceImpl.cpp - StableHLO ops as FPCore ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The StableHLO and CHLO ops that Poseidon's poseidon-rewrite pass reads as
// FPCore operators and builds its rewrites from.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Implementations/StableHLOFPCoreInterfaceImpl.h"

#include "Poseidon/MLIR/FPCoreInterface.h"

#include "mlir/IR/DialectRegistry.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;
using namespace mlir::poseidon;

namespace {

template <typename OpTy>
constexpr FPCoreOp fpcoreOp(StringRef fpcore, unsigned arity) {
  return {OpTy::getOperationName(), fpcore, arity};
}

// stablehlo.maximum and stablehlo.minimum return NaN when either operand is
// NaN, so they are not FPCore's fmax and fmin. stablehlo.remainder subtracts a
// quotient rounded toward zero to a float, not to an integer, so it is not
// fmod. Where both dialects have an op, the StableHLO one comes first and is
// the one built.
const FPCoreOp stablehloOps[] = {
    fpcoreOp<stablehlo::AddOp>("+", 2),
    fpcoreOp<stablehlo::SubtractOp>("-", 2),
    fpcoreOp<stablehlo::MulOp>("*", 2),
    fpcoreOp<stablehlo::DivOp>("/", 2),
    fpcoreOp<stablehlo::NegOp>("-", 1),
    fpcoreOp<stablehlo::AbsOp>("fabs", 1),
    fpcoreOp<stablehlo::SqrtOp>("sqrt", 1),
    fpcoreOp<stablehlo::CbrtOp>("cbrt", 1),
    fpcoreOp<stablehlo::ExpOp>("exp", 1),
    fpcoreOp<stablehlo::Expm1Op>("expm1", 1),
    fpcoreOp<stablehlo::LogOp>("log", 1),
    fpcoreOp<stablehlo::Log1pOp>("log1p", 1),
    fpcoreOp<stablehlo::PowOp>("pow", 2),
    fpcoreOp<stablehlo::SineOp>("sin", 1),
    fpcoreOp<stablehlo::CosineOp>("cos", 1),
    fpcoreOp<stablehlo::TanOp>("tan", 1),
    fpcoreOp<stablehlo::Atan2Op>("atan2", 2),
    fpcoreOp<stablehlo::TanhOp>("tanh", 1),
    fpcoreOp<stablehlo::FloorOp>("floor", 1),
    fpcoreOp<stablehlo::CeilOp>("ceil", 1),
    fpcoreOp<stablehlo::RoundOp>("round", 1),
    fpcoreOp<chlo::TanOp>("tan", 1),
    fpcoreOp<chlo::AsinOp>("asin", 1),
    fpcoreOp<chlo::AcosOp>("acos", 1),
    fpcoreOp<chlo::AtanOp>("atan", 1),
    fpcoreOp<chlo::SinhOp>("sinh", 1),
    fpcoreOp<chlo::CoshOp>("cosh", 1),
    fpcoreOp<chlo::AsinhOp>("asinh", 1),
    fpcoreOp<chlo::AcoshOp>("acosh", 1),
    fpcoreOp<chlo::AtanhOp>("atanh", 1),
    fpcoreOp<chlo::ErfOp>("erf", 1),
    fpcoreOp<chlo::ErfcOp>("erfc", 1),
};

stablehlo::ComparisonDirection comparisonDirection(FPCoreComparison predicate) {
  switch (predicate) {
  case FPCoreComparison::LT:
    return stablehlo::ComparisonDirection::LT;
  case FPCoreComparison::LE:
    return stablehlo::ComparisonDirection::LE;
  case FPCoreComparison::GT:
    return stablehlo::ComparisonDirection::GT;
  case FPCoreComparison::GE:
    return stablehlo::ComparisonDirection::GE;
  case FPCoreComparison::EQ:
    return stablehlo::ComparisonDirection::EQ;
  case FPCoreComparison::NE:
    return stablehlo::ComparisonDirection::NE;
  }
  llvm_unreachable("unknown FPCoreComparison");
}

struct StableHLOFPCore : public FPCoreDialectInterface {
  using FPCoreDialectInterface::FPCoreDialectInterface;

  ArrayRef<FPCoreOp> getOps() const override { return stablehloOps; }

  Value buildConstant(OpBuilder &builder, Location loc,
                      DenseElementsAttr value) const override {
    return stablehlo::ConstantOp::create(builder, loc, value);
  }

  // FLOAT comparisons are IEEE-754's: false when either side is NaN, except
  // NE, which is true then.
  Value buildCompare(OpBuilder &builder, Location loc,
                     FPCoreComparison predicate, Value lhs,
                     Value rhs) const override {
    return stablehlo::CompareOp::create(builder, loc, lhs, rhs,
                                        comparisonDirection(predicate),
                                        stablehlo::ComparisonType::FLOAT);
  }

  Value buildAnd(OpBuilder &builder, Location loc, Value lhs,
                 Value rhs) const override {
    return stablehlo::AndOp::create(builder, loc, lhs, rhs);
  }

  Value buildOr(OpBuilder &builder, Location loc, Value lhs,
                Value rhs) const override {
    return stablehlo::OrOp::create(builder, loc, lhs, rhs);
  }

  Value buildSelect(OpBuilder &builder, Location loc, Value condition,
                    Value trueValue, Value falseValue) const override {
    return stablehlo::SelectOp::create(builder, loc, condition, trueValue,
                                       falseValue);
  }

  // stablehlo.minimum and stablehlo.maximum return NaN when either operand is
  // NaN.
  Value buildReduce(OpBuilder &builder, Location loc, FPCoreReduction reduction,
                    Value tensor) const override {
    auto type = cast<RankedTensorType>(tensor.getType());
    auto scalar = RankedTensorType::get({}, type.getElementType());
    APFloat identity = reductionIdentity(
        reduction, cast<FloatType>(type.getElementType()).getFloatSemantics());
    Value init = stablehlo::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(scalar, ArrayRef(identity)));
    auto reduce = stablehlo::ReduceOp::create(
        builder, loc, TypeRange{scalar}, ValueRange{tensor}, ValueRange{init},
        builder.getDenseI64ArrayAttr(
            llvm::to_vector(llvm::seq<int64_t>(0, type.getRank()))));
    {
      OpBuilder::InsertionGuard guard(builder);
      Block *body = builder.createBlock(&reduce.getBody(), {}, {scalar, scalar},
                                        {loc, loc});
      Value lhs = body->getArgument(0), rhs = body->getArgument(1);
      Value combined;
      switch (reduction) {
      case FPCoreReduction::Min:
        combined = stablehlo::MinOp::create(builder, loc, lhs, rhs);
        break;
      case FPCoreReduction::Max:
        combined = stablehlo::MaxOp::create(builder, loc, lhs, rhs);
        break;
      case FPCoreReduction::Sum:
        combined = stablehlo::AddOp::create(builder, loc, lhs, rhs);
        break;
      }
      stablehlo::ReturnOp::create(builder, loc, combined);
    }
    return reduce.getResult(0);
  }
};

} // namespace

void mlir::enzyme::registerStableHLOFPCoreInterface(DialectRegistry &registry) {
  // A rewrite of a StableHLO chain may need CHLO ops, and of a CHLO chain
  // StableHLO ops, so loading either dialect loads the other.
  registry.addExtension(
      +[](MLIRContext *context, stablehlo::StablehloDialect *dialect) {
        dialect->addInterfaces<StableHLOFPCore>();
        context->loadDialect<chlo::ChloDialect>();
      });
  registry.addExtension(+[](MLIRContext *context, chlo::ChloDialect *dialect) {
    dialect->addInterfaces<StableHLOFPCore>();
    context->loadDialect<stablehlo::StablehloDialect>();
  });
}
