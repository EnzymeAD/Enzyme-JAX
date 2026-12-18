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
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/TypeUtilities.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/TypeSwitch.h"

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

  // A stablehlo.reduce of one tensor from the identity, or a
  // stablehlo.dot_general of two tensors of one type that contracts or
  // batches every dimension, its batch dimensions the same on both sides and
  // in order: the sum of their elementwise product over the contracting
  // dimensions.
  std::optional<FPCoreReduce> matchReduce(Operation *op) const override {
    if (auto reduce = dyn_cast<stablehlo::ReduceOp>(op)) {
      if (reduce.getInputs().size() != 1 ||
          !isa<FloatType>(getElementTypeOrSelf(reduce.getInputs()[0])))
        return std::nullopt;
      std::optional<FPCoreReduction> kind;
      switch (stablehlo::CheckCommonReduceOp(reduce).kind) {
      case stablehlo::ReduceOpKind::Add:
        kind = FPCoreReduction::Sum;
        break;
      case stablehlo::ReduceOpKind::Min:
        kind = FPCoreReduction::Min;
        break;
      case stablehlo::ReduceOpKind::Max:
        kind = FPCoreReduction::Max;
        break;
      default:
        return std::nullopt;
      }
      if (!isReductionIdentity(reduce.getInitValues()[0], *kind))
        return std::nullopt;
      return FPCoreReduce{*kind,
                          {reduce.getInputs()[0]},
                          llvm::to_vector(reduce.getDimensions())};
    }
    auto dot = dyn_cast<stablehlo::DotGeneralOp>(op);
    if (!dot || dot.getAlgorithm() ||
        dot.getLhs().getType() != dot.getRhs().getType() ||
        !isa<FloatType>(getElementTypeOrSelf(dot.getLhs())) ||
        getElementTypeOrSelf(dot.getLhs()) != getElementTypeOrSelf(dot))
      return std::nullopt;
    stablehlo::DotDimensionNumbersAttr dims = dot.getDotDimensionNumbers();
    ArrayRef<int64_t> batch = dims.getLhsBatchingDimensions();
    ArrayRef<int64_t> contracting = dims.getLhsContractingDimensions();
    if (batch != dims.getRhsBatchingDimensions() ||
        contracting != dims.getRhsContractingDimensions() ||
        !llvm::is_sorted(batch) ||
        batch.size() + contracting.size() !=
            static_cast<size_t>(dot.getLhs().getType().getRank()))
      return std::nullopt;
    return FPCoreReduce{FPCoreReduction::Sum,
                        {dot.getLhs(), dot.getRhs()},
                        llvm::to_vector(contracting)};
  }

  // A stablehlo.reduce_window of one tensor whose body adds, from 0.
  Value matchWindowSum(Operation *op) const override {
    auto window = dyn_cast<stablehlo::ReduceWindowOp>(op);
    if (!window || window.getInputs().size() != 1 ||
        !isa<FloatType>(getElementTypeOrSelf(window.getInputs()[0])) ||
        stablehlo::CheckCommonReduceWindowOp(window).kind !=
            stablehlo::ReduceOpKind::Add ||
        !isReductionIdentity(window.getInitValues()[0], FPCoreReduction::Sum))
      return nullptr;
    return window.getInputs()[0];
  }

  Value buildWindowSum(OpBuilder &builder, Location loc, Operation *like,
                       Value value) const override {
    auto window = cast<stablehlo::ReduceWindowOp>(like);
    Type element = getElementTypeOrSelf(value);
    auto scalar = RankedTensorType::get({}, element);
    Value zero = stablehlo::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(scalar, builder.getFloatAttr(element, 0)));
    auto sum = stablehlo::ReduceWindowOp::create(
        builder, loc,
        TypeRange{cast<RankedTensorType>(window.getResult(0).getType())
                      .clone(element)},
        ValueRange{value}, ValueRange{zero}, window.getWindowDimensionsAttr(),
        window.getWindowStridesAttr(), window.getBaseDilationsAttr(),
        window.getWindowDilationsAttr(), window.getPaddingAttr());
    buildCombiner(builder, loc, sum.getBody(), scalar, FPCoreReduction::Sum);
    return sum.getResult(0);
  }

  SmallVector<Value> buildWindowSum(OpBuilder &builder, Location loc,
                                    Operation *like, ValueRange values,
                                    SumCombiner combine) const override {
    auto window = cast<stablehlo::ReduceWindowOp>(like);
    auto resultType = cast<RankedTensorType>(window.getResult(0).getType());
    SmallVector<Type> types;
    for (Value value : values)
      types.push_back(resultType.clone(getElementTypeOrSelf(value)));
    auto sum = stablehlo::ReduceWindowOp::create(
        builder, loc, types, values, zeros(builder, loc, values),
        window.getWindowDimensionsAttr(), window.getWindowStridesAttr(),
        window.getBaseDilationsAttr(), window.getWindowDilationsAttr(),
        window.getPaddingAttr());
    buildBody(builder, loc, sum.getBody(), values, combine);
    return llvm::to_vector_of<Value>(sum.getResults());
  }

  // A stablehlo.dot_general with dimensions it neither contracts nor batches,
  // whose operands and result have one floating-point element type.
  bool isContraction(Operation *op) const override {
    auto dot = dyn_cast<stablehlo::DotGeneralOp>(op);
    if (!dot || dot.getAlgorithm() || matchReduce(op))
      return false;
    Type element = getElementTypeOrSelf(dot);
    return isa<FloatType>(element) &&
           getElementTypeOrSelf(dot.getLhs()) == element &&
           getElementTypeOrSelf(dot.getRhs()) == element;
  }

  Value buildContraction(OpBuilder &builder, Location loc, Operation *like,
                         Value lhs, Value rhs, FloatType type) const override {
    auto dot = cast<stablehlo::DotGeneralOp>(like);
    return stablehlo::DotGeneralOp::create(
        builder, loc, dot.getType().clone(type), lhs, rhs,
        dot.getDotDimensionNumbers(), dot.getPrecisionConfigAttr(),
        dot.getAlgorithmAttr());
  }

  RankedTensorType getContractionTermsType(Operation *like) const override {
    auto dot = cast<stablehlo::DotGeneralOp>(like);
    SmallVector<int64_t> shape = llvm::to_vector(dot.getType().getShape());
    for (int64_t dim :
         dot.getDotDimensionNumbers().getLhsContractingDimensions())
      shape.push_back(dot.getLhs().getType().getDimSize(dim));
    return RankedTensorType::get(shape, dot.getType().getElementType());
  }

  // Each operand's dimension goes where dot_general puts it in the result:
  // the batching dimensions first, then the lhs's free ones, then the rhs's;
  // the contracting dimensions follow the result's. A transpose puts them in
  // that order first, so that each broadcast_in_dim keeps its dimensions in
  // order.
  std::pair<Value, Value> buildContractionTerms(OpBuilder &builder,
                                                Location loc, Operation *like,
                                                Value lhs,
                                                Value rhs) const override {
    auto dot = cast<stablehlo::DotGeneralOp>(like);
    stablehlo::DotDimensionNumbersAttr numbers = dot.getDotDimensionNumbers();
    int64_t rank = dot.getType().getRank();
    RankedTensorType termsType =
        getContractionTermsType(like).clone(getElementTypeOrSelf(lhs));
    int64_t free = numbers.getLhsBatchingDimensions().size();
    auto terms = [&](Value operand, ArrayRef<int64_t> batching,
                     ArrayRef<int64_t> contracting) {
      int64_t operandRank = cast<RankedTensorType>(operand.getType()).getRank();
      SmallVector<int64_t> to(operandRank);
      for (auto [i, dim] : llvm::enumerate(batching))
        to[dim] = i;
      for (auto [i, dim] : llvm::enumerate(contracting))
        to[dim] = rank + i;
      for (int64_t dim : llvm::seq<int64_t>(0, operandRank))
        if (!llvm::is_contained(batching, dim) &&
            !llvm::is_contained(contracting, dim))
          to[dim] = free++;
      SmallVector<int64_t> order =
          llvm::to_vector(llvm::seq<int64_t>(0, operandRank));
      llvm::sort(order, [&](int64_t a, int64_t b) { return to[a] < to[b]; });
      if (!llvm::is_sorted(order))
        operand = stablehlo::TransposeOp::create(builder, loc, operand, order);
      SmallVector<int64_t> dims =
          llvm::map_to_vector(order, [&](int64_t dim) { return to[dim]; });
      return stablehlo::BroadcastInDimOp::create(builder, loc, termsType,
                                                 operand, dims)
          .getResult();
    };
    Value lhsTerms = terms(lhs, numbers.getLhsBatchingDimensions(),
                           numbers.getLhsContractingDimensions());
    Value rhsTerms = terms(rhs, numbers.getRhsBatchingDimensions(),
                           numbers.getRhsContractingDimensions());
    return {lhsTerms, rhsTerms};
  }

  // stablehlo.minimum and stablehlo.maximum return NaN when either operand is
  // NaN.
  Value buildReduce(OpBuilder &builder, Location loc, FPCoreReduction reduction,
                    Value tensor, ArrayRef<int64_t> dims) const override {
    auto type = cast<RankedTensorType>(tensor.getType());
    auto scalar = RankedTensorType::get({}, type.getElementType());
    APFloat identity = reductionIdentity(
        reduction, cast<FloatType>(type.getElementType()).getFloatSemantics());
    Value init = stablehlo::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(scalar, ArrayRef(identity)));
    auto reduce = stablehlo::ReduceOp::create(
        builder, loc, TypeRange{reducedType(type, dims)}, ValueRange{tensor},
        ValueRange{init}, builder.getDenseI64ArrayAttr(dims));
    buildCombiner(builder, loc, reduce.getBody(), scalar, reduction);
    return reduce.getResult(0);
  }

  SmallVector<Value> buildSumReduce(OpBuilder &builder, Location loc,
                                    ValueRange tensors, ArrayRef<int64_t> dims,
                                    SumCombiner combine) const override {
    SmallVector<Type> types;
    for (Value tensor : tensors)
      types.push_back(
          reducedType(cast<RankedTensorType>(tensor.getType()), dims));
    auto reduce = stablehlo::ReduceOp::create(
        builder, loc, types, tensors, zeros(builder, loc, tensors),
        builder.getDenseI64ArrayAttr(dims));
    buildBody(builder, loc, reduce.getBody(), tensors, combine);
    return llvm::to_vector_of<Value>(reduce.getResults());
  }

  // A 0-d 0 of the element type of each of `values`.
  static SmallVector<Value> zeros(OpBuilder &builder, Location loc,
                                  ValueRange values) {
    return llvm::map_to_vector(values, [&](Value value) -> Value {
      Type element = getElementTypeOrSelf(value);
      return stablehlo::ConstantOp::create(
          builder, loc,
          DenseElementsAttr::get(RankedTensorType::get({}, element),
                                 builder.getFloatAttr(element, 0)));
    });
  }

  // The body of a reduce or reduce_window of `values`, which `combine` builds
  // on 0-d tensors.
  static void buildBody(OpBuilder &builder, Location loc, Region &region,
                        ValueRange values, SumCombiner combine) {
    OpBuilder::InsertionGuard guard(builder);
    SmallVector<Type> scalars;
    for (int i = 0; i < 2; ++i)
      for (Value value : values)
        scalars.push_back(
            RankedTensorType::get({}, getElementTypeOrSelf(value)));
    Block *body = builder.createBlock(
        &region, {}, scalars, SmallVector<Location>(scalars.size(), loc));
    ValueRange args = body->getArguments();
    stablehlo::ReturnOp::create(builder, loc,
                                combine(builder, loc,
                                        args.take_front(values.size()),
                                        args.drop_front(values.size())));
  }

  // The body of a reduce or reduce_window of `scalar` elements: one op that
  // combines its two arguments as `reduction` does.
  static void buildCombiner(OpBuilder &builder, Location loc, Region &region,
                            RankedTensorType scalar,
                            FPCoreReduction reduction) {
    OpBuilder::InsertionGuard guard(builder);
    Block *body =
        builder.createBlock(&region, {}, {scalar, scalar}, {loc, loc});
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

  Value buildBroadcast(OpBuilder &builder, Location loc, Value value,
                       RankedTensorType type,
                       ArrayRef<int64_t> dims) const override {
    return stablehlo::BroadcastInDimOp::create(builder, loc, type, value, dims);
  }

  FloatType getWiderFloatType(FloatType type) const override {
    if (type.getWidth() < 32)
      return Float32Type::get(type.getContext());
    if (type.isF32())
      return Float64Type::get(type.getContext());
    return nullptr;
  }

  Value buildConvert(OpBuilder &builder, Location loc, Value value,
                     FloatType type) const override {
    return stablehlo::ConvertOp::create(
        builder, loc, cast<RankedTensorType>(value.getType()).clone(type),
        value);
  }

  // The lowest bit of each element of a stablehlo.rng_bit_generator of the
  // THREE_FRY algorithm from the state [seed, 0].
  Value buildRandomSigns(OpBuilder &builder, Location loc,
                         RankedTensorType type, uint64_t seed) const override {
    auto u64 =
        IntegerType::get(builder.getContext(), 64, IntegerType::Unsigned);
    auto stateType = RankedTensorType::get({2}, u64);
    auto bitsType = type.clone(u64);
    Value state = stablehlo::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(stateType, {APInt(64, seed), APInt(64, 0)}));
    auto bits = stablehlo::RngBitGeneratorOp::create(
        builder, loc, stateType, bitsType,
        stablehlo::RngAlgorithmAttr::get(builder.getContext(),
                                         stablehlo::RngAlgorithm::THREE_FRY),
        state);
    Value one = stablehlo::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(bitsType, APInt(64, 1)));
    Value set = stablehlo::CompareOp::create(
        builder, loc,
        stablehlo::AndOp::create(builder, loc, bits.getOutput(), one), one,
        stablehlo::ComparisonDirection::EQ,
        stablehlo::ComparisonType::UNSIGNED);
    Type element = type.getElementType();
    auto sign = [&](double value) -> Value {
      return stablehlo::ConstantOp::create(
          builder, loc,
          DenseElementsAttr::get(type, builder.getFloatAttr(element, value)));
    };
    return stablehlo::SelectOp::create(builder, loc, set, sign(1.0),
                                       sign(-1.0));
  }

  // A FLOAT or TOTALORDER comparison orders two values of a narrower float
  // type as it orders them widened.
  SmallVector<unsigned> getCarriedOperands(Operation *op) const override {
    using Operands = SmallVector<unsigned>;
    return llvm::TypeSwitch<Operation *, Operands>(op)
        .Case<stablehlo::SliceOp, stablehlo::DynamicSliceOp,
              stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp,
              stablehlo::TransposeOp, stablehlo::ReverseOp>(
            [](auto) { return Operands{0}; })
        .Case<stablehlo::PadOp, stablehlo::DynamicUpdateSliceOp>([](auto) {
          return Operands{0, 1};
        })
        .Case<stablehlo::SelectOp>([](auto) {
          return Operands{1, 2};
        })
        .Case<stablehlo::ConcatenateOp>([](stablehlo::ConcatenateOp concat) {
          return llvm::to_vector(
              llvm::seq<unsigned>(0, concat->getNumOperands()));
        })
        .Case<stablehlo::CompareOp>([](stablehlo::CompareOp compare) {
          std::optional<stablehlo::ComparisonType> type =
              compare.getCompareType();
          if (type && *type != stablehlo::ComparisonType::FLOAT &&
              *type != stablehlo::ComparisonType::TOTALORDER)
            return Operands();
          return Operands{0, 1};
        })
        .Default([](Operation *) { return Operands(); });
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
