//===- LowerComplexOperations.cpp - Lower Complex Operations Pass
//-----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/ConversionUtils.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include <optional>

#define DEBUG_TYPE "lower-complex-operations"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERCOMPLEXOPERATIONSPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

namespace {

bool isComplexType(Type ty) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(ty)) {
    return isa<ComplexType>(tensorTy.getElementType());
  }
  return isa<ComplexType>(ty);
}

/// Whether `op` has both complex and real operands or results, as a
/// multi-operand collective can.
bool mixesComplexAndReal(Operation *op) {
  SmallVector<Type> types(op->getOperandTypes());
  llvm::append_range(types, op->getResultTypes());
  return llvm::any_of(types, isComplexType) &&
         !llvm::all_of(types, isComplexType);
}

/// Erases the casts between real and complex types that the conversion left
/// without a user, and fails on any that still has one: such a cast is where a
/// converted value meets an op with no conversion. The error names that op,
/// the cast's user when the cast produces the complex value and the producer
/// of its input otherwise.
LogicalResult eraseOrRejectComplexCasts(Operation *root) {
  SmallVector<UnrealizedConversionCastOp> casts;
  root->walk([&](UnrealizedConversionCastOp cast) { casts.push_back(cast); });

  bool rejected = false;
  llvm::SmallPtrSet<Operation *, 4> reported;
  // Users come after their producers, so a reverse walk erases a chain of
  // dead casts in one sweep.
  for (UnrealizedConversionCastOp cast : llvm::reverse(casts)) {
    if (cast->getNumOperands() != 1 || cast->getNumResults() != 1)
      continue;
    Value input = cast->getOperand(0);
    bool producesComplex = isComplexType(cast->getResult(0).getType());
    if (producesComplex == isComplexType(input.getType()))
      continue;
    if (cast->use_empty()) {
      cast->erase();
      continue;
    }

    SmallVector<Operation *> unconverted;
    if (producesComplex)
      llvm::append_range(unconverted, cast->getUsers());
    else if (Operation *producer = input.getDefiningOp())
      unconverted.push_back(producer);
    else
      unconverted.push_back(input.getParentBlock()->getParentOp());
    for (Operation *op : unconverted) {
      if (!reported.insert(op).second)
        continue;
      InFlightDiagnostic diagnostic =
          op->emitError() << "lower-complex-operations: no conversion of '"
                          << op->getName() << "' on complex values";
      if (isa<func::CallOp>(op))
        diagnostic << " (pack-function-boundaries converts calls)";
    }
    rejected = true;
  }
  return failure(rejected);
}

/// Returns `sharding` with a replicated entry at the pair dimension.
sdy::TensorShardingAttr withPairDimension(sdy::TensorShardingAttr sharding,
                                          StringRef concatDimension) {
  MLIRContext *context = sharding.getContext();
  auto replicated = sdy::DimensionShardingAttr::get(
      context, ArrayRef<sdy::AxisRefAttr>{}, /*isClosed=*/true);
  SmallVector<sdy::DimensionShardingAttr> dimensions =
      llvm::to_vector(sharding.getDimShardings());
  dimensions.insert(concatDimension == "first" ? dimensions.begin()
                                               : dimensions.end(),
                    replicated);
  return sdy::TensorShardingAttr::get(context, sharding.getMeshOrRef(),
                                      dimensions, sharding.getReplicatedAxes(),
                                      sharding.getUnreducedAxes());
}

/// Whether a boundary attribute other than `sdy.sharding` holds an entry per
/// dimension of its value, which packing would leave one dimension short.
/// Shardings and layouts that name no dimension, such as a replicated
/// `mhlo.sharding`, do not.
bool describesEachDimension(NamedAttribute attribute) {
  StringRef name = attribute.getName().strref();
  if (name.starts_with("distributed."))
    return true;
  auto text = dyn_cast<StringAttr>(attribute.getValue());
  if (name == "mhlo.sharding")
    return !text || !(text.getValue() == "{replicated}" ||
                      text.getValue() == "{manual}" ||
                      text.getValue().starts_with("{maximal"));
  if (name == "mhlo.layout_mode")
    return !text ||
           !(text.getValue() == "default" || text.getValue() == "auto");
  return false;
}

bool hasComplexSignature(func::FuncOp func) {
  FunctionType type = func.getFunctionType();
  return llvm::any_of(type.getInputs(), isComplexType) ||
         llvm::any_of(type.getResults(), isComplexType);
}

/// Fails on each reference to a function in `packed` from anything but a
/// direct `func.call`: only calls are converted along with the signature, so
/// any other user would keep the old types.
LogicalResult rejectPackedFunctionReferences(
    Operation *root, const llvm::SmallPtrSetImpl<Operation *> &packed) {
  SymbolTableCollection symbolTables;
  bool rejected = false;
  root->walk([&](Operation *user) {
    if (isa<func::CallOp>(user))
      return;
    user->getAttrDictionary().walk([&](SymbolRefAttr reference) {
      Operation *function =
          symbolTables.lookupNearestSymbolFrom(user, reference);
      if (!function || !packed.contains(function))
        return;
      user->emitError() << "lower-complex-operations: " << reference
                        << " is referenced by '" << user->getName()
                        << "', which pack-function-boundaries does not update "
                           "to its packed signature";
      rejected = true;
    });
  });
  return failure(rejected);
}

/// Prepares the complex arguments and results of `func` for packing:
/// - each `sdy.sharding` on one gets a replicated entry at the pair dimension;
/// - any other attribute describing each dimension is an error, as is a
///   function attribute holding per-argument or per-result shardings.
LogicalResult prepareBoundaryPacking(func::FuncOp func,
                                     StringRef concatDimension) {
  FunctionType type = func.getFunctionType();
  bool rejected = false;

  for (StringRef name :
       {"distributed.argument_shardings", "distributed.output_shardings"}) {
    if (!func->hasAttr(name))
      continue;
    func.emitError()
        << "lower-complex-operations: cannot pack the boundary of @"
        << func.getSymName() << ": its attribute '" << name
        << "' describes each dimension";
    rejected = true;
  }

  for (bool isResult : {false, true}) {
    ArrayRef<Type> types = isResult ? type.getResults() : type.getInputs();
    for (auto [index, valueType] : llvm::enumerate(types)) {
      if (!isComplexType(valueType))
        continue;
      DictionaryAttr attributes =
          isResult ? func.getResultAttrDict(index) : func.getArgAttrDict(index);
      if (!attributes)
        continue;
      for (NamedAttribute attribute : attributes) {
        if (auto sharding =
                dyn_cast<sdy::TensorShardingAttr>(attribute.getValue())) {
          auto packed = withPairDimension(sharding, concatDimension);
          if (isResult)
            func.setResultAttr(index, attribute.getName(), packed);
          else
            func.setArgAttr(index, attribute.getName(), packed);
          continue;
        }
        if (!describesEachDimension(attribute))
          continue;
        func.emitError() << "lower-complex-operations: cannot pack "
                         << (isResult ? "result " : "argument ") << index
                         << " of @" << func.getSymName() << ": its attribute '"
                         << attribute.getName().strref()
                         << "' describes each dimension";
        rejected = true;
      }
    }
  }
  return failure(rejected);
}

bool operatesOnOriginalArgument(Operation *op) {
  for (auto operand : op->getOperands()) {
    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      if (blockArg.getOwner()->isEntryBlock()) {
        if (isa<func::FuncOp>(blockArg.getOwner()->getParentOp()))
          return true;
      }
    }
  }
  return false;
}

bool isReturned(Operation *op) {
  for (auto result : op->getResults()) {
    for (auto &use : result.getUses()) {
      if (isa<func::ReturnOp>(use.getOwner()))
        return true;
    }
  }
  return false;
}

/// Returns `values` with `pairValue` added at the position of the pair
/// dimension, for an attribute that holds one entry per dimension.
SmallVector<int64_t> withPairEntry(ArrayRef<int64_t> values, int64_t pairValue,
                                   StringRef concatDimension) {
  SmallVector<int64_t> result = llvm::to_vector(values);
  if (concatDimension == "first")
    result.insert(result.begin(), pairValue);
  else
    result.push_back(pairValue);
  return result;
}

/// Packs real and imaginary parts of the original (unpacked) shape into the
/// packed form, adding each part's unit pair dimension before packing them.
Value packParts(Value real, Value imag, OpBuilder &builder, Location loc,
                StringRef concatDimension) {
  auto type = cast<RankedTensorType>(real.getType());
  auto expandedType =
      RankedTensorType::get(withPairEntry(type.getShape(), 1, concatDimension),
                            type.getElementType());
  Value expandedReal =
      stablehlo::ReshapeOp::create(builder, loc, expandedType, real);
  Value expandedImag =
      stablehlo::ReshapeOp::create(builder, loc, expandedType, imag);
  return packLimbs({expandedReal, expandedImag}, builder, loc, concatDimension);
}

/// Moves the dimension indices an op carries past a leading pair dimension.
/// Every op `GenericOpConversion` handles needs an overload here.
void shiftDimensionsPastPair(stablehlo::ReshapeOp) {}

void shiftDimensionsPastPair(stablehlo::ConcatenateOp op) {
  op.setDimension(op.getDimension() + 1);
}

void shiftDimensionsPastPair(stablehlo::AllGatherOp op) {
  op.setAllGatherDim(op.getAllGatherDim() + 1);
}

void shiftDimensionsPastPair(stablehlo::AllToAllOp op) {
  op.setSplitDimension(op.getSplitDimension() + 1);
  op.setConcatDimension(op.getConcatDimension() + 1);
}

/// Converts an op that treats each element as a unit (data movement and
/// collectives) by rebuilding it on the packed types. Its attributes are copied
/// unchanged, apart from dimension indices, which `shiftDimensionsPastPair`
/// moves when the pair dimension is first.
template <typename OpTy>
struct GenericOpConversion : public OpConversionPattern<OpTy> {
  StringRef concatDimension;

  GenericOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                      StringRef concatDimension)
      : OpConversionPattern<OpTy>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getResults().empty())
      return failure();

    SmallVector<Value> operands;
    for (auto operand : adaptor.getOperands()) {
      if (auto cast =
              operand.template getDefiningOp<UnrealizedConversionCastOp>()) {
        if (this->getTypeConverter()->isLegal(cast.getOperand(0).getType())) {
          operand = cast.getOperand(0);
        }
      }
      operands.push_back(operand);
    }

    OperationState state(op.getLoc(), OpTy::getOperationName());
    state.addOperands(operands);
    state.addAttributes(op->getAttrs());
    SmallVector<Type> resultTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      resultTypes)))
      return failure();
    state.addTypes(resultTypes);

    Operation *newOp = rewriter.create(state);
    if (concatDimension == "first")
      shiftDimensionsPastPair(cast<OpTy>(newOp));
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

struct RealOpConversion : public OpConversionPattern<stablehlo::RealOp> {
  StringRef concatDimension;

  RealOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                   StringRef concatDimension)
      : OpConversionPattern<stablehlo::RealOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::RealOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value convertedOperand = adaptor.getOperands()[0];
    Value realWithDim =
        extractLimb(convertedOperand, 0, rewriter, loc, concatDimension);

    auto type = cast<RankedTensorType>(realWithDim.getType());
    SmallVector<int64_t> targetShape;
    bool isFirst = concatDimension == "first";
    if (isFirst) {
      for (size_t i = 1; i < type.getRank(); ++i)
        targetShape.push_back(type.getShape()[i]);
    } else {
      for (size_t i = 0; i < type.getRank() - 1; ++i)
        targetShape.push_back(type.getShape()[i]);
    }

    Value real = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(targetShape, type.getElementType()), realWithDim);

    rewriter.replaceOp(op, real);
    return success();
  }
};

struct ImagOpConversion : public OpConversionPattern<stablehlo::ImagOp> {
  StringRef concatDimension;

  ImagOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                   StringRef concatDimension)
      : OpConversionPattern<stablehlo::ImagOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::ImagOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value convertedOperand = adaptor.getOperands()[0];
    Value imagWithDim =
        extractLimb(convertedOperand, 1, rewriter, loc, concatDimension);

    auto type = cast<RankedTensorType>(imagWithDim.getType());
    SmallVector<int64_t> targetShape;
    bool isFirst = concatDimension == "first";
    if (isFirst) {
      for (size_t i = 1; i < type.getRank(); ++i)
        targetShape.push_back(type.getShape()[i]);
    } else {
      for (size_t i = 0; i < type.getRank() - 1; ++i)
        targetShape.push_back(type.getShape()[i]);
    }

    Value imag = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(targetShape, type.getElementType()), imagWithDim);

    rewriter.replaceOp(op, imag);
    return success();
  }
};

struct ComplexOpConversion : public OpConversionPattern<stablehlo::ComplexOp> {
  StringRef concatDimension;

  ComplexOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                      StringRef concatDimension)
      : OpConversionPattern<stablehlo::ComplexOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::ComplexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value packed = packParts(adaptor.getOperands()[0], adaptor.getOperands()[1],
                             rewriter, op.getLoc(), concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct MulOpConversion : public OpConversionPattern<stablehlo::MulOp> {
  StringRef concatDimension;

  MulOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                  StringRef concatDimension)
      : OpConversionPattern<stablehlo::MulOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::MulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];

    Value a = extractLimb(lhs, 0, rewriter, loc, concatDimension);
    Value b = extractLimb(lhs, 1, rewriter, loc, concatDimension);
    Value c = extractLimb(rhs, 0, rewriter, loc, concatDimension);
    Value d = extractLimb(rhs, 1, rewriter, loc, concatDimension);

    Value ac = stablehlo::MulOp::create(rewriter, loc, a, c);
    Value bd = stablehlo::MulOp::create(rewriter, loc, b, d);
    Value ad = stablehlo::MulOp::create(rewriter, loc, a, d);
    Value bc = stablehlo::MulOp::create(rewriter, loc, b, c);

    Value real = stablehlo::SubtractOp::create(rewriter, loc, ac, bd);
    Value imag = stablehlo::AddOp::create(rewriter, loc, ad, bc);

    Value packed = packLimbs(real, imag, rewriter, loc, concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct DivOpConversion : public OpConversionPattern<stablehlo::DivOp> {
  StringRef concatDimension;

  DivOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                  StringRef concatDimension)
      : OpConversionPattern<stablehlo::DivOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::DivOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];

    Value a = extractLimb(lhs, 0, rewriter, loc, concatDimension);
    Value b = extractLimb(lhs, 1, rewriter, loc, concatDimension);
    Value c = extractLimb(rhs, 0, rewriter, loc, concatDimension);
    Value d = extractLimb(rhs, 1, rewriter, loc, concatDimension);

    Value ac = stablehlo::MulOp::create(rewriter, loc, a, c);
    Value bd = stablehlo::MulOp::create(rewriter, loc, b, d);
    Value bc = stablehlo::MulOp::create(rewriter, loc, b, c);
    Value ad = stablehlo::MulOp::create(rewriter, loc, a, d);

    Value c2 = stablehlo::MulOp::create(rewriter, loc, c, c);
    Value d2 = stablehlo::MulOp::create(rewriter, loc, d, d);

    Value denom = stablehlo::AddOp::create(rewriter, loc, c2, d2);

    Value real_num = stablehlo::AddOp::create(rewriter, loc, ac, bd);
    Value imag_num = stablehlo::SubtractOp::create(rewriter, loc, bc, ad);

    Value real = stablehlo::DivOp::create(rewriter, loc, real_num, denom);
    Value imag = stablehlo::DivOp::create(rewriter, loc, imag_num, denom);

    Value packed = packLimbs(real, imag, rewriter, loc, concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct AddOpConversion : public OpConversionPattern<stablehlo::AddOp> {
  StringRef concatDimension;

  AddOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                  StringRef concatDimension)
      : OpConversionPattern<stablehlo::AddOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];

    Value a = extractLimb(lhs, 0, rewriter, loc, concatDimension);
    Value b = extractLimb(lhs, 1, rewriter, loc, concatDimension);
    Value c = extractLimb(rhs, 0, rewriter, loc, concatDimension);
    Value d = extractLimb(rhs, 1, rewriter, loc, concatDimension);

    Value real = stablehlo::AddOp::create(rewriter, loc, a, c);
    Value imag = stablehlo::AddOp::create(rewriter, loc, b, d);

    Value packed = packLimbs(real, imag, rewriter, loc, concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct SubOpConversion : public OpConversionPattern<stablehlo::SubtractOp> {
  StringRef concatDimension;

  SubOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                  StringRef concatDimension)
      : OpConversionPattern<stablehlo::SubtractOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::SubtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];

    Value a = extractLimb(lhs, 0, rewriter, loc, concatDimension);
    Value b = extractLimb(lhs, 1, rewriter, loc, concatDimension);
    Value c = extractLimb(rhs, 0, rewriter, loc, concatDimension);
    Value d = extractLimb(rhs, 1, rewriter, loc, concatDimension);

    Value real = stablehlo::SubtractOp::create(rewriter, loc, a, c);
    Value imag = stablehlo::SubtractOp::create(rewriter, loc, b, d);

    Value packed = packLimbs(real, imag, rewriter, loc, concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct SliceOpConversion : public OpConversionPattern<stablehlo::SliceOp> {
  StringRef concatDimension;

  SliceOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                    StringRef concatDimension)
      : OpConversionPattern<stablehlo::SliceOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::SliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    bool isFirst = concatDimension == "first";

    SmallVector<int64_t> startIndices = llvm::to_vector(op.getStartIndices());
    SmallVector<int64_t> limitIndices = llvm::to_vector(op.getLimitIndices());
    SmallVector<int64_t> strides = llvm::to_vector(op.getStrides());

    if (isFirst) {
      startIndices.insert(startIndices.begin(), 0);
      limitIndices.insert(limitIndices.begin(), 2);
      strides.insert(strides.begin(), 1);
    } else {
      startIndices.push_back(0);
      limitIndices.push_back(2);
      strides.push_back(1);
    }

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

    auto sliceOp = stablehlo::SliceOp::create(
        rewriter, loc, outType, adaptor.getOperands()[0],
        rewriter.getDenseI64ArrayAttr(startIndices),
        rewriter.getDenseI64ArrayAttr(limitIndices),
        rewriter.getDenseI64ArrayAttr(strides));

    rewriter.replaceOp(op, sliceOp);
    return success();
  }
};

struct TransposeOpConversion
    : public OpConversionPattern<stablehlo::TransposeOp> {
  StringRef concatDimension;

  TransposeOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                        StringRef concatDimension)
      : OpConversionPattern<stablehlo::TransposeOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    bool isFirst = concatDimension == "first";

    SmallVector<int64_t> permutation = llvm::to_vector(op.getPermutation());
    SmallVector<int64_t> newPermutation;

    if (isFirst) {
      newPermutation.push_back(0);
      for (auto p : permutation) {
        newPermutation.push_back(p + 1);
      }
    } else {
      for (auto p : permutation) {
        newPermutation.push_back(p);
      }
      newPermutation.push_back(permutation.size());
    }

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

    auto transposeOp = stablehlo::TransposeOp::create(
        rewriter, loc, outType, adaptor.getOperands()[0],
        rewriter.getDenseI64ArrayAttr(newPermutation));

    rewriter.replaceOp(op, transposeOp);
    return success();
  }
};

struct BroadcastInDimOpConversion
    : public OpConversionPattern<stablehlo::BroadcastInDimOp> {
  StringRef concatDimension;

  BroadcastInDimOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                             StringRef concatDimension)
      : OpConversionPattern<stablehlo::BroadcastInDimOp>(typeConverter,
                                                         context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(stablehlo::BroadcastInDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The operand's pair dimension maps to the result's.
    SmallVector<int64_t> dimensions;
    if (concatDimension == "first") {
      dimensions.push_back(0);
      for (int64_t dimension : op.getBroadcastDimensions())
        dimensions.push_back(dimension + 1);
    } else {
      dimensions = withPairEntry(op.getBroadcastDimensions(),
                                 op.getType().getRank(), concatDimension);
    }

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<stablehlo::BroadcastInDimOp>(
        op, outType, adaptor.getOperand(),
        rewriter.getDenseI64ArrayAttr(dimensions));
    return success();
  }
};

struct PadOpConversion : public OpConversionPattern<stablehlo::PadOp> {
  StringRef concatDimension;

  PadOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                  StringRef concatDimension)
      : OpConversionPattern<stablehlo::PadOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Returns a pad of `operand` by `paddingValue` that leaves the pair
  /// dimension alone.
  Value createPad(Value operand, Value paddingValue, stablehlo::PadOp op,
                  ConversionPatternRewriter &rewriter) const {
    return stablehlo::PadOp::create(
        rewriter, op.getLoc(), operand, paddingValue,
        withPairEntry(op.getEdgePaddingLow(), 0, concatDimension),
        withPairEntry(op.getEdgePaddingHigh(), 0, concatDimension),
        withPairEntry(op.getInteriorPadding(), 0, concatDimension));
  }

  /// Pads the packed tensor once when the padding value is a constant whose
  /// two parts are equal, such as zero, and each part separately otherwise,
  /// since a pad takes a single scalar.
  LogicalResult
  matchAndRewrite(stablehlo::PadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto scalarType = RankedTensorType::get(
        {}, cast<ComplexType>(op.getType().getElementType()).getElementType());

    DenseElementsAttr padding;
    if (matchPattern(op.getPaddingValue(), m_Constant(&padding))) {
      auto value = padding.getSplatValue<Complex<APFloat>>();
      if (value.real().bitwiseIsEqual(value.imag())) {
        Value scalar = stablehlo::ReshapeOp::create(
            rewriter, loc, scalarType,
            extractLimb(adaptor.getPaddingValue(), 0, rewriter, loc,
                        concatDimension));
        rewriter.replaceOp(
            op, createPad(adaptor.getOperand(), scalar, op, rewriter));
        return success();
      }
    }

    SmallVector<Value> paddedParts;
    for (int part : {0, 1}) {
      Value operandPart = extractLimb(adaptor.getOperand(), part, rewriter, loc,
                                      concatDimension);
      Value paddingPart = stablehlo::ReshapeOp::create(
          rewriter, loc, scalarType,
          extractLimb(adaptor.getPaddingValue(), part, rewriter, loc,
                      concatDimension));
      paddedParts.push_back(createPad(operandPart, paddingPart, op, rewriter));
    }
    rewriter.replaceOp(op,
                       packLimbs(paddedParts, rewriter, loc, concatDimension));
    return success();
  }
};

struct ConstantOpConversion
    : public OpConversionPattern<stablehlo::ConstantOp> {
  StringRef concatDimension;

  ConstantOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                       StringRef concatDimension)
      : OpConversionPattern<stablehlo::ConstantOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// A splat with equal parts stays a splat, and one of rank 1 or more with
  /// unequal parts becomes a broadcast of its two parts, so that large
  /// constants are not expanded element by element.
  LogicalResult
  matchAndRewrite(stablehlo::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto value = cast<DenseElementsAttr>(op.getValue());
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    bool isFirst = concatDimension == "first";

    if (value.isSplat()) {
      auto splat = value.getSplatValue<Complex<APFloat>>();
      if (splat.real().bitwiseIsEqual(splat.imag())) {
        rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
            op, DenseElementsAttr::get(outType, splat.real()));
        return success();
      }
      if (op.getType().getRank() > 0) {
        auto pairType = RankedTensorType::get({2}, outType.getElementType());
        Value pair = stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            DenseElementsAttr::get(pairType, {splat.real(), splat.imag()}));
        int64_t pairDimension = isFirst ? 0 : outType.getRank() - 1;
        rewriter.replaceOpWithNewOp<stablehlo::BroadcastInDimOp>(
            op, outType, pair, rewriter.getDenseI64ArrayAttr({pairDimension}));
        return success();
      }
    }

    // Row-major order of the packed shape: each element's two parts side by
    // side when the pair dimension is last, all real parts then all imaginary
    // parts when it is first.
    auto elements = llvm::to_vector(value.getValues<Complex<APFloat>>());
    SmallVector<APFloat> parts;
    parts.reserve(2 * elements.size());
    if (isFirst) {
      for (const auto &element : elements)
        parts.push_back(element.real());
      for (const auto &element : elements)
        parts.push_back(element.imag());
    } else {
      for (const auto &element : elements) {
        parts.push_back(element.real());
        parts.push_back(element.imag());
      }
    }
    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
        op, DenseElementsAttr::get(outType, parts));
    return success();
  }
};

struct DynamicSliceOpConversion
    : public OpConversionPattern<stablehlo::DynamicSliceOp> {
  StringRef concatDimension;

  DynamicSliceOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                           StringRef concatDimension)
      : OpConversionPattern<stablehlo::DynamicSliceOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Takes both parts: index 0 and size 2 along the pair dimension.
  LogicalResult
  matchAndRewrite(stablehlo::DynamicSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> startIndices =
        llvm::to_vector(adaptor.getStartIndices());
    Type indexType = startIndices.empty()
                         ? RankedTensorType::get({}, rewriter.getI64Type())
                         : startIndices.front().getType();
    Value zero = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        cast<ElementsAttr>(rewriter.getZeroAttr(indexType)));
    if (concatDimension == "first")
      startIndices.insert(startIndices.begin(), zero);
    else
      startIndices.push_back(zero);

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<stablehlo::DynamicSliceOp>(
        op, outType, adaptor.getOperand(), startIndices,
        rewriter.getDenseI64ArrayAttr(
            withPairEntry(op.getSliceSizes(), 2, concatDimension)));
    return success();
  }
};

struct ConjOpConversion : public OpConversionPattern<chlo::ConjOp> {
  StringRef concatDimension;

  ConjOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                   StringRef concatDimension)
      : OpConversionPattern<chlo::ConjOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  LogicalResult
  matchAndRewrite(chlo::ConjOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();

    Value real = extractLimb(operand, 0, rewriter, loc, concatDimension);
    Value imag = extractLimb(operand, 1, rewriter, loc, concatDimension);
    Value negatedImag = stablehlo::NegOp::create(rewriter, loc, imag);

    Value packed = packLimbs(real, negatedImag, rewriter, loc, concatDimension);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

struct LowerComplexOperationsPass
    : public enzyme::impl::LowerComplexOperationsPassBase<
          LowerComplexOperationsPass> {
  using LowerComplexOperationsPassBase::LowerComplexOperationsPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    auto op = getOperation();

    LLVM_DEBUG(llvm::dbgs() << "Running LowerComplexOperationsPass\n");

    ConversionTarget target(*context);
    target.addLegalDialect<stablehlo::StablehloDialect>();
    target.addLegalDialect<mlir::enzymexla::EnzymeXLADialect>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();

    TypeConverter typeConverter;

    typeConverter.addConversion([&](Type type) -> std::optional<Type> {
      if (auto tensorTy = dyn_cast<RankedTensorType>(type)) {
        if (auto complexTy = dyn_cast<ComplexType>(tensorTy.getElementType())) {
          Type elTy = complexTy.getElementType();
          SmallVector<int64_t> newShape;
          if (concatDimension == "first") {
            newShape.push_back(2);
            for (auto dim : tensorTy.getShape()) {
              newShape.push_back(dim);
            }
          } else {
            for (auto dim : tensorTy.getShape()) {
              newShape.push_back(dim);
            }
            newShape.push_back(2);
          }
          return RankedTensorType::get(newShape, elTy);
        }
      }
      return type;
    });

    typeConverter.addSourceMaterialization([](OpBuilder &builder, Type type,
                                              ValueRange inputs,
                                              Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    });
    typeConverter.addTargetMaterialization([](OpBuilder &builder, Type type,
                                              ValueRange inputs,
                                              Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    });

    auto isLegalOp = [&](Operation *op) {
      bool involvesComplex = false;
      for (auto ty : op->getOperandTypes()) {
        if (isComplexType(ty))
          involvesComplex = true;
      }
      for (auto ty : op->getResultTypes()) {
        if (isComplexType(ty))
          involvesComplex = true;
      }
      if (!involvesComplex)
        return true;

      // With packed boundaries every complex op here converts, including the
      // `real`/`imag` of an argument and a `complex` feeding a return. By
      // default those stay, keeping the function boundary complex.
      if (packFunctionBoundaries)
        return false;

      if (auto realOp = dyn_cast<stablehlo::RealOp>(op)) {
        if (auto blockArg = dyn_cast<BlockArgument>(realOp.getOperand())) {
          if (blockArg.getOwner()->isEntryBlock() &&
              isa<func::FuncOp>(blockArg.getOwner()->getParentOp()))
            return true;
        }
      }
      if (auto imagOp = dyn_cast<stablehlo::ImagOp>(op)) {
        if (auto blockArg = dyn_cast<BlockArgument>(imagOp.getOperand())) {
          if (blockArg.getOwner()->isEntryBlock() &&
              isa<func::FuncOp>(blockArg.getOwner()->getParentOp()))
            return true;
        }
      }
      // A `complex` that also feeds a converted op converts too; the return
      // reconnection then rebuilds the complex value from its parts.
      if (isa<stablehlo::ComplexOp>(op) && !op->use_empty() &&
          llvm::all_of(op->getUsers(), [](Operation *user) {
            return isa<func::ReturnOp>(user);
          }))
        return true;

      return false;
    };

    target.addDynamicallyLegalOp<stablehlo::AddOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::SubtractOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::MulOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::DivOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::RealOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::ImagOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::ComplexOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::SliceOp>(isLegalOp);
    target.addDynamicallyLegalOp<stablehlo::TransposeOp>(isLegalOp);
    target.addDynamicallyLegalOp<
        stablehlo::BroadcastInDimOp, stablehlo::PadOp, stablehlo::ReshapeOp,
        stablehlo::DynamicSliceOp, stablehlo::ConcatenateOp, chlo::ConjOp>(
        isLegalOp);
    // The forms below have no conversion and stay complex, like ops without a
    // pattern:
    // - a constant whose value is not a `DenseElementsAttr`, such as
    //   `dense_resource`;
    // - with the pair dimension first, a collective mixing complex and real
    //   operands, since its one dimension index cannot move past a pair
    //   dimension only some operands have.
    target.addDynamicallyLegalOp<stablehlo::ConstantOp>(
        [&](stablehlo::ConstantOp constant) {
          return isLegalOp(constant) ||
                 !isa<DenseElementsAttr>(constant.getValue());
        });
    target.addDynamicallyLegalOp<stablehlo::AllGatherOp, stablehlo::AllToAllOp>(
        [&](Operation *collective) {
          return isLegalOp(collective) || (concatDimension == "first" &&
                                           mixesComplexAndReal(collective));
        });

    RewritePatternSet patterns(context);
    patterns.add<RealOpConversion>(typeConverter, context, concatDimension);
    patterns.add<ImagOpConversion>(typeConverter, context, concatDimension);
    patterns.add<ComplexOpConversion>(typeConverter, context, concatDimension);
    patterns.add<AddOpConversion>(typeConverter, context, concatDimension);
    patterns.add<SubOpConversion>(typeConverter, context, concatDimension);
    patterns.add<MulOpConversion>(typeConverter, context, concatDimension);
    patterns.add<DivOpConversion>(typeConverter, context, concatDimension);
    patterns.add<SliceOpConversion>(typeConverter, context, concatDimension);
    patterns.add<TransposeOpConversion>(typeConverter, context,
                                        concatDimension);
    patterns.add<BroadcastInDimOpConversion, PadOpConversion,
                 ConstantOpConversion, DynamicSliceOpConversion,
                 ConjOpConversion, GenericOpConversion<stablehlo::ReshapeOp>,
                 GenericOpConversion<stablehlo::ConcatenateOp>,
                 GenericOpConversion<stablehlo::AllGatherOp>,
                 GenericOpConversion<stablehlo::AllToAllOp>>(
        typeConverter, context, concatDimension);

    if (packFunctionBoundaries) {
      populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
          patterns, typeConverter);
      populateCallOpTypeConversionPattern(patterns, typeConverter);
      populateReturnOpTypeConversionPattern(patterns, typeConverter);
      target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp func) {
        return typeConverter.isSignatureLegal(func.getFunctionType()) &&
               typeConverter.isLegal(&func.getBody());
      });
      target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
          [&](Operation *callOrReturn) {
            return typeConverter.isLegal(callOrReturn);
          });
    }

    SmallVector<func::FuncOp> funcsToConvert;
    op->walk([&](func::FuncOp func) { funcsToConvert.push_back(func); });

    if (packFunctionBoundaries) {
      llvm::SmallPtrSet<Operation *, 8> packed;
      bool rejected = false;
      for (auto func : funcsToConvert) {
        if (!hasComplexSignature(func))
          continue;
        packed.insert(func);
        rejected |= failed(prepareBoundaryPacking(func, concatDimension));
      }
      rejected |= failed(rejectPackedFunctionReferences(op, packed));
      if (rejected) {
        signalPassFailure();
        return;
      }
    }

    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    for (auto func : funcsToConvert) {
      if (failed(applyPartialConversion(func, target, frozenPatterns))) {
        signalPassFailure();
        return;
      }
    }

    // Packed boundaries were converted with the signatures above; there is no
    // complex boundary to reconnect.
    if (packFunctionBoundaries) {
      if (failed(eraseOrRejectComplexCasts(op)))
        signalPassFailure();
      return;
    }

    // Handle boundaries
    for (auto func : funcsToConvert) {
      OpBuilder b(func.getContext());
      if (func.getBody().empty())
        continue;
      b.setInsertionPointToStart(&func.getBody().front());
      for (auto arg : func.getArguments()) {
        if (isComplexType(arg.getType())) {
          Location loc = func.getLoc();
          bool needed = false;
          for (auto user : arg.getUsers()) {
            if (isa<UnrealizedConversionCastOp>(user)) {
              needed = true;
              break;
            }
          }
          if (!needed)
            continue;

          Value real = stablehlo::RealOp::create(b, loc, arg);
          Value imag = stablehlo::ImagOp::create(b, loc, arg);
          Value converted = packParts(real, imag, b, loc, concatDimension);

          SmallVector<Operation *> users(arg.getUsers().begin(),
                                         arg.getUsers().end());
          for (auto user : users) {
            if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user)) {
              cast.getResult(0).replaceAllUsesWith(converted);
            }
          }
        }
      }

      func.walk([&](func::ReturnOp returnOp) {
        OpBuilder b_ret(returnOp);
        SmallVector<Value> newOperands;
        bool changed = false;
        for (auto operand : returnOp.getOperands()) {
          if (auto castOp =
                  operand.getDefiningOp<UnrealizedConversionCastOp>()) {
            Location loc = returnOp.getLoc();
            Value packedVal = castOp.getOperand(0);
            Value realWithDim =
                extractLimb(packedVal, 0, b_ret, loc, concatDimension);
            Value imagWithDim =
                extractLimb(packedVal, 1, b_ret, loc, concatDimension);

            auto type = cast<RankedTensorType>(realWithDim.getType());
            SmallVector<int64_t> targetShape;
            bool isFirst = concatDimension == "first";
            if (isFirst) {
              for (size_t i = 1; i < type.getRank(); ++i)
                targetShape.push_back(type.getShape()[i]);
            } else {
              for (size_t i = 0; i < type.getRank() - 1; ++i)
                targetShape.push_back(type.getShape()[i]);
            }

            Value real = stablehlo::ReshapeOp::create(
                b_ret, loc,
                RankedTensorType::get(targetShape, type.getElementType()),
                realWithDim);
            Value imag = stablehlo::ReshapeOp::create(
                b_ret, loc,
                RankedTensorType::get(targetShape, type.getElementType()),
                imagWithDim);

            Value converted =
                stablehlo::ComplexOp::create(b_ret, loc, real, imag);
            newOperands.push_back(converted);
            changed = true;
          } else {
            newOperands.push_back(operand);
          }
        }
        if (changed) {
          returnOp.getOperation()->setOperands(newOperands);
        }
      });
    }

    if (failed(eraseOrRejectComplexCasts(op)))
      signalPassFailure();
  }
};

} // namespace
