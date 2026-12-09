/* Copyright 2024 The StableHLO Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstdint>
#include <memory>
#include <string>

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "stablehlo/transforms/StablehloRefineShapes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
namespace enzyme {

#define GEN_PASS_DEF_ENZYMEREFINEARGUMENTSPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"

namespace {

const char *kCustomCallOperandBarrierTarget =
    "stablehlo.shape_refinement_operand_wrapper";

stablehlo::CustomCallOp
makeShapeRefinementOperandWrapper(OpBuilder &builder, Value operand,
                                  RankedTensorType refinedType) {
  auto constant = stablehlo::ConstantOp::create(
      builder, operand.getLoc(),
      builder.getI64TensorAttr(refinedType.getShape()));
  return stablehlo::CustomCallOp::create(
      builder, operand.getLoc(), operand.getType(),
      ValueRange{operand, constant},
      llvm::SmallVector<NamedAttribute>{
          builder.getNamedAttr(
              "call_target_name",
              builder.getStringAttr(kCustomCallOperandBarrierTarget)),
          builder.getNamedAttr("indices_of_shape_operands",
                               builder.getI64TensorAttr({1}))});
}

ParseResult parseRefinedTypes(ModuleOp module,
                              ArrayRef<std::string> shapeString,
                              SmallVector<Type> &refinedTypes) {
  MLIRContext *context = module.getContext();
  for (const auto &shape : shapeString) {
    Type type = mlir::parseType(shape, context);
    if (!type)
      return module->emitOpError("Invalid type string: ") << shape;
    refinedTypes.push_back(type);
  }
  return success();
}

struct EnzymeRefineArgumentsPass
    : public impl::EnzymeRefineArgumentsPassBase<EnzymeRefineArgumentsPass> {
  using EnzymeRefineArgumentsPassBase::EnzymeRefineArgumentsPassBase;

  EnzymeRefineArgumentsPass(TypeRange refinedTypes_) {
    refinedTypes = llvm::to_vector(refinedTypes_);
  }

  void runOnOperation() override {
    auto module = getOperation();

    // Parse if string specified as option
    if (!refinedTypesOption.empty() &&
        failed(parseRefinedTypes(module, refinedTypesOption, refinedTypes))) {
      return signalPassFailure();
    }

    func::FuncOp func;
    for (auto op : module.getOps<func::FuncOp>()) {
      if (op.getName() == "main") {
        func = op;
        break;
      }
    }
    if (!func && !module.getOps<func::FuncOp>().empty()) {
      func = *module.getOps<func::FuncOp>().begin();
    }
    if (!func)
      return;

    if (failed(refineArguments(func, refinedTypes)))
      return signalPassFailure();
  }

private:
  SmallVector<Type> refinedTypes;

  LogicalResult refineArguments(func::FuncOp func, TypeRange refinedTypes);
};

LogicalResult refinementError(Operation *op, int64_t idx, Type argType,
                              Type refinedType, StringRef msg) {
  return op->emitOpError() << "invalid refinement for argument " << idx
                           << ", refinement " << msg << " in "
                           << mlir::debugString(argType) << " -> "
                           << mlir::debugString(refinedType);
}

/// Computes the static tensor type obtained by bitcasting `srcType` to
/// `dstElType` along the trailing dimension. Requires whole-byte integer/float
/// element types, a static `srcType`, and divisible trailing-dimension bit
/// counts. Returns failure if the conversion is not representable.
static FailureOr<RankedTensorType>
computeBitcastTargetType(RankedTensorType srcType, Type dstElType) {
  Type srcElType = srcType.getElementType();
  if (!srcElType.isIntOrFloat() || !dstElType.isIntOrFloat())
    return failure();
  if (!srcType.hasStaticShape())
    return failure();

  int64_t srcBits = srcElType.getIntOrFloatBitWidth();
  int64_t dstBits = dstElType.getIntOrFloatBitWidth();
  if (srcBits <= 0 || dstBits <= 0 || srcBits % 8 != 0 || dstBits % 8 != 0)
    return failure();

  if (srcBits == dstBits)
    return RankedTensorType::get(srcType.getShape(), dstElType);

  if (srcType.getShape().empty())
    return failure();
  if (srcBits % dstBits != 0 && dstBits % srcBits != 0)
    return failure();
  if ((srcType.getShape().back() * srcBits) % dstBits != 0)
    return failure();

  SmallVector<int64_t> dstShape = llvm::to_vector(srcType.getShape());
  dstShape.back() = (dstShape.back() * srcBits) / dstBits;
  return RankedTensorType::get(dstShape, dstElType);
}

LogicalResult validateRefinedTypes(Operation *op, TypeRange argTypes,
                                   TypeRange refinedTypes) {
  if (argTypes.size() != refinedTypes.size()) {
    return op->emitOpError(
               "number of refinements must match number of op operands ")
           << refinedTypes.size() << " vs " << argTypes.size();
  }

  for (size_t i = 0; i < argTypes.size(); ++i) {
    Type type = argTypes[i];
    Type refinedType = refinedTypes[i];

    if (type == refinedType)
      continue;

    auto tensorType = dyn_cast<TensorType>(type);
    auto refinedTensorType = dyn_cast<TensorType>(refinedType);
    if (!tensorType || !refinedTensorType) {
      return refinementError(op, i, type, refinedType, "must be a tensor");
    }

    if (isa<UnrankedTensorType>(refinedType)) {
      return refinementError(op, i, type, refinedType, "must be ranked");
    }

    if (tensorType.getElementType() != refinedTensorType.getElementType()) {
      if (!tensorType.getElementType().isInteger(8) &&
          !refinedTensorType.getElementType().isInteger(8)) {
        return refinementError(op, i, type, refinedType,
                               "element types must match or one must be i8");
      }
      auto rankedRefined = cast<RankedTensorType>(refinedTensorType);
      if (failed(computeBitcastTargetType(rankedRefined,
                                          tensorType.getElementType()))) {
        return refinementError(
            op, i, type, refinedType,
            "must have static shape and divisible whole-byte element widths");
      }
    }

    if (!tensorType.hasRank())
      continue;

    if (tensorType.getElementType() != refinedTensorType.getElementType()) {
      // Allow rank mismatch for bitcast
    } else if (tensorType.getRank() != refinedTensorType.getRank()) {
      return refinementError(op, i, type, refinedType,
                             "rank must match operand rank");
    }

    if (tensorType.getElementType() == refinedTensorType.getElementType()) {
      for (auto [dimSize, refinedDimSize] :
           llvm::zip(tensorType.getShape(), refinedTensorType.getShape())) {
        if (!ShapedType::isDynamic(dimSize) && dimSize != refinedDimSize) {
          return refinementError(
              op, i, type, refinedType,
              "dimension sizes must match for static dimensions");
        }
      }
    }
  }
  return success();
}

/// Bitcasts `input` to `dstType` by reshaping along the trailing dimension when
/// element bitwidths differ by an integer multiple. Requires whole-byte
/// integer/float element types and a static `dstType` (and static `input` when
/// `srcBits > dstBits`). Returns nullptr if unsupported.
static Value bitcastTensorElementType(OpBuilder &builder, Location loc,
                                      Value input, RankedTensorType dstType) {
  auto srcType = cast<RankedTensorType>(input.getType());
  Type srcElType = srcType.getElementType();
  Type dstElType = dstType.getElementType();
  if (!srcElType.isIntOrFloat() || !dstElType.isIntOrFloat() ||
      !dstType.hasStaticShape())
    return nullptr;

  int64_t srcBits = srcElType.getIntOrFloatBitWidth();
  int64_t dstBits = dstElType.getIntOrFloatBitWidth();
  if (srcBits <= 0 || dstBits <= 0 || srcBits % 8 != 0 || dstBits % 8 != 0)
    return nullptr;

  if (srcBits < dstBits && dstBits % srcBits == 0) {
    SmallVector<int64_t> reshapeShape = llvm::to_vector(dstType.getShape());
    reshapeShape.push_back(dstBits / srcBits);
    auto reshapeType = RankedTensorType::get(reshapeShape, srcElType);
    Value reshaped =
        stablehlo::ReshapeOp::create(builder, loc, reshapeType, input);
    return stablehlo::BitcastConvertOp::create(builder, loc, dstType, reshaped);
  }
  if (srcBits > dstBits && srcBits % dstBits == 0) {
    if (!srcType.hasStaticShape())
      return nullptr;
    SmallVector<int64_t> bitcastShape = llvm::to_vector(srcType.getShape());
    bitcastShape.push_back(srcBits / dstBits);
    auto bitcastType = RankedTensorType::get(bitcastShape, dstElType);
    Value bitcast =
        stablehlo::BitcastConvertOp::create(builder, loc, bitcastType, input);
    return stablehlo::ReshapeOp::create(builder, loc, dstType, bitcast);
  }
  if (srcBits == dstBits)
    return stablehlo::BitcastConvertOp::create(builder, loc, dstType, input);

  return nullptr;
}

LogicalResult
EnzymeRefineArgumentsPass::refineArguments(func::FuncOp func,
                                           TypeRange refinedTypes) {
  if (failed(validateRefinedTypes(func, func.getArgumentTypes(), refinedTypes)))
    return failure();

  Region &body = func.getBody();
  OpBuilder builder(body);
  builder.setInsertionPointToStart(&body.front());

  SmallVector<stablehlo::CustomCallOp> wrappers(func.getNumArguments(),
                                                nullptr);
  // Target type on entry for arguments that undergo element-type bitcasting.
  SmallVector<RankedTensorType> argBitcastTarget(func.getNumArguments(),
                                                 nullptr);

  for (int64_t i = 0; i < body.getNumArguments(); ++i) {
    BlockArgument arg = body.getArgument(i);
    Type argType = arg.getType();
    Type refinedType = refinedTypes[i];
    if (argType != refinedType) {
      auto rankedRefinedType = cast<RankedTensorType>(refinedType);
      auto customCall =
          makeShapeRefinementOperandWrapper(builder, arg, rankedRefinedType);
      wrappers[i] = customCall;
      auto callResult = customCall.getResult(0);
      arg.replaceAllUsesExcept(callResult, customCall);
    }
  }

  // Update signature
  for (int64_t i = 0; i < body.getNumArguments(); ++i) {
    auto arg = body.getArgument(i);
    arg.setType(refinedTypes[i]);
  }
  func.setType(builder.getFunctionType(refinedTypes,
                                       func.getFunctionType().getResults()));

  // Fix up wrappers if element types mismatch
  for (int64_t i = 0; i < body.getNumArguments(); ++i) {
    stablehlo::CustomCallOp wrapper = wrappers[i];
    if (!wrapper)
      continue;

    Type originalType = wrapper.getResult(0).getType();
    Type refinedType = refinedTypes[i];

    auto originalTensorType = cast<RankedTensorType>(originalType);
    auto refinedTensorType = cast<RankedTensorType>(refinedType);

    if (originalTensorType.getElementType() !=
        refinedTensorType.getElementType()) {
      builder.setInsertionPoint(wrapper); // Insert before wrapper

      auto finalDstType = computeBitcastTargetType(
          refinedTensorType, originalTensorType.getElementType());
      assert(succeeded(finalDstType) &&
             "validateRefinedTypes must guarantee bitcast feasibility");
      argBitcastTarget[i] = *finalDstType;

      Value convertedVal = bitcastTensorElementType(
          builder, wrapper.getLoc(), wrapper.getOperand(0), *finalDstType);
      assert(convertedVal && "validated element-type bitcast must succeed");

      if (*finalDstType == originalTensorType) {
        wrapper.getResult(0).replaceAllUsesWith(convertedVal);
        Value oldShapeConst = wrapper.getOperand(1);
        wrapper.erase();
        if (oldShapeConst.use_empty())
          if (Operation *def = oldShapeConst.getDefiningOp())
            def->erase();
      } else {
        wrapper.setOperand(0, convertedVal);
        auto newShapeAttr = builder.getI64TensorAttr(finalDstType->getShape());
        auto newShapeConst = stablehlo::ConstantOp::create(
            builder, wrapper.getLoc(), newShapeAttr);
        wrapper.setOperand(1, newShapeConst);
      }
    }
  }

  // Inverse conversion for return operands whose corresponding argument was
  // element-type bitcast on entry.
  func.walk([&](func::ReturnOp returnOp) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(returnOp);

    SmallVector<Value> newReturnOperands;
    for (auto [idx, operand] : llvm::enumerate(returnOp.getOperands())) {
      if (idx < argBitcastTarget.size() && argBitcastTarget[idx]) {
        auto originalTensorType = dyn_cast<RankedTensorType>(operand.getType());
        auto refinedTensorType = cast<RankedTensorType>(refinedTypes[idx]);
        RankedTensorType expectedType = argBitcastTarget[idx];

        if (originalTensorType &&
            originalTensorType.getElementType() ==
                expectedType.getElementType() &&
            (!originalTensorType.hasStaticShape() ||
             originalTensorType.getNumElements() ==
                 expectedType.getNumElements())) {
          int64_t srcBits =
              originalTensorType.getElementType().getIntOrFloatBitWidth();
          int64_t dstBits =
              refinedTensorType.getElementType().getIntOrFloatBitWidth();
          Value srcVal = operand;
          if (srcBits >= dstBits && originalTensorType != expectedType) {
            srcVal = stablehlo::ReshapeOp::create(builder, returnOp.getLoc(),
                                                  expectedType, operand);
          }
          Value convertedVal = bitcastTensorElementType(
              builder, returnOp.getLoc(), srcVal, refinedTensorType);
          assert(convertedVal && "validated inverse bitcast must succeed");
          newReturnOperands.push_back(convertedVal);
          continue;
        }
      }
      newReturnOperands.push_back(operand);
    }
    returnOp.getOperation()->setOperands(newReturnOperands);
    // The result types follow the operands: static where the conversion
    // rebuilt them, still dynamic for a value carried through a loop until
    // shape refinement reaches it and updates the function type.
    func.setType(
        builder.getFunctionType(refinedTypes, returnOp.getOperandTypes()));
  });

  return success();
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
createEnzymeRefineArgumentsPass(TypeRange refinedTypes) {
  return std::make_unique<EnzymeRefineArgumentsPass>(refinedTypes);
}

} // namespace enzyme
} // namespace mlir
