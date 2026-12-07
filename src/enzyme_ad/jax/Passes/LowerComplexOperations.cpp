//===- LowerComplexOperations.cpp - Lower Complex Operations Pass
//-----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mhlo/IR/hlo_ops.h"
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
#include "src/enzyme_ad/jax/Utils.h"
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

/// Returns the HloSharding text `sharding` of a value of rank `rank` with an
/// unsplit pair dimension added, or nothing for text this does not parse.
///
/// A tiled sharding lists, in `devices=[...]`, the tile count of each
/// dimension followed by those of any trailing subgroup
/// (`last_tile_dim_replicate`, `last_tile_dims`); the pair dimension gets a
/// tile count of 1 at its position. Text that names no dimension (replicated,
/// manual, maximal) is unchanged. A tuple sharding is not handled.
std::optional<std::string> withPairDimension(StringRef sharding, int64_t rank,
                                             StringRef concatDimension) {
  if (sharding.starts_with("{{"))
    return std::nullopt;
  constexpr StringLiteral tileCountsPrefix = "devices=[";
  size_t prefixStart = sharding.find(tileCountsPrefix);
  if (prefixStart == StringRef::npos)
    return sharding.str();
  size_t countsStart = prefixStart + tileCountsPrefix.size();
  size_t countsEnd = sharding.find(']', countsStart);
  if (countsEnd == StringRef::npos)
    return std::nullopt;

  SmallVector<StringRef> tileCounts;
  sharding.slice(countsStart, countsEnd).split(tileCounts, ',');
  if (static_cast<int64_t>(tileCounts.size()) < rank)
    return std::nullopt;
  tileCounts.insert(concatDimension == "first" ? tileCounts.begin()
                                               : tileCounts.begin() + rank,
                    "1");
  return (sharding.take_front(countsStart) + llvm::join(tileCounts, ",") +
          sharding.drop_front(countsEnd))
      .str();
}

/// Whether a boundary attribute other than a sharding holds an entry per
/// dimension of its value, which packing would leave one dimension short.
/// Layouts that name no dimension do not.
bool describesEachDimension(NamedAttribute attribute) {
  StringRef name = attribute.getName().strref();
  if (name.starts_with("distributed."))
    return true;
  // A Shardy sharding kept as text for the round trip through HLO.
  if (name == "mhlo.frontend_attributes") {
    auto frontend = dyn_cast<DictionaryAttr>(attribute.getValue());
    return frontend && frontend.contains("xla.sdy.sharding");
  }
  auto text = dyn_cast<StringAttr>(attribute.getValue());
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
/// - each `sdy.sharding` on one gets a replicated entry at the pair dimension,
///   and each `mhlo.sharding` an unsplit one, so the pair stays whole on every
///   device;
/// - an `mhlo.sharding` this cannot rewrite, or any other attribute describing
///   each dimension, is an error, as is a function attribute holding
///   per-argument or per-result shardings.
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
      // Only ranked tensors take the packed type.
      auto tensorType = dyn_cast<RankedTensorType>(valueType);
      if (!tensorType || !isComplexType(tensorType))
        continue;
      DictionaryAttr attributes =
          isResult ? func.getResultAttrDict(index) : func.getArgAttrDict(index);
      if (!attributes)
        continue;
      for (NamedAttribute attribute : attributes) {
        auto setAttribute = [&](Attribute packed) {
          if (isResult)
            func.setResultAttr(index, attribute.getName(), packed);
          else
            func.setArgAttr(index, attribute.getName(), packed);
        };
        auto reject = [&](StringRef reason) {
          func.emitError() << "lower-complex-operations: cannot pack "
                           << (isResult ? "result " : "argument ") << index
                           << " of @" << func.getSymName()
                           << ": its attribute '"
                           << attribute.getName().strref() << "' " << reason;
          rejected = true;
        };
        if (auto sharding =
                dyn_cast<sdy::TensorShardingAttr>(attribute.getValue())) {
          setAttribute(withPairDimension(sharding, concatDimension));
          continue;
        }
        if (attribute.getName() == "mhlo.sharding") {
          auto text = dyn_cast<StringAttr>(attribute.getValue());
          std::optional<std::string> packed =
              text ? withPairDimension(text.getValue(), tensorType.getRank(),
                                       concatDimension)
                   : std::nullopt;
          if (packed)
            setAttribute(StringAttr::get(func.getContext(), *packed));
          else
            reject("is not a sharding this rewrites");
          continue;
        }
        if (describesEachDimension(attribute))
          reject("describes each dimension");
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

/// Extracts the real (`part` 0) or imaginary (`part` 1) part of a packed value
/// in the original (unpacked) shape, the inverse of `packParts`.
Value extractPart(Value packed, int part, OpBuilder &builder, Location loc,
                  StringRef concatDimension) {
  Value partWithDimension =
      extractLimb(packed, part, builder, loc, concatDimension);
  auto type = cast<RankedTensorType>(partWithDimension.getType());
  ArrayRef<int64_t> shape = concatDimension == "first"
                                ? type.getShape().drop_front()
                                : type.getShape().drop_back();
  return stablehlo::ReshapeOp::create(
      builder, loc, RankedTensorType::get(shape, type.getElementType()),
      partWithDimension);
}

/// Returns dimension indices of an unpacked value as indices of its packed
/// form, where a leading pair dimension moves each one up.
SmallVector<int64_t> shiftedPastPair(ArrayRef<int64_t> dimensions,
                                     StringRef concatDimension) {
  int64_t shift = concatDimension == "first" ? 1 : 0;
  return llvm::map_to_vector(
      dimensions, [&](int64_t dimension) { return dimension + shift; });
}

/// Returns `startIndices` with a zero start for the pair dimension, so a
/// dynamic slice or update covers both parts.
SmallVector<Value> withPairStartIndex(ValueRange startIndices,
                                      OpBuilder &builder, Location loc,
                                      StringRef concatDimension) {
  Type indexType = startIndices.empty()
                       ? RankedTensorType::get({}, builder.getI64Type())
                       : startIndices.front().getType();
  Value zero = stablehlo::ConstantOp::create(
      builder, loc, cast<ElementsAttr>(builder.getZeroAttr(indexType)));
  SmallVector<Value> result = llvm::to_vector(startIndices);
  result.insert(concatDimension == "first" ? result.begin() : result.end(),
                zero);
  return result;
}

/// Fills the empty `region` with a scalar sum of `elementType` values, the
/// body of a reduce or all-reduce.
void createSumBody(Region &region, Type elementType, OpBuilder &builder,
                   Location loc) {
  OpBuilder::InsertionGuard guard(builder);
  auto scalarType = RankedTensorType::get({}, elementType);
  Block *block =
      builder.createBlock(&region, {}, {scalarType, scalarType}, {loc, loc});
  Value sum = stablehlo::AddOp::create(builder, loc, block->getArgument(0),
                                       block->getArgument(1));
  stablehlo::ReturnOp::create(builder, loc, sum);
}

/// Whether a reduce or all-reduce body sums its two arguments, the one
/// reduction that acts on the real and imaginary parts independently.
bool isSumBody(Region &body) {
  return body.hasOneBlock() &&
         stablehlo::classifyReduceBlockKind(body.front()) ==
             stablehlo::ReduceOpKind::Add;
}

/// The custom calls by which XLA's SPMD partitioner marks a value's sharding
/// and its entry to and exit from manually partitioned code. They move no
/// data, so they apply to the packed value once their `mhlo.sharding` names
/// the pair dimension too.
bool isShardingCustomCall(stablehlo::CustomCallOp op) {
  StringRef target = op.getCallTargetName();
  return target == "Sharding" || target == "SPMDFullToShardShape" ||
         target == "SPMDShardToFullShape";
}

/// The `mhlo.sharding` a sharding custom call gets on the packed value, or
/// nothing if its sharding cannot be rewritten.
std::optional<std::string> packedSharding(stablehlo::CustomCallOp op,
                                          StringRef concatDimension) {
  auto sharding = op->getAttrOfType<StringAttr>("mhlo.sharding");
  if (!sharding)
    return std::nullopt;
  // The sharding describes the global value: the operand of a
  // full-to-shard, the result otherwise. The ranks agree.
  int64_t rank = cast<RankedTensorType>(op->getResult(0).getType()).getRank();
  return withPairDimension(sharding.getValue(), rank, concatDimension);
}

/// The `backend_config` a sharding custom call gets on the packed value (an
/// empty string for none), or nothing for a config this does not understand.
/// JAX writes the dimensions it leaves unconstrained as
/// `unspecified_dims=[...]`; these move past a leading pair dimension.
std::optional<std::string> packedBackendConfig(stablehlo::CustomCallOp op,
                                               StringRef concatDimension) {
  Attribute attribute = op.getBackendConfigAttr();
  if (!attribute)
    return std::string();
  auto config = dyn_cast<StringAttr>(attribute);
  if (!config)
    return std::nullopt;
  if (config.getValue().empty())
    return std::string();
  StringRef text = config.getValue();
  constexpr StringLiteral prefix = "unspecified_dims=[";
  if (!text.consume_front(prefix) || !text.consume_back("]"))
    return std::nullopt;
  if (concatDimension != "first")
    return config.getValue().str();

  SmallVector<StringRef> indices;
  if (!text.empty())
    text.split(indices, ',');
  SmallVector<std::string> shifted;
  for (StringRef index : indices) {
    int64_t dimension;
    if (index.trim().getAsInteger(10, dimension))
      return std::nullopt;
    shifted.push_back(std::to_string(dimension + 1));
  }
  return (prefix + llvm::join(shifted, ",") + "]").str();
}

/// Moves the dimension indices an op carries past a leading pair dimension.
/// Every op `GenericOpConversion` handles needs an overload here.
void shiftDimensionsPastPair(stablehlo::ReshapeOp) {}

void shiftDimensionsPastPair(stablehlo::CollectivePermuteOp) {}

void shiftDimensionsPastPair(mhlo::CopyOp) {}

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
    rewriter.replaceOp(op, extractPart(adaptor.getOperand(), 0, rewriter,
                                       op.getLoc(), concatDimension));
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
    rewriter.replaceOp(op, extractPart(adaptor.getOperand(), 1, rewriter,
                                       op.getLoc(), concatDimension));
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

/// Divides with Smith's algorithm, as XLA does for complex division, so that
/// the lowered program rounds like the complex one. The naive quotient
/// ((ac + bd) + i(bc - ad)) / (c^2 + d^2) rounds differently, which matters
/// where a result is ill-conditioned: in a singular tridiagonal solve it can
/// turn a pivot that complex arithmetic leaves at a tiny nonzero value into
/// an exact zero. With the larger part p of the divisor c + id and the other
/// part q, r = q / p and denominator p + qr:
/// - if |c| >= |d|: ((a + br) + i(b - ar)) / (c + dr);
/// - otherwise:     ((b + ar) - i(a - br)) / (cr + d).
/// The second is the first with a and b swapped and the imaginary part
/// negated. XLA's special cases for a zero or infinite divisor are not
/// reproduced: there the result is NaN where XLA's may be infinite.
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

    Value absC = stablehlo::AbsOp::create(rewriter, loc, c);
    Value absD = stablehlo::AbsOp::create(rewriter, loc, d);
    Value realLarger = stablehlo::CompareOp::create(
        rewriter, loc, absC, absD, stablehlo::ComparisonDirection::GE);

    Value larger = stablehlo::SelectOp::create(rewriter, loc, realLarger, c, d);
    Value smaller =
        stablehlo::SelectOp::create(rewriter, loc, realLarger, d, c);
    Value ratio = stablehlo::DivOp::create(rewriter, loc, smaller, larger);
    Value smallerTimesRatio =
        stablehlo::MulOp::create(rewriter, loc, smaller, ratio);
    Value denominator =
        stablehlo::AddOp::create(rewriter, loc, larger, smallerTimesRatio);

    Value x = stablehlo::SelectOp::create(rewriter, loc, realLarger, a, b);
    Value y = stablehlo::SelectOp::create(rewriter, loc, realLarger, b, a);
    Value yTimesRatio = stablehlo::MulOp::create(rewriter, loc, y, ratio);
    Value xTimesRatio = stablehlo::MulOp::create(rewriter, loc, x, ratio);
    Value realNumerator =
        stablehlo::AddOp::create(rewriter, loc, x, yTimesRatio);
    Value imagNumerator =
        stablehlo::SubtractOp::create(rewriter, loc, y, xTimesRatio);
    Value real =
        stablehlo::DivOp::create(rewriter, loc, realNumerator, denominator);
    Value imagOrNegated =
        stablehlo::DivOp::create(rewriter, loc, imagNumerator, denominator);
    Value negated = stablehlo::NegOp::create(rewriter, loc, imagOrNegated);
    Value imag = stablehlo::SelectOp::create(rewriter, loc, realLarger,
                                             imagOrNegated, negated);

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
    SmallVector<Value> startIndices = withPairStartIndex(
        adaptor.getStartIndices(), rewriter, op.getLoc(), concatDimension);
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

struct SelectOpConversion : public OpConversionPattern<stablehlo::SelectOp> {
  StringRef concatDimension;

  SelectOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                     StringRef concatDimension)
      : OpConversionPattern<stablehlo::SelectOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// A scalar predicate selects both parts at once; a predicate per element
  /// is broadcast along the pair dimension.
  LogicalResult
  matchAndRewrite(stablehlo::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    Value predicate = adaptor.getPred();
    auto predicateType = cast<RankedTensorType>(predicate.getType());
    if (predicateType.getRank() != 0) {
      SmallVector<int64_t> dimensions = shiftedPastPair(
          llvm::to_vector(llvm::seq<int64_t>(0, predicateType.getRank())),
          concatDimension);
      predicate = stablehlo::BroadcastInDimOp::create(
          rewriter, op.getLoc(), outType.clone(predicateType.getElementType()),
          predicate, rewriter.getDenseI64ArrayAttr(dimensions));
    }
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        op, outType, predicate, adaptor.getOnTrue(), adaptor.getOnFalse());
    return success();
  }
};

struct DynamicUpdateSliceOpConversion
    : public OpConversionPattern<stablehlo::DynamicUpdateSliceOp> {
  StringRef concatDimension;

  DynamicUpdateSliceOpConversion(TypeConverter &typeConverter,
                                 MLIRContext *context,
                                 StringRef concatDimension)
      : OpConversionPattern<stablehlo::DynamicUpdateSliceOp>(typeConverter,
                                                             context),
        concatDimension(concatDimension) {}

  /// Updates both parts: index 0 along the pair dimension, which the update
  /// spans.
  LogicalResult
  matchAndRewrite(stablehlo::DynamicUpdateSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> startIndices = withPairStartIndex(
        adaptor.getStartIndices(), rewriter, op.getLoc(), concatDimension);
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<stablehlo::DynamicUpdateSliceOp>(
        op, outType, adaptor.getOperand(), adaptor.getUpdate(), startIndices);
    return success();
  }
};

struct GatherOpConversion : public OpConversionPattern<stablehlo::GatherOp> {
  StringRef concatDimension;

  GatherOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                     StringRef concatDimension)
      : OpConversionPattern<stablehlo::GatherOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Gathers the pair dimension whole, as an offset dimension that lands at
  /// the result's pair dimension. Offset dimensions follow the operand's
  /// uncollapsed dimensions in order, so a first pair dimension is the first
  /// offset dimension and a last one the last.
  LogicalResult
  matchAndRewrite(stablehlo::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    stablehlo::GatherDimensionNumbersAttr numbers = op.getDimensionNumbers();
    int64_t resultPairDimension =
        concatDimension == "first" ? 0 : op.getType().getRank();
    auto packedNumbers = stablehlo::GatherDimensionNumbersAttr::get(
        op.getContext(),
        withPairEntry(shiftedPastPair(numbers.getOffsetDims(), concatDimension),
                      resultPairDimension, concatDimension),
        shiftedPastPair(numbers.getCollapsedSliceDims(), concatDimension),
        shiftedPastPair(numbers.getOperandBatchingDims(), concatDimension),
        numbers.getStartIndicesBatchingDims(),
        shiftedPastPair(numbers.getStartIndexMap(), concatDimension),
        numbers.getIndexVectorDim());

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<stablehlo::GatherOp>(
        op, outType, adaptor.getOperand(), adaptor.getStartIndices(),
        packedNumbers,
        rewriter.getDenseI64ArrayAttr(
            withPairEntry(op.getSliceSizes(), 2, concatDimension)),
        op.getIndicesAreSortedAttr());
    return success();
  }
};

struct ReduceOpConversion : public OpConversionPattern<stablehlo::ReduceOp> {
  StringRef concatDimension;

  ReduceOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                     StringRef concatDimension)
      : OpConversionPattern<stablehlo::ReduceOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Converts a sum of one complex input, the only reduce the target leaves
  /// to this pattern. As for a pad, an initial value whose two parts are an
  /// equal constant, such as zero, starts one sum of the packed tensor that
  /// keeps the pair dimension; otherwise each part is summed from its own
  /// start and the sums are packed.
  LogicalResult
  matchAndRewrite(stablehlo::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = cast<RankedTensorType>(op.getResult(0).getType());
    Type partType =
        cast<ComplexType>(resultType.getElementType()).getElementType();
    Value input = adaptor.getInputs().front();
    Value init = adaptor.getInitValues().front();

    auto sum = [&](Value operand, Value start, ArrayRef<int64_t> dimensions,
                   Type type) -> Value {
      auto reduce = stablehlo::ReduceOp::create(
          rewriter, loc, TypeRange{type}, ValueRange{operand},
          ValueRange{start}, rewriter.getDenseI64ArrayAttr(dimensions));
      createSumBody(reduce.getBody(), partType, rewriter, loc);
      return reduce.getResult(0);
    };

    DenseElementsAttr initValue;
    if (matchPattern(op.getInitValues().front(), m_Constant(&initValue))) {
      auto value = initValue.getSplatValue<Complex<APFloat>>();
      if (value.real().bitwiseIsEqual(value.imag())) {
        Value start = extractPart(init, 0, rewriter, loc, concatDimension);
        rewriter.replaceOp(
            op, sum(input, start,
                    shiftedPastPair(op.getDimensions(), concatDimension),
                    getTypeConverter()->convertType(resultType)));
        return success();
      }
    }

    SmallVector<Value> sums;
    for (int part : {0, 1}) {
      Value operand = extractPart(input, part, rewriter, loc, concatDimension);
      Value start = extractPart(init, part, rewriter, loc, concatDimension);
      sums.push_back(
          sum(operand, start, op.getDimensions(), resultType.clone(partType)));
    }
    rewriter.replaceOp(
        op, packParts(sums[0], sums[1], rewriter, loc, concatDimension));
    return success();
  }
};

/// Converts a complex all-reduce that sums, the only one the target leaves to
/// this pattern, into a real sum of the packed values: the parts sum
/// independently.
struct AllReduceOpConversion
    : public OpConversionPattern<stablehlo::AllReduceOp> {
  using OpConversionPattern<stablehlo::AllReduceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(stablehlo::AllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                resultTypes)))
      return failure();
    OperationState state(op.getLoc(), op->getName());
    state.addOperands(adaptor.getOperands());
    state.addTypes(resultTypes);
    state.addAttributes(op->getAttrs());
    state.addRegion();
    Operation *allReduce = rewriter.create(state);

    Type partType =
        cast<ComplexType>(getElementTypeOrSelf(op->getOperand(0).getType()))
            .getElementType();
    createSumBody(allReduce->getRegion(0), partType, rewriter, op.getLoc());
    rewriter.replaceOp(op, allReduce->getResults());
    return success();
  }
};

struct DotGeneralOpConversion
    : public OpConversionPattern<stablehlo::DotGeneralOp> {
  StringRef concatDimension;

  DotGeneralOpConversion(TypeConverter &typeConverter, MLIRContext *context,
                         StringRef concatDimension)
      : OpConversionPattern<stablehlo::DotGeneralOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Converts a product of two complex operands into four real products with
  /// the same dimension numbers: (a + ib)(c + id) = (ac - bd) + i(ad + bc).
  LogicalResult
  matchAndRewrite(stablehlo::DotGeneralOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value a = extractPart(adaptor.getLhs(), 0, rewriter, loc, concatDimension);
    Value b = extractPart(adaptor.getLhs(), 1, rewriter, loc, concatDimension);
    Value c = extractPart(adaptor.getRhs(), 0, rewriter, loc, concatDimension);
    Value d = extractPart(adaptor.getRhs(), 1, rewriter, loc, concatDimension);

    RankedTensorType resultType = op.getType();
    Type partType = resultType.clone(
        cast<ComplexType>(resultType.getElementType()).getElementType());
    auto dot = [&](Value lhs, Value rhs) -> Value {
      OperationState state(loc, op->getName());
      state.addOperands({lhs, rhs});
      state.addTypes(partType);
      state.addAttributes(op->getAttrs());
      return rewriter.create(state)->getResult(0);
    };
    Value ac = dot(a, c);
    Value bd = dot(b, d);
    Value ad = dot(a, d);
    Value bc = dot(b, c);

    Value real = stablehlo::SubtractOp::create(rewriter, loc, ac, bd);
    Value imag = stablehlo::AddOp::create(rewriter, loc, ad, bc);
    rewriter.replaceOp(op,
                       packParts(real, imag, rewriter, loc, concatDimension));
    return success();
  }
};

struct ShardingCustomCallConversion
    : public OpConversionPattern<stablehlo::CustomCallOp> {
  StringRef concatDimension;

  ShardingCustomCallConversion(TypeConverter &typeConverter,
                               MLIRContext *context, StringRef concatDimension)
      : OpConversionPattern<stablehlo::CustomCallOp>(typeConverter, context),
        concatDimension(concatDimension) {}

  /// Rebuilds a sharding custom call on the packed value, its `mhlo.sharding`
  /// leaving the pair dimension unsplit.
  LogicalResult
  matchAndRewrite(stablehlo::CustomCallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<std::string> sharding = packedSharding(op, concatDimension);
    std::optional<std::string> backendConfig =
        packedBackendConfig(op, concatDimension);
    assert(sharding && backendConfig &&
           "the target leaves only rewritable markers here");

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                resultTypes)))
      return failure();
    OperationState state(op.getLoc(), op->getName());
    state.addOperands(adaptor.getOperands());
    state.addTypes(resultTypes);
    state.addAttributes(op->getAttrs());
    Operation *customCall = rewriter.create(state);
    customCall->setAttr("mhlo.sharding", rewriter.getStringAttr(*sharding));
    if (op.getBackendConfigAttr())
      customCall->setAttr("backend_config",
                          rewriter.getStringAttr(*backendConfig));
    rewriter.replaceOp(op, customCall->getResults());
    return success();
  }
};

/// Converts the types of the values an op carries through itself or its
/// regions (an optimization barrier's operands, a loop's carried values, the
/// values a region returns), leaving what it computes unchanged. The regions
/// move to the rebuilt op and their block arguments take the packed types.
template <typename OpTy>
struct StructuralOpConversion : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &typeConverter = *this->getTypeConverter();
    SmallVector<Type> resultTypes;
    if (failed(typeConverter.convertTypes(op->getResultTypes(), resultTypes)))
      return failure();
    OperationState state(op.getLoc(), op->getName());
    state.addOperands(adaptor.getOperands());
    state.addTypes(resultTypes);
    state.addAttributes(op->getAttrs());
    for (unsigned index = 0; index < op->getNumRegions(); ++index)
      state.addRegion();
    Operation *rebuilt = rewriter.create(state);

    for (auto [region, rebuiltRegion] :
         llvm::zip_equal(op->getRegions(), rebuilt->getRegions())) {
      rewriter.inlineRegionBefore(region, rebuiltRegion, rebuiltRegion.end());
      if (failed(rewriter.convertRegionTypes(&rebuiltRegion, typeConverter)))
        return failure();
    }
    rewriter.replaceOp(op, rebuilt->getResults());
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
        stablehlo::DynamicSliceOp, stablehlo::ConcatenateOp, chlo::ConjOp,
        stablehlo::SelectOp, stablehlo::DynamicUpdateSliceOp,
        stablehlo::GatherOp, stablehlo::CollectivePermuteOp,
        stablehlo::OptimizationBarrierOp>(isLegalOp);
    // A loop or case whose regions carry complex values converts with them,
    // terminators included. Other region-holding ops either rebuild their
    // bodies (sums) or keep them whole.
    target.addDynamicallyLegalOp<stablehlo::WhileOp, stablehlo::CaseOp>(
        [&](Operation *op) {
          return isLegalOp(op) &&
                 llvm::all_of(op->getRegions(), [&](Region &region) {
                   return typeConverter.isLegal(&region);
                 });
        });
    target.addDynamicallyLegalOp<stablehlo::ReturnOp>(
        [&](stablehlo::ReturnOp terminator) {
          return isLegalOp(terminator) ||
                 !isa<stablehlo::WhileOp, stablehlo::CaseOp>(
                     terminator->getParentOp());
        });
    // The forms below have no conversion and stay complex, like ops without a
    // pattern:
    // - a constant whose value is not a `DenseElementsAttr`, such as
    //   `dense_resource`;
    // - with the pair dimension first, a collective mixing complex and real
    //   operands, since its one dimension index cannot move past a pair
    //   dimension only some operands have;
    // - a reduce or all-reduce other than a sum, or a reduce of several
    //   inputs, or an all-reduce mixing complex and real operands;
    // - a dot_general with a real operand;
    // - a custom call other than a sharding marker, or one whose
    //   `mhlo.sharding` or `backend_config` is not understood;
    // - by default, any sharding marker or mhlo.copy: XLA's partitioner puts
    //   them between a complex argument and a call, both of which then keep
    //   their complex types.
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
    // A reduction that stays keeps its body as it is too.
    auto reduceStays = [&](stablehlo::ReduceOp reduce) {
      return isLegalOp(reduce) || reduce.getInputs().size() != 1 ||
             !isSumBody(reduce.getBody());
    };
    target.addDynamicallyLegalOp<stablehlo::ReduceOp>(reduceStays);
    target.markOpRecursivelyLegal<stablehlo::ReduceOp>(reduceStays);
    auto allReduceStays = [&](stablehlo::AllReduceOp allReduce) {
      return isLegalOp(allReduce) || mixesComplexAndReal(allReduce) ||
             !isSumBody(allReduce.getComputation());
    };
    target.addDynamicallyLegalOp<stablehlo::AllReduceOp>(allReduceStays);
    target.markOpRecursivelyLegal<stablehlo::AllReduceOp>(allReduceStays);
    // Ops with a computation region and no conversion keep their bodies
    // whole, so a complex add in a scatter's combiner is not converted apart
    // from the scatter. A converted value feeding one is then reported at the
    // op itself.
    target.addLegalOp<stablehlo::ScatterOp, stablehlo::ReduceWindowOp,
                      stablehlo::SelectAndScatterOp, stablehlo::MapOp,
                      stablehlo::SortOp, stablehlo::ReduceScatterOp>();
    target.markOpRecursivelyLegal<
        stablehlo::ScatterOp, stablehlo::ReduceWindowOp,
        stablehlo::SelectAndScatterOp, stablehlo::MapOp, stablehlo::SortOp,
        stablehlo::ReduceScatterOp>();
    target.addDynamicallyLegalOp<stablehlo::DotGeneralOp>(
        [&](stablehlo::DotGeneralOp dot) {
          return isLegalOp(dot) || !isComplexType(dot.getLhs().getType()) ||
                 !isComplexType(dot.getRhs().getType());
        });
    target.addDynamicallyLegalOp<mhlo::CopyOp>([&](mhlo::CopyOp copy) {
      return isLegalOp(copy) || !packFunctionBoundaries;
    });
    target.addDynamicallyLegalOp<stablehlo::CustomCallOp>(
        [&](stablehlo::CustomCallOp customCall) {
          return isLegalOp(customCall) || !packFunctionBoundaries ||
                 !isShardingCustomCall(customCall) ||
                 !packedSharding(customCall, concatDimension) ||
                 !packedBackendConfig(customCall, concatDimension);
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
                 GenericOpConversion<stablehlo::AllToAllOp>,
                 GenericOpConversion<stablehlo::CollectivePermuteOp>,
                 GenericOpConversion<mhlo::CopyOp>, SelectOpConversion,
                 DynamicUpdateSliceOpConversion, GatherOpConversion,
                 ReduceOpConversion, DotGeneralOpConversion,
                 ShardingCustomCallConversion>(typeConverter, context,
                                               concatDimension);
    patterns
        .add<AllReduceOpConversion, StructuralOpConversion<stablehlo::WhileOp>,
             StructuralOpConversion<stablehlo::CaseOp>,
             StructuralOpConversion<stablehlo::ReturnOp>,
             StructuralOpConversion<stablehlo::OptimizationBarrierOp>>(
            typeConverter, context);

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
            Value real = extractPart(packedVal, 0, b_ret, loc, concatDimension);
            Value imag = extractPart(packedVal, 1, b_ret, loc, concatDimension);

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
