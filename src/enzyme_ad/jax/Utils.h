#pragma once

#include "Enzyme/MLIR/Interfaces/Utils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include <llvm/Support/LogicalResult.h>
#include <mlir/IR/Value.h>

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"

#include "absl/status/status.h"

#include "shardy/dialect/sdy/ir/utils.h"

#include "src/enzyme_ad/jax/Dialect/Ops.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-braces"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-braces"
#endif
#include "stablehlo/dialect/StablehloOps.h"
#ifdef __clang__
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif

#include <deque>

#if (defined(_WIN32) || defined(__CYGWIN__)) &&                                \
    !defined(MLIR_CAPI_ENABLE_WINDOWS_DLL_DECLSPEC)
// Visibility annotations disabled.
#define MLIR_CAPI_EXPORTED
#elif defined(_WIN32) || defined(__CYGWIN__)
// Windows visibility declarations.
#if MLIR_CAPI_BUILDING_LIBRARY
#define MLIR_CAPI_EXPORTED __declspec(dllexport)
#else
#define MLIR_CAPI_EXPORTED __declspec(dllimport)
#endif
#else
// Non-windows: use visibility attributes.
#define MLIR_CAPI_EXPORTED __attribute__((visibility("default")))
#endif

namespace mlir {
namespace enzyme {

/// Returns true if replacing uses of `fromValue` with `toValue` preserves any
/// explicit `sdy.sharding` or `mhlo.sharding` annotation attached to
/// `fromValue`.
bool hasCompatibleSharding(Value fromValue, Value toValue);

/// Get the entry block of the nearest enclosing allocation scope or isolated
/// operation. Return nullptr if there is no such operation.
Block *getAllocaBlock(Operation *op);

/// Returns `name` as a valid PTX identifier: every character outside
/// [A-Za-z0-9_$] is replaced by '_', and a leading digit is prefixed by '_'.
std::string getLegalPTXIdentifier(StringRef name);

llvm::Expected<void *> lookupSymbol(const char *name);
extern "C" MLIR_CAPI_EXPORTED void EnzymeJaXMapSymbol(const char *name,
                                                      void *symbol);

// The scalar an LLVM aggregate is made of, and the path to each of its leaves
// in memory order, when every leaf is that one scalar and the layout holds no
// padding; nullopt otherwise.
std::optional<Type>
homogeneousLeaves(Type type, const DataLayout &dataLayout,
                  SmallVectorImpl<SmallVector<int64_t>> &paths);

void commonLowerUpdateWithoutCorners(enzymexla::UpdateWithoutCornersOp extend,
                                     PatternRewriter &rewriter);

inline constexpr StringLiteral kSpmdInternalOpPrefix = "_SPMDInternalOp_";
inline constexpr StringLiteral kSpmdInternalOpMultiRotate =
    "_SPMDInternalOp_MultiRotate";
inline constexpr StringLiteral kSpmdInternalOpRotateRight =
    "_SPMDInternalOp_RotateRight";
inline constexpr StringLiteral kSpmdInternalOpMultiPad =
    "_SPMDInternalOp_MultiPad";
inline constexpr StringLiteral kSpmdInternalOpMultiSlice =
    "_SPMDInternalOp_MultiSlice";
inline constexpr StringLiteral kSpmdInternalOpWrap = "_SPMDInternalOp_Wrap";

enum class SpmdInternalOpKind {
  None,
  MultiRotate,
  RotateRight,
  MultiPad,
  MultiSlice,
  Wrap,
};

inline SpmdInternalOpKind classifySpmdInternalOp(stablehlo::CustomCallOp call) {
  return llvm::StringSwitch<SpmdInternalOpKind>(call.getCallTargetName())
      .Case(kSpmdInternalOpMultiRotate, SpmdInternalOpKind::MultiRotate)
      .Case(kSpmdInternalOpRotateRight, SpmdInternalOpKind::RotateRight)
      .Case(kSpmdInternalOpMultiPad, SpmdInternalOpKind::MultiPad)
      .Case(kSpmdInternalOpMultiSlice, SpmdInternalOpKind::MultiSlice)
      .Case(kSpmdInternalOpWrap, SpmdInternalOpKind::Wrap)
      .Default(SpmdInternalOpKind::None);
}

/// Returns true if `op` performs an explicit halo exchange or SPMD collective
/// window operation whose operand should not be redirected through another
/// MultiRotate's neutral result.
inline bool isHaloExchangeOp(Operation *op) {
  if (isa<enzymexla::RotateOp, enzymexla::MultiRotateOp,
          enzymexla::MultiSliceOp, enzymexla::MultiPadOp, enzymexla::WrapOp,
          enzymexla::ExtendOp>(op))
    return true;
  if (auto call = dyn_cast<stablehlo::CustomCallOp>(op))
    return call.getCallTargetName().starts_with(kSpmdInternalOpPrefix);
  return false;
}

using namespace ::mlir::enzyme::oputils;

template <typename T> inline Attribute makeAttr(mlir::Type elemType, T val) {
  if (auto TT = dyn_cast<RankedTensorType>(elemType))
    return SplatElementsAttr::get(
        TT, ArrayRef(makeAttr<T>(TT.getElementType(), val)));

  if (isa<FloatType>(elemType)) {
    return FloatAttr::get(elemType, val);
  } else if (isa<IntegerType>(elemType)) {
    return IntegerAttr::get(elemType, val);
  } else if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    auto elementType = complexType.getElementType();
    auto realAttr = makeAttr(elementType, val);
    auto imagAttr = makeAttr(elementType, 0);

    SmallVector<Attribute> complexVals = {realAttr, imagAttr};
    return ArrayAttr::get(elemType.getContext(), complexVals);
  } else {
    llvm_unreachable("Unsupported type");
  }
}

template <> inline Attribute makeAttr(mlir::Type elemType, llvm::APFloat val) {
  if (auto TT = dyn_cast<RankedTensorType>(elemType))
    return SplatElementsAttr::get(
        TT, ArrayRef(makeAttr<llvm::APFloat>(TT.getElementType(), val)));

  return FloatAttr::get(elemType, val);
}

template <> inline Attribute makeAttr(mlir::Type elemType, llvm::APInt val) {
  if (auto TT = dyn_cast<RankedTensorType>(elemType))
    return SplatElementsAttr::get(
        TT, ArrayRef(makeAttr<llvm::APInt>(TT.getElementType(), val)));

  return IntegerAttr::get(elemType, val);
}

// matcher for complex numbers. should probably be upstreamed at some point.
// https://github.com/llvm/llvm-project/blob/be6fc0092e44c7fa3981639cbfe692c78a5eb418/mlir/include/mlir/IR/Matchers.h#L162
struct constant_complex_value_binder {
  FloatAttr::ValueType *bindRealValue;
  FloatAttr::ValueType *bindImagValue;

  constant_complex_value_binder(FloatAttr::ValueType *realValue,
                                FloatAttr::ValueType *imagValue)
      : bindRealValue(realValue), bindImagValue(imagValue) {}

  bool match(Attribute attr) const {
    if (auto splatAttr = dyn_cast<SplatElementsAttr>(attr)) {
      return match(splatAttr.getSplatValue<Attribute>());
    }

    auto arrayAttr = dyn_cast<ArrayAttr>(attr);
    if (!arrayAttr || arrayAttr.size() != 2)
      return false;

    auto realAttr = dyn_cast<FloatAttr>(arrayAttr.getValue()[0]);
    auto imagAttr = dyn_cast<FloatAttr>(arrayAttr.getValue()[1]);

    if (!realAttr || !imagAttr)
      return false;

    *bindRealValue = realAttr.getValue();
    *bindImagValue = imagAttr.getValue();
    return true;
  }

  bool match(Operation *op) const {
    Attribute attr;
    if (!mlir::detail::constant_op_binder<Attribute>(&attr).match(op))
      return false;

    Type type = op->getResult(0).getType();
    if (isa<ComplexType, VectorType, RankedTensorType>(type))
      return match(attr);

    return false;
  }
};

struct constant_complex_predicate_matcher {
  bool (*predicate)(const APFloat &, const APFloat &);

  bool match(Attribute attr) const {
    APFloat realValue(APFloat::Bogus());
    APFloat imagValue(APFloat::Bogus());
    return constant_complex_value_binder(&realValue, &imagValue).match(attr) &&
           predicate(realValue, imagValue);
  }

  bool match(Operation *op) const {
    APFloat realValue(APFloat::Bogus());
    APFloat imagValue(APFloat::Bogus());
    return constant_complex_value_binder(&realValue, &imagValue).match(op) &&
           predicate(realValue, imagValue);
  }
};

inline constant_complex_predicate_matcher m_AnyZeroComplex() {
  return {[](const APFloat &realValue, const APFloat &imagValue) {
    return realValue.isZero() && imagValue.isZero();
  }};
}

inline constant_complex_predicate_matcher m_AnyZeroRealComplex() {
  return {[](const APFloat &realValue, const APFloat &imagValue) {
    return realValue.isZero();
  }};
}

inline constant_complex_predicate_matcher m_AnyZeroImagComplex() {
  return {[](const APFloat &realValue, const APFloat &imagValue) {
    return imagValue.isZero();
  }};
}

inline ::mlir::detail::constant_int_predicate_matcher m_NegOne() {
  return {[](const APInt &value) { return value == -1; }};
}

inline ::mlir::detail::constant_int_predicate_matcher m_AllOnes() {
  return {[](const APInt &value) { return value.isAllOnes(); }};
}

inline ::mlir::detail::constant_float_predicate_matcher m_NegOneFloat() {
  return {[](const APFloat &value) { return value.isExactlyValue(-1.0); }};
}

static inline mlir::scf::IfOp cloneWithResults(mlir::scf::IfOp op,
                                               mlir::OpBuilder &rewriter,
                                               mlir::IRMapping mapping = {}) {
  using namespace mlir;
  return scf::IfOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                           mapping.lookupOrDefault(op.getCondition()), true);
}
static inline mlir::affine::AffineIfOp
cloneWithResults(mlir::affine::AffineIfOp op, mlir::OpBuilder &rewriter,
                 mlir::IRMapping mapping = {}) {
  using namespace mlir;
  SmallVector<mlir::Value> lower;
  for (auto o : op.getOperands())
    lower.push_back(mapping.lookupOrDefault(o));
  return affine::AffineIfOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                                    op.getIntegerSet(), lower, true);
}

static inline mlir::scf::IfOp cloneWithoutResults(mlir::scf::IfOp op,
                                                  mlir::OpBuilder &rewriter,
                                                  mlir::IRMapping mapping = {},
                                                  mlir::TypeRange types = {}) {
  using namespace mlir;
  return scf::IfOp::create(rewriter, op.getLoc(), types,
                           mapping.lookupOrDefault(op.getCondition()), true);
}
static inline mlir::affine::AffineIfOp
cloneWithoutResults(mlir::affine::AffineIfOp op, mlir::OpBuilder &rewriter,
                    mlir::IRMapping mapping = {}, mlir::TypeRange types = {}) {
  using namespace mlir;
  SmallVector<mlir::Value> lower;
  for (auto o : op.getOperands())
    lower.push_back(mapping.lookupOrDefault(o));
  return affine::AffineIfOp::create(rewriter, op.getLoc(), types,
                                    op.getIntegerSet(), lower, true);
}

static inline mlir::scf::ForOp
cloneWithoutResults(mlir::scf::ForOp op, mlir::OpBuilder &rewriter,
                    mlir::IRMapping mapping = {}, mlir::ValueRange inits = {}) {
  using namespace mlir;
  auto newFor = scf::ForOp::create(
      rewriter, op.getLoc(), mapping.lookupOrDefault(op.getLowerBound()),
      mapping.lookupOrDefault(op.getUpperBound()),
      mapping.lookupOrDefault(op.getStep()), inits);
  for (auto attr : op->getDiscardableAttrs())
    newFor->setAttr(attr.getName(), attr.getValue());
  return newFor;
}
static inline mlir::affine::AffineForOp
cloneWithoutResults(mlir::affine::AffineForOp op, mlir::OpBuilder &rewriter,
                    mlir::IRMapping mapping = {}, mlir::ValueRange inits = {}) {
  using namespace mlir;
  SmallVector<Value> lower;
  for (auto o : op.getLowerBoundOperands())
    lower.push_back(mapping.lookupOrDefault(o));
  SmallVector<Value> upper;
  for (auto o : op.getUpperBoundOperands())
    upper.push_back(mapping.lookupOrDefault(o));
  auto newFor = affine::AffineForOp::create(
      rewriter, op.getLoc(), lower, op.getLowerBoundMap(), upper,
      op.getUpperBoundMap(), op.getStepAsInt(), inits);
  for (auto attr : op->getDiscardableAttrs())
    newFor->setAttr(attr.getName(), attr.getValue());
  return newFor;
}

static inline void clearBlock(mlir::Block *block,
                              mlir::PatternRewriter &rewriter) {
  for (auto &op : llvm::make_early_inc_range(llvm::reverse(*block))) {
    assert(op.use_empty() && "expected 'op' to have no uses");
    rewriter.eraseOp(&op);
  }
}

static inline mlir::Block *getThenBlock(mlir::scf::IfOp op) {
  return op.thenBlock();
}
static inline mlir::Block *getThenBlock(mlir::affine::AffineIfOp op) {
  return op.getThenBlock();
}
static inline mlir::Block *getElseBlock(mlir::scf::IfOp op) {
  return op.elseBlock();
}
static inline mlir::Block *getElseBlock(mlir::affine::AffineIfOp op) {
  if (op.hasElse())
    return op.getElseBlock();
  else
    return nullptr;
}

static inline mlir::Region &getThenRegion(mlir::scf::IfOp op) {
  return op.getThenRegion();
}
static inline mlir::Region &getThenRegion(mlir::affine::AffineIfOp op) {
  return op.getThenRegion();
}
static inline mlir::Region &getElseRegion(mlir::scf::IfOp op) {
  return op.getElseRegion();
}
static inline mlir::Region &getElseRegion(mlir::affine::AffineIfOp op) {
  return op.getElseRegion();
}

static inline mlir::scf::YieldOp getThenYield(mlir::scf::IfOp op) {
  return op.thenYield();
}
static inline mlir::affine::AffineYieldOp
getThenYield(mlir::affine::AffineIfOp op) {
  return llvm::cast<mlir::affine::AffineYieldOp>(
      op.getThenBlock()->getTerminator());
}
static inline mlir::scf::YieldOp getElseYield(mlir::scf::IfOp op) {
  return op.elseYield();
}
static inline mlir::affine::AffineYieldOp
getElseYield(mlir::affine::AffineIfOp op) {
  return llvm::cast<mlir::affine::AffineYieldOp>(
      op.getElseBlock()->getTerminator());
}

static inline bool inBound(mlir::scf::IfOp op, mlir::Value v) {
  return op.getCondition() == v;
}
static inline bool inBound(mlir::affine::AffineIfOp op, mlir::Value v) {
  return llvm::any_of(op.getOperands(), [&](mlir::Value e) { return e == v; });
}
static inline bool inBound(mlir::scf::ForOp op, mlir::Value v) {
  return op.getUpperBound() == v;
}
static inline bool inBound(mlir::affine::AffineForOp op, mlir::Value v) {
  return llvm::any_of(op.getUpperBoundOperands(),
                      [&](mlir::Value e) { return e == v; });
}
static inline bool hasElse(mlir::scf::IfOp op) {
  return op.getElseRegion().getBlocks().size() > 0;
}
static inline bool hasElse(mlir::affine::AffineIfOp op) {
  return op.getElseRegion().getBlocks().size() > 0;
}

bool collectEffects(
    mlir::Operation *op,
    llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance> &effects,
    bool ignoreBarriers);

bool getEffectsBefore(
    mlir::Operation *op,
    llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance> &effects,
    bool stopAtBarrier);

bool getEffectsAfter(
    mlir::Operation *op,
    llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance> &effects,
    bool stopAtBarrier);

bool mayReadFrom(mlir::Operation *, mlir::Value);
bool mayWriteTo(mlir::Operation *, mlir::Value, bool ignoreBarrier = false);
bool isStackAlloca(mlir::Value v);

template <typename AttrTy, typename T>
SmallVector<Attribute> getUpdatedAttrList(Value val, StringRef attrName,
                                          T unknownValue, T newValue) {
  auto ctx = val.getContext();

  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    return {AttrTy::get(ctx, newValue)};
  }

  auto op = val.getDefiningOp();
  assert(op);

  auto resultNumber = cast<OpResult>(val).getResultNumber();

  auto arrayAttr = op->template getAttrOfType<ArrayAttr>(attrName);

  SmallVector<Attribute> newAttrs;

  // if arrayAttr size doesn't match invalidate the results. can happen
  // for ops like while where the inputs/results were modified
  if (!arrayAttr || arrayAttr.size() != op->getNumResults()) {
    auto unknownAttr = AttrTy::get(ctx, unknownValue);

    for (auto i = 0; i < op->getNumResults(); i++) {
      newAttrs.push_back(unknownAttr);
    }
  } else {
    Attribute attr = arrayAttr[resultNumber];
    auto enumAttr = dyn_cast<AttrTy>(attr);
    (void)enumAttr;
    assert(enumAttr && "Expected guaranteed analysis result");

    newAttrs = SmallVector<Attribute>(arrayAttr.begin(), arrayAttr.end());
    assert(newAttrs.size() == op->getNumResults());
  }

  newAttrs[resultNumber] = AttrTy::get(ctx, newValue);
  return newAttrs;
}

template <typename AttrTy, typename T>
T getAttributeFromIR(Value val, StringRef attrName, T unknownValue) {
  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    auto parentOp = blockArg.getOwner()->getParentOp();
    if (!parentOp) {
      return unknownValue;
    }

    auto funcOpInterface = dyn_cast<mlir::FunctionOpInterface>(parentOp);
    if (!funcOpInterface) {
      return unknownValue;
    }

    auto argAttrs = funcOpInterface.getArgAttrs(blockArg.getArgNumber());
    for (auto attr : argAttrs) {
      if (attr.getName() == attrName) {
        auto enumAttr = dyn_cast<AttrTy>(attr.getValue());
        assert(enumAttr && "Expected guaranteed analysis result");
        return enumAttr.getValue();
      }
    }

    return unknownValue;
  }

  auto op = val.getDefiningOp();
  assert(op);

  auto arrayAttr = op->template getAttrOfType<ArrayAttr>(attrName);
  if (!arrayAttr || arrayAttr.size() != op->getNumResults()) {
    return unknownValue;
  }

  auto opResult = dyn_cast<OpResult>(val);
  if (!opResult) {
    return unknownValue;
  }

  auto attr = arrayAttr[opResult.getResultNumber()];
  auto enumAttr = dyn_cast<AttrTy>(attr);
  assert(enumAttr && "Expected guaranteed analysis result");
  return enumAttr.getValue();
}

/// Marks a `stablehlo.while` that belongs to the scaffold checkpointed
/// reverse-mode AD builds around one checkpoint segment -- the forward
/// recompute, the reverse sweep, or the outer walk over segments.
///
/// Such a loop exists *in order to* bound peak memory: checkpointing pays
/// recompute so that only one segment's intermediates are live at a time. Any
/// rewrite that materializes its iteration space -- batching, fission,
/// unrolling -- undoes exactly that trade and rebuilds the full tape the loop
/// was created to avoid. Passes that would do so must skip loops carrying this
/// attribute; see `isCheckpointSegmentLoop`.
constexpr llvm::StringLiteral kCheckpointSegmentAttrName =
    "enzymexla.checkpoint_segment";

inline void markCheckpointSegmentLoop(mlir::Operation *op) {
  op->setAttr(kCheckpointSegmentAttrName,
              mlir::UnitAttr::get(op->getContext()));
}

/// Marks a `stablehlo.while` whose iteration space must not be materialized
/// (via unrolling, batch fission, or reduction lifting) because the loop exists
/// to bound peak memory (for example, a strip-mined chunk loop).
constexpr llvm::StringLiteral kNoLoopMaterializationAttrName =
    "enzymexla.no_loop_materialization";

inline void markNoLoopMaterialization(mlir::Operation *op) {
  op->setAttr(kNoLoopMaterializationAttrName,
              mlir::UnitAttr::get(op->getContext()));
}

/// True if `op` explicitly opts out of loop-iteration-space materialization.
inline bool hasNoLoopMaterialization(mlir::Operation *op) {
  return op->hasAttr(kNoLoopMaterializationAttrName);
}

/// True if `op` is a checkpoint-segment loop whose iteration space must not be
/// materialized. See `markCheckpointSegmentLoop` for the rationale.
inline bool isCheckpointSegmentLoop(mlir::Operation *op) {
  return op->hasAttr(kCheckpointSegmentAttrName);
}

/// True if `op`'s iteration space must not be materialized, either because it
/// carries `enzymexla.no_loop_materialization` or because it is a checkpoint
/// segment loop (`enzymexla.checkpoint_segment`).
inline bool shouldNotMaterializeLoop(mlir::Operation *op) {
  return hasNoLoopMaterialization(op) || isCheckpointSegmentLoop(op);
}

/// True if `op` must not have its iteration space materialized, or encloses a
/// loop that must not.
///
/// The mark is not guaranteed to survive on every loop of a scaffold. A
/// rewrite that has to widen a loop -- to carry checkpoint snapshots out,
/// say -- cannot mutate results in place, so it builds a fresh op, and a fresh
/// op does not inherit discardable attributes. An outer loop can therefore
/// lose the mark while a nested loop inside it keeps it.
///
/// Materializing the outer loop rebuilds the same full iteration space as
/// materializing the inner one, so enclosing a marked loop counts the same as
/// carrying the mark.
inline bool isOrContainsNonMaterializableLoop(mlir::Operation *op) {
  if (shouldNotMaterializeLoop(op))
    return true;
  return op
      ->walk([](mlir::Operation *nested) {
        // Only an op with regions can be a loop; the attribute lookups are too
        // slow to run on every op of a large body.
        return nested->getNumRegions() != 0 && shouldNotMaterializeLoop(nested)
                   ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

/// Get bounds attribute from IR at the attribute's native width/signedness.
/// Bounds are stored as ArrayAttr with two IntegerAttr elements [min, max]
/// under the attribute name "enzymexla.bounds". Returns nullopt if not found
/// or malformed.
inline std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getBoundsFromIR(Value val) {
  auto extractPair = [](ArrayAttr boundsAttr)
      -> std::optional<std::pair<llvm::APSInt, llvm::APSInt>> {
    if (!boundsAttr || boundsAttr.size() != 2)
      return std::nullopt;
    auto minAttr = dyn_cast<IntegerAttr>(boundsAttr[0]);
    auto maxAttr = dyn_cast<IntegerAttr>(boundsAttr[1]);
    if (!minAttr || !maxAttr)
      return std::nullopt;
    bool minUns = minAttr.getType().isUnsignedInteger();
    bool maxUns = maxAttr.getType().isUnsignedInteger();
    return std::make_pair(llvm::APSInt(minAttr.getValue(), minUns),
                          llvm::APSInt(maxAttr.getValue(), maxUns));
  };

  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    auto parentOp = blockArg.getOwner()->getParentOp();
    if (!parentOp)
      return std::nullopt;

    auto funcOpInterface = dyn_cast<mlir::FunctionOpInterface>(parentOp);
    if (!funcOpInterface)
      return std::nullopt;

    auto argAttrs = funcOpInterface.getArgAttrs(blockArg.getArgNumber());
    for (auto attr : argAttrs) {
      if (attr.getName() == "enzymexla.bounds")
        return extractPair(dyn_cast<ArrayAttr>(attr.getValue()));
    }
    return std::nullopt;
  }

  auto op = val.getDefiningOp();
  if (!op)
    return std::nullopt;

  auto boundsAttr = op->getAttrOfType<ArrayAttr>("enzymexla.bounds");
  if (!boundsAttr || boundsAttr.size() != op->getNumResults())
    return std::nullopt;

  auto opResult = dyn_cast<OpResult>(val);
  if (!opResult)
    return std::nullopt;

  return extractPair(
      dyn_cast<ArrayAttr>(boundsAttr[opResult.getResultNumber()]));
}

/// Get bounds attribute from IR, sign/zero-extended or truncated to `bitWidth`.
inline std::optional<std::pair<APInt, APInt>>
getBoundsFromIR(Value val, unsigned bitWidth) {
  auto bounds = getBoundsFromIR(val);
  if (!bounds)
    return std::nullopt;
  return std::make_pair(bounds->first.extOrTrunc(bitWidth),
                        bounds->second.extOrTrunc(bitWidth));
}

/// Returns true if values of `ty` are ordered and extended as unsigned. `i1` is
/// a boolean in StableHLO (0 or 1, zero-extended), not a signed integer holding
/// -1 or 0, but `IntegerType::isUnsigned()` is false for it.
inline bool isUnsignedOrBool(IntegerType ty) {
  return ty.isUnsigned() || ty.getWidth() == 1;
}

/// Largest number of elements of a non-splat constant that analyses scan.
inline constexpr int64_t kMaxNonSplatConstantElements = 4096;

/// Path-sensitive range constraint on an integer tensor value `var` (used by
/// `getProvableIntegerRange` when descending into `stablehlo.select` arms).
struct IntegerRangeConstraint {
  Value var;
  llvm::APSInt lo;
  llvm::APSInt hi;
  const IntegerRangeConstraint *prev = nullptr;
};

namespace detail {

/// Returns true if `cmpType` (from `stablehlo.compare`) uses the same
/// signedness as `isUns`.
inline bool
compareSignednessMatches(std::optional<stablehlo::ComparisonType> cmpType,
                         bool isUns) {
  if (!cmpType || *cmpType == stablehlo::ComparisonType::NOTYPE)
    return true;
  return isUns ? (*cmpType == stablehlo::ComparisonType::UNSIGNED)
               : (*cmpType == stablehlo::ComparisonType::SIGNED);
}

inline stablehlo::ComparisonDirection
flipCompareDirection(stablehlo::ComparisonDirection dir) {
  switch (dir) {
  case stablehlo::ComparisonDirection::LT:
    return stablehlo::ComparisonDirection::GT;
  case stablehlo::ComparisonDirection::LE:
    return stablehlo::ComparisonDirection::GE;
  case stablehlo::ComparisonDirection::GT:
    return stablehlo::ComparisonDirection::LT;
  case stablehlo::ComparisonDirection::GE:
    return stablehlo::ComparisonDirection::LE;
  case stablehlo::ComparisonDirection::EQ:
  case stablehlo::ComparisonDirection::NE:
    return dir;
  }
  llvm_unreachable("unhandled ComparisonDirection");
}

/// If `arg` is the scalar induction variable of a simple counting
/// `stablehlo.while` loop (`arg = init`, body returns `arg +/- c`, cond
/// compares `arg` to constant `limit` with no wraparound), returns its
/// inclusive `[lo, hi]` range inside the loop body.
inline std::optional<std::pair<llvm::APSInt, llvm::APSInt>>
getWhileInductionVarRange(BlockArgument arg, IntegerType ety) {
  auto ty = dyn_cast<RankedTensorType>(arg.getType());
  if (!ty || !ty.hasStaticShape() || ty.getNumElements() != 1)
    return std::nullopt;
  Block *bodyBlock = arg.getOwner();
  auto whileOp = dyn_cast_or_null<stablehlo::WhileOp>(bodyBlock->getParentOp());
  if (!whileOp || &whileOp.getBody().front() != bodyBlock)
    return std::nullopt;

  unsigned width = ety.getWidth();
  bool isUns = isUnsignedOrBool(ety);
  unsigned argIdx = arg.getArgNumber();

  SplatElementsAttr initAttr;
  if (!matchPattern(whileOp->getOperand(argIdx), m_Constant(&initAttr)))
    return std::nullopt;
  llvm::APSInt start(initAttr.getSplatValue<APInt>(), isUns);

  auto bodyRet = dyn_cast<stablehlo::ReturnOp>(bodyBlock->getTerminator());
  if (!bodyRet || argIdx >= bodyRet.getNumOperands())
    return std::nullopt;
  Operation *stepOp = bodyRet.getOperand(argIdx).getDefiningOp();
  if (!stepOp)
    return std::nullopt;

  // Decode `arg + step` / `arg - step` into direction (`isDec`) and positive
  // magnitude `mag`.
  bool isDec = false;
  APInt mag(width, 0);
  if (auto addOp = dyn_cast<stablehlo::AddOp>(stepOp)) {
    SplatElementsAttr stepAttr;
    if (addOp.getLhs() == arg &&
        matchPattern(addOp.getRhs(), m_Constant(&stepAttr))) {
      mag = stepAttr.getSplatValue<APInt>();
    } else if (addOp.getRhs() == arg &&
               matchPattern(addOp.getLhs(), m_Constant(&stepAttr))) {
      mag = stepAttr.getSplatValue<APInt>();
    } else {
      return std::nullopt;
    }
    if (mag.isZero())
      return std::nullopt;
    if (!isUns && mag.isNegative()) {
      if (mag.isMinSignedValue())
        return std::nullopt;
      isDec = true;
      mag = -mag;
    }
  } else if (auto subOp = dyn_cast<stablehlo::SubtractOp>(stepOp)) {
    SplatElementsAttr stepAttr;
    if (subOp.getLhs() != arg ||
        !matchPattern(subOp.getRhs(), m_Constant(&stepAttr)))
      return std::nullopt;
    mag = stepAttr.getSplatValue<APInt>();
    if (mag.isZero())
      return std::nullopt;
    if (!isUns && mag.isNegative()) {
      if (mag.isMinSignedValue())
        return std::nullopt;
      isDec = false;
      mag = -mag;
    } else {
      isDec = true;
    }
  } else {
    return std::nullopt;
  }

  Block &condBlock = whileOp.getCond().front();
  auto condRet = dyn_cast<stablehlo::ReturnOp>(condBlock.getTerminator());
  if (!condRet || condRet.getNumOperands() != 1)
    return std::nullopt;
  auto cmp = condRet.getOperand(0).getDefiningOp<stablehlo::CompareOp>();
  if (!cmp || !compareSignednessMatches(cmp.getCompareType(), isUns))
    return std::nullopt;

  Value condArg = condBlock.getArgument(argIdx);
  SplatElementsAttr limitAttr;
  auto dir = cmp.getComparisonDirection();
  if (cmp.getLhs() == condArg &&
      matchPattern(cmp.getRhs(), m_Constant(&limitAttr))) {
    // Keep `dir`.
  } else if (cmp.getRhs() == condArg &&
             matchPattern(cmp.getLhs(), m_Constant(&limitAttr))) {
    dir = flipCompareDirection(dir);
  } else {
    return std::nullopt;
  }

  llvm::APSInt limit(limitAttr.getSplatValue<APInt>(), isUns);
  llvm::APSInt tMin(
      isUns ? APInt::getZero(width) : APInt::getSignedMinValue(width), isUns);
  llvm::APSInt tMax(isUns ? APInt::getMaxValue(width)
                          : APInt::getSignedMaxValue(width),
                    isUns);
  llvm::APSInt one(APInt(width, 1), isUns);

  if (!isDec) {
    if (dir != stablehlo::ComparisonDirection::LT &&
        dir != stablehlo::ComparisonDirection::LE)
      return std::nullopt;
    if (dir == stablehlo::ComparisonDirection::LT && limit == tMin)
      return std::nullopt;
    llvm::APSInt last =
        (dir == stablehlo::ComparisonDirection::LT) ? (limit - one) : limit;
    if (start > last)
      return std::nullopt;
    // Ensure stepping from any in-loop value `<= last` cannot wrap around.
    bool ov = false;
    if (isUns)
      (void)last.uadd_ov(mag, ov);
    else
      (void)last.sadd_ov(mag, ov);
    if (ov)
      return std::nullopt;
    return std::make_pair(start, last);
  }

  if (dir != stablehlo::ComparisonDirection::GT &&
      dir != stablehlo::ComparisonDirection::GE)
    return std::nullopt;
  if (dir == stablehlo::ComparisonDirection::GT && limit == tMax)
    return std::nullopt;
  llvm::APSInt first =
      (dir == stablehlo::ComparisonDirection::GT) ? (limit + one) : limit;
  if (start < first)
    return std::nullopt;
  bool ov = false;
  if (isUns)
    (void)first.usub_ov(mag, ov);
  else
    (void)first.ssub_ov(mag, ov);
  if (ov)
    return std::nullopt;
  return std::make_pair(first, start);
}

/// Intersects `[bLo, bHi]` with the half-space or point `x <dir> c` (for the
/// true branch) and its complement (for the false branch). Empty intervals are
/// returned as `std::nullopt`.
inline void splitRangeByCompare(
    stablehlo::ComparisonDirection dir, const llvm::APSInt &bLo,
    const llvm::APSInt &bHi, const llvm::APSInt &c,
    std::optional<std::pair<llvm::APSInt, llvm::APSInt>> &trueRange,
    std::optional<std::pair<llvm::APSInt, llvm::APSInt>> &falseRange) {
  unsigned width = bLo.getBitWidth();
  bool isUns = bLo.isUnsigned();
  llvm::APSInt tMin(
      isUns ? APInt::getZero(width) : APInt::getSignedMinValue(width), isUns);
  llvm::APSInt tMax(isUns ? APInt::getMaxValue(width)
                          : APInt::getSignedMaxValue(width),
                    isUns);
  llvm::APSInt one(APInt(width, 1), isUns);

  auto clampUpper = [&](const llvm::APSInt &ub)
      -> std::optional<std::pair<llvm::APSInt, llvm::APSInt>> {
    if (bLo > ub)
      return std::nullopt;
    return std::make_pair(bLo, std::min(bHi, ub));
  };
  auto clampLower = [&](const llvm::APSInt &lb)
      -> std::optional<std::pair<llvm::APSInt, llvm::APSInt>> {
    if (bHi < lb)
      return std::nullopt;
    return std::make_pair(std::max(bLo, lb), bHi);
  };

  switch (dir) {
  case stablehlo::ComparisonDirection::LT:
    trueRange = (c == tMin) ? std::nullopt : clampUpper(c - one);
    falseRange = clampLower(c);
    break;
  case stablehlo::ComparisonDirection::LE:
    trueRange = clampUpper(c);
    falseRange = (c == tMax) ? std::nullopt : clampLower(c + one);
    break;
  case stablehlo::ComparisonDirection::GT:
    trueRange = (c == tMax) ? std::nullopt : clampLower(c + one);
    falseRange = clampUpper(c);
    break;
  case stablehlo::ComparisonDirection::GE:
    trueRange = clampLower(c);
    falseRange = (c == tMin) ? std::nullopt : clampUpper(c - one);
    break;
  case stablehlo::ComparisonDirection::EQ:
    if (c < bLo || c > bHi) {
      trueRange = std::nullopt;
      falseRange = std::make_pair(bLo, bHi);
    } else {
      trueRange = std::make_pair(c, c);
      if (bLo == bHi)
        falseRange = std::nullopt;
      else if (c == bLo)
        falseRange = std::make_pair(bLo + one, bHi);
      else if (c == bHi)
        falseRange = std::make_pair(bLo, bHi - one);
      else
        falseRange = std::make_pair(bLo, bHi);
    }
    break;
  case stablehlo::ComparisonDirection::NE:
    splitRangeByCompare(stablehlo::ComparisonDirection::EQ, bLo, bHi, c,
                        falseRange, trueRange);
    break;
  }
}

} // namespace detail

/// Returns a conservative inclusive `[lo, hi]` range for integer tensor `v`
/// at `v`'s native element bitwidth and signedness (`i1` is treated as unsigned
/// `[0, 1]`).
inline std::pair<llvm::APSInt, llvm::APSInt>
getProvableIntegerRange(Value v, int depth = 0,
                        const IntegerRangeConstraint *constraint = nullptr,
                        bool allowVectorConstraints = true) {
  auto ty = cast<RankedTensorType>(v.getType());
  auto ety = cast<IntegerType>(ty.getElementType());
  unsigned width = ety.getWidth();
  // i1 is a boolean in StableHLO, holding 0 or 1 (convert zero-extends it),
  // not a signed integer holding -1 or 0.
  bool isUns = isUnsignedOrBool(ety);
  auto typeRange = [&]() -> std::pair<llvm::APSInt, llvm::APSInt> {
    if (isUns)
      return {llvm::APSInt(APInt::getZero(width), /*isUnsigned=*/true),
              llvm::APSInt(APInt::getMaxValue(width), /*isUnsigned=*/true)};
    return {
        llvm::APSInt(APInt::getSignedMinValue(width), /*isUnsigned=*/false),
        llvm::APSInt(APInt::getSignedMaxValue(width), /*isUnsigned=*/false)};
  };
  // Converts an arbitrary-width `[lo, hi]` range into `v`'s element type,
  // falling back to `typeRange()` if it does not fit.
  auto fit =
      [&](const llvm::APSInt &lo,
          const llvm::APSInt &hi) -> std::pair<llvm::APSInt, llvm::APSInt> {
    auto [tLo, tHi] = typeRange();
    if (llvm::APSInt::compareValues(lo, tLo) < 0 ||
        llvm::APSInt::compareValues(hi, tHi) > 0 ||
        llvm::APSInt::compareValues(lo, hi) > 0)
      return typeRange();
    return {llvm::APSInt(lo.extOrTrunc(width), isUns),
            llvm::APSInt(hi.extOrTrunc(width), isUns)};
  };

  auto [boundLo, boundHi] = typeRange();
  bool hasBound = false;
  auto narrow = [&](const llvm::APSInt &lo, const llvm::APSInt &hi) {
    if (lo > boundLo)
      boundLo = lo;
    if (hi < boundHi)
      boundHi = hi;
  };
  if (auto irBounds = getBoundsFromIR(v)) {
    auto [fLo, fHi] = fit(irBounds->first, irBounds->second);
    narrow(fLo, fHi);
    hasBound = true;
  }
  for (const IntegerRangeConstraint *c = constraint; c; c = c->prev) {
    if (c->var == v) {
      auto cTy = cast<RankedTensorType>(c->var.getType());
      if (allowVectorConstraints ||
          (cTy.hasStaticShape() && cTy.getNumElements() == 1)) {
        narrow(c->lo, c->hi);
        hasBound = true;
      }
    }
  }
  if (boundLo > boundHi)
    return typeRange();
  // Without an active select constraint, `enzymexla.bounds` is already a
  // fast-path summary of `v`. Under a select constraint, still recurse into
  // `v`'s definition so a tightened operand refines `v`.
  if (!constraint && hasBound)
    return {boundLo, boundHi};

  auto recur = [&](Value u) {
    return getProvableIntegerRange(u, depth + 1, constraint,
                                   allowVectorConstraints);
  };
  auto compute = [&]() -> std::pair<llvm::APSInt, llvm::APSInt> {
    DenseElementsAttr denseConstant;
    if (matchPattern(v, m_Constant(&denseConstant))) {
      if (denseConstant.isSplat()) {
        llvm::APSInt element(denseConstant.getSplatValue<APInt>(), isUns);
        return {element, element};
      }
      int64_t numElements = denseConstant.getNumElements();
      if (numElements > 0 && numElements <= kMaxNonSplatConstantElements) {
        auto values = denseConstant.getValues<APInt>();
        auto it = values.begin();
        llvm::APSInt lo(*it, isUns);
        llvm::APSInt hi = lo;
        for (++it; it != values.end(); ++it) {
          llvm::APSInt element(*it, isUns);
          lo = std::min(lo, element);
          hi = std::max(hi, element);
        }
        return {lo, hi};
      }
      return typeRange();
    }
    if (depth > 8)
      return typeRange();
    if (auto blockArg = dyn_cast<BlockArgument>(v)) {
      if (auto ivRange = detail::getWhileInductionVarRange(blockArg, ety))
        return *ivRange;
      return typeRange();
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return typeRange();

    if (auto iota = dyn_cast<stablehlo::IotaOp>(def)) {
      int64_t extent = ty.getDimSize(iota.getIotaDimension());
      if (ty.hasStaticShape() && extent > 0) {
        uint64_t maxOff = static_cast<uint64_t>(extent - 1);
        unsigned valueBits = isUns ? width : width - 1;
        if (llvm::isUIntN(valueBits, maxOff))
          return {llvm::APSInt(APInt::getZero(width), isUns),
                  llvm::APSInt(APInt(width, maxOff), isUns)};
      }
      return typeRange();
    }
    if (isa<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp,
            stablehlo::SliceOp, stablehlo::DynamicSliceOp, stablehlo::ReverseOp,
            stablehlo::TransposeOp>(def))
      // Element subsets and rearrangements keep the operand's range, but
      // lane-dependent (non-scalar) select constraints do not hold across them.
      return getProvableIntegerRange(def->getOperand(0), depth + 1, constraint,
                                     /*allowVectorConstraints=*/false);
    if (auto cvt = dyn_cast<stablehlo::ConvertOp>(def)) {
      auto inEty = dyn_cast<IntegerType>(
          cast<RankedTensorType>(cvt.getOperand().getType()).getElementType());
      // An integer conversion preserves every value the result type can hold.
      if (inEty) {
        auto [lo, hi] = recur(cvt.getOperand());
        return fit(lo, hi);
      }
      return typeRange();
    }
    if (auto clamp = dyn_cast<stablehlo::ClampOp>(def)) {
      // clamp(min, x, max) is minimum(maximum(x, min), max), even when min >
      // max.
      auto x = recur(clamp.getOperand());
      auto lo = recur(clamp.getMin());
      auto hi = recur(clamp.getMax());
      return {std::min(std::max(x.first, lo.first), hi.first),
              std::min(std::max(x.second, lo.second), hi.second)};
    }
    if (auto mx = dyn_cast<stablehlo::MaxOp>(def)) {
      auto a = recur(mx.getLhs());
      auto b = recur(mx.getRhs());
      return {std::max(a.first, b.first), std::max(a.second, b.second)};
    }
    if (auto mn = dyn_cast<stablehlo::MinOp>(def)) {
      auto a = recur(mn.getLhs());
      auto b = recur(mn.getRhs());
      return {std::min(a.first, b.first), std::min(a.second, b.second)};
    }
    if (auto sel = dyn_cast<stablehlo::SelectOp>(def)) {
      Value pred = sel.getPred();
      if (auto bcast = pred.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
        auto bcastInTy = cast<RankedTensorType>(bcast.getOperand().getType());
        if (bcastInTy.hasStaticShape() && bcastInTy.getNumElements() == 1)
          pred = bcast.getOperand();
      }
      if (auto cmp = pred.getDefiningOp<stablehlo::CompareOp>()) {
        auto cmpInTy = cast<RankedTensorType>(cmp.getLhs().getType());
        if (auto cmpEty = dyn_cast<IntegerType>(cmpInTy.getElementType())) {
          bool cmpUns = isUnsignedOrBool(cmpEty);
          bool shapeAligned =
              cmpInTy.hasStaticShape() &&
              (cmpInTy.getNumElements() == 1 ||
               (ty.hasStaticShape() && cmpInTy.getShape() == ty.getShape()));
          if (shapeAligned &&
              detail::compareSignednessMatches(cmp.getCompareType(), cmpUns)) {
            Value var;
            SplatElementsAttr cAttr;
            auto dir = cmp.getComparisonDirection();
            if (matchPattern(cmp.getRhs(), m_Constant(&cAttr))) {
              var = cmp.getLhs();
            } else if (matchPattern(cmp.getLhs(), m_Constant(&cAttr))) {
              var = cmp.getRhs();
              dir = detail::flipCompareDirection(dir);
            }
            if (var) {
              auto [bLo, bHi] = recur(var);
              llvm::APSInt cVal(cAttr.getSplatValue<APInt>(), cmpUns);
              std::optional<std::pair<llvm::APSInt, llvm::APSInt>> tRange,
                  fRange;
              detail::splitRangeByCompare(dir, bLo, bHi, cVal, tRange, fRange);
              std::optional<std::pair<llvm::APSInt, llvm::APSInt>> a, b;
              if (tRange) {
                IntegerRangeConstraint tc{var, tRange->first, tRange->second,
                                          constraint};
                a = getProvableIntegerRange(sel.getOnTrue(), depth + 1, &tc,
                                            allowVectorConstraints);
              }
              if (fRange) {
                IntegerRangeConstraint fc{var, fRange->first, fRange->second,
                                          constraint};
                b = getProvableIntegerRange(sel.getOnFalse(), depth + 1, &fc,
                                            allowVectorConstraints);
              }
              if (a && b)
                return {std::min(a->first, b->first),
                        std::max(a->second, b->second)};
              if (a)
                return *a;
              if (b)
                return *b;
            }
          }
        }
      }
      auto a = recur(sel.getOnTrue());
      auto b = recur(sel.getOnFalse());
      return {std::min(a.first, b.first), std::max(a.second, b.second)};
    }
    if (auto add = dyn_cast<stablehlo::AddOp>(def)) {
      auto a = recur(add.getLhs());
      auto b = recur(add.getRhs());
      bool ov1 = false, ov2 = false;
      APInt lo =
          isUns ? a.first.uadd_ov(b.first, ov1) : a.first.sadd_ov(b.first, ov1);
      APInt hi = isUns ? a.second.uadd_ov(b.second, ov2)
                       : a.second.sadd_ov(b.second, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto sub = dyn_cast<stablehlo::SubtractOp>(def)) {
      auto a = recur(sub.getLhs());
      auto b = recur(sub.getRhs());
      bool ov1 = false, ov2 = false;
      APInt lo = isUns ? a.first.usub_ov(b.second, ov1)
                       : a.first.ssub_ov(b.second, ov1);
      APInt hi = isUns ? a.second.usub_ov(b.first, ov2)
                       : a.second.ssub_ov(b.first, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto neg = dyn_cast<stablehlo::NegOp>(def)) {
      auto a = recur(neg.getOperand());
      if (isUns) {
        if (a.first.isZero() && a.second.isZero())
          return a;
        return typeRange();
      }
      bool ov1 = false, ov2 = false;
      APInt zero = APInt::getZero(width);
      APInt lo = zero.ssub_ov(a.second, ov1);
      APInt hi = zero.ssub_ov(a.first, ov2);
      if (ov1 || ov2)
        return typeRange();
      return {llvm::APSInt(lo, /*isUnsigned=*/false),
              llvm::APSInt(hi, /*isUnsigned=*/false)};
    }
    if (auto mul = dyn_cast<stablehlo::MulOp>(def)) {
      for (int i = 0; i < 2; ++i) {
        SplatElementsAttr cs;
        if (matchPattern(def->getOperand(i), m_Constant(&cs))) {
          auto a = recur(def->getOperand(1 - i));
          APInt c = cs.getSplatValue<APInt>();
          bool ov1 = false, ov2 = false;
          APInt p1 = isUns ? a.first.umul_ov(c, ov1) : a.first.smul_ov(c, ov1);
          APInt p2 =
              isUns ? a.second.umul_ov(c, ov2) : a.second.smul_ov(c, ov2);
          if (ov1 || ov2)
            return typeRange();
          if (isUns || c.isNonNegative())
            return {llvm::APSInt(p1, isUns), llvm::APSInt(p2, isUns)};
          return {llvm::APSInt(p2, isUns), llvm::APSInt(p1, isUns)};
        }
      }
      return typeRange();
    }
    if (auto shlOp = dyn_cast<stablehlo::ShiftLeftOp>(def)) {
      SplatElementsAttr splat;
      if (!matchPattern(shlOp.getRhs(), m_Constant(&splat)))
        return typeRange();
      APInt shiftAmount = splat.getSplatValue<APInt>();
      if (!shiftAmount.ult(width))
        return typeRange();
      auto [lhsLo, lhsHi] = recur(shlOp.getLhs());
      bool loOverflow = false;
      bool hiOverflow = false;
      APInt lo = isUns ? lhsLo.ushl_ov(shiftAmount, loOverflow)
                       : lhsLo.sshl_ov(shiftAmount, loOverflow);
      APInt hi = isUns ? lhsHi.ushl_ov(shiftAmount, hiOverflow)
                       : lhsHi.sshl_ov(shiftAmount, hiOverflow);
      if (loOverflow || hiOverflow)
        return typeRange();
      return {llvm::APSInt(lo, isUns), llvm::APSInt(hi, isUns)};
    }
    if (auto concatOp = dyn_cast<stablehlo::ConcatenateOp>(def)) {
      std::optional<std::pair<llvm::APSInt, llvm::APSInt>> range;
      for (Value input : concatOp.getInputs()) {
        auto inputType = cast<RankedTensorType>(input.getType());
        if (inputType.hasStaticShape() && inputType.getNumElements() == 0)
          continue;
        auto [nextLo, nextHi] = getProvableIntegerRange(
            input, depth + 1, constraint, /*allowVectorConstraints=*/false);
        if (!range)
          range = {nextLo, nextHi};
        else
          range = {std::min(range->first, nextLo),
                   std::max(range->second, nextHi)};
      }
      return range ? *range : typeRange();
    }
    return typeRange();
  };

  auto res = compute();
  if (!hasBound)
    return res;
  llvm::APSInt lo = std::max(res.first, boundLo);
  llvm::APSInt hi = std::min(res.second, boundHi);
  return lo <= hi ? std::make_pair(lo, hi) : std::make_pair(boundLo, boundHi);
}

bool checkNotEqual(llvm::APInt a, llvm::APInt b);
bool checkNotEqual(llvm::APFloat a, llvm::APFloat b);

bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type Ty);
bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type Ty,
                          mlir::Operation *op, PatternRewriter &rewriter);
bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type outTy, Type inTy);
bool canApplyNoNanPattern(bool allowOnFloatingPointMath, Type outTy, Type inTy,
                          mlir::Operation *op, PatternRewriter &rewriter);

bool canApplySymmetricPattern(mlir::Operation *op, PatternRewriter &rewriter);
bool canApplySymmetricPattern(mlir::Value val, PatternRewriter &rewriter);

template <typename Child> class GuaranteedResultAnalysisBase {
protected:
  llvm::DenseMap<mlir::Value, bool> valueCache;

public:
  enum class State {
    // We know this is _not_ guaranteed.
    NOTGUARANTEED = 0,
    // We know this is guaranteed.
    GUARANTEED = 1,
    // This is guarnateed, pending the results of the new Operations.
    PENDING = 2,
    // Might be returned when parsing the IR for preexisiting guarantees
    UNKNOWN = 3
  };

  bool guaranteed(mlir::Value value, PatternRewriter &rewriter) {
    auto it = valueCache.find(value);
    if (it != valueCache.end())
      return it->second;

    State stateFromIR = lookupGuaranteedFromIR(value, rewriter);
    if (stateFromIR != State::UNKNOWN) {
      return stateFromIR == State::GUARANTEED;
    }

    // Map of values we need to still check. If all of these are guaranteed
    // we therefore know that the operation `op` is guaranteed
    std::deque<mlir::Value> todo = {value};

    // Map of values we have seen before. The target of the map[o] is a list
    // of sub-queries, that if all true prove that `o` is guaranteed.
    llvm::MapVector<mlir::Value, llvm::SmallPtrSet<mlir::Value, 2>> seen;

    // Inverse of seen. A map of values `p` we still need to prove, to a
    // list of values that require `p` to be proven.
    DenseMap<mlir::Value, SmallVector<mlir::Value, 2>> reverseSeen;

    while (!todo.empty()) {
      auto cur = todo.front();
      todo.pop_front();

      if (seen.find(cur) != seen.end())
        continue;

      SmallVector<mlir::Value> localtodo;
      State status;

      {
        auto found = valueCache.find(cur);
        if (found != valueCache.end()) {
          if (found->second) {
            status = State::GUARANTEED;
          } else {
            status = State::NOTGUARANTEED;
          }
        } else {
          status = localGuaranteedWithSetAttr(cur, localtodo, rewriter);
        }
      }

      switch (status) {
      case State::UNKNOWN:
        llvm_unreachable("Unknown state not handled");
      case State::NOTGUARANTEED: {
        SmallVector<Value, 2> rtodo{cur};
        while (!rtodo.empty()) {
          auto rcur = rtodo.pop_back_val();
          if (valueCache.find(rcur) != valueCache.end()) {
            continue;
          }
          valueCache[rcur] = false;
          setGuaranteedInIR(rcur, false, rewriter);

          auto rfound = reverseSeen.find(rcur);
          if (rfound != reverseSeen.end()) {
            for (auto next : rfound->second) {
              rtodo.push_back(next);
            }
            reverseSeen.erase(rfound);
          }
        }

        setGuaranteedInIR(cur, false, rewriter);
        return false;
      }

      case State::GUARANTEED: {
        // Operations which are now guaranteed
        SmallVector<Value, 2> rtodo = {cur};

        while (!rtodo.empty()) {

          auto rcur = rtodo.pop_back_val();
          if (valueCache.find(rcur) != valueCache.end()) {
            continue;
          }

          {
            auto rfound = seen.find(rcur);
            if (rfound != seen.end()) {
              seen.erase(rfound);
            }
          }

          // This is now an value we have not previously marked as
          // guaranteed
          valueCache[rcur] = true;

          // Look if this is one we have previously visited this value as a
          // pending value, and if so, remove the corresponding pending
          // dependencies

          auto rfound = reverseSeen.find(rcur);
          if (rfound == reverseSeen.end()) {
            continue;
          }

          for (auto next : rfound->second) {
            auto bfound = seen.find(next);
            assert(bfound != seen.end());
            bfound->second.erase(rcur);
            if (bfound->second.empty())
              rtodo.push_back(next);
          }

          reverseSeen.erase(rcur);
        }
        break;
      }
      case State::PENDING: {
        assert(localtodo.size());
        assert(seen.find(cur) == seen.end());
        for (auto v : localtodo) {
          reverseSeen[v].push_back(cur);
          todo.push_back(v);
        }
        llvm::SmallPtrSet<mlir::Value, 2> set(localtodo.begin(),
                                              localtodo.end());
        seen[cur] = std::move(set);
        break;
      }
      }
    }

    // We have checked all recursive dependencies, and found no values which
    // would invalidate. Therefore all seen operations [including op] are known
    // to be guaranteed.
    for (auto &sval : seen) {
      valueCache[sval.first] = true;
      setGuaranteedInIR(sval.first, true, rewriter);
    }

    auto found = valueCache.find(value);
    if (found != valueCache.end()) {
      bool guaranteed = found->second;
      setGuaranteedInIR(value, guaranteed, rewriter);
      return guaranteed;
    }
    return false;
  }

  State guaranteedConstant(Value val, PatternRewriter &rewriter) {
    auto it = valueCache.find(val);
    if (it != valueCache.end())
      return it->second ? State::GUARANTEED : State::NOTGUARANTEED;

    DenseElementsAttr denseAttr;
    if (!matchPattern(val, m_Constant(&denseAttr)))
      return State::UNKNOWN;

    State state = State::NOTGUARANTEED;
    if (denseAttr.getType().getShape().size() && denseAttr.isSplat()) {
      denseAttr = denseAttr.resizeSplat(
          RankedTensorType::get({}, denseAttr.getType().getElementType()));
    }

    auto elemType = denseAttr.getElementType();

    // For Complex values
    if (isa<ComplexType>(elemType)) {
      if (((Child *)this)->constantComplexCheck(denseAttr)) {
        state = State::GUARANTEED;
      }
    }

    // For floating point values
    if (isa<FloatType>(elemType)) {
      if (((Child *)this)->constantFloatCheck(denseAttr)) {
        state = State::GUARANTEED;
      }
    }

    // For integer values
    if (isa<IntegerType>(elemType)) {
      if (((Child *)this)->constantIntCheck(denseAttr)) {
        state = State::GUARANTEED;
      }
    }

    setGuaranteedInIR(val, state, rewriter);
    return state;
  }

  State localGuaranteedWithSetAttr(Value val, SmallVectorImpl<Value> &localtodo,
                                   PatternRewriter &rewriter) {
    auto stateFromIR = lookupGuaranteedFromIR(val, rewriter);
    if (stateFromIR != State::UNKNOWN)
      return stateFromIR;

    auto stateFromConstant = guaranteedConstant(val, rewriter);
    if (stateFromConstant != State::UNKNOWN)
      return stateFromConstant;

    auto state = ((Child *)this)->localGuaranteed(val, localtodo, rewriter);

    setGuaranteedInIR(val, state, rewriter);
    return state;
  }

protected:
  template <typename ItTy>
  State recursivelyCheckOperands(SmallVectorImpl<Value> &localtodo,
                                 ItTy operands, bool skipIntegerEltypes) {
    assert(!operands.empty() && "expected operands to not be empty");

    bool allOperandsGuaranteed = true;
    for (auto operand : operands) {
      if (skipIntegerEltypes) {
        if (auto TT = dyn_cast<TensorType>(operand.getType())) {
          if (TT.getElementType().isInteger()) {
            continue;
          }
        }
      }

      auto found = valueCache.find(operand);
      if (found != valueCache.end()) {
        if (found->second) {
          continue;
        }
        return State::NOTGUARANTEED;
      }

      localtodo.push_back(operand);
      allOperandsGuaranteed = false;
    }

    return allOperandsGuaranteed ? State::GUARANTEED : State::PENDING;
  }

private:
  State
  GuaranteedAnalysisResultToState(enzymexla::GuaranteedAnalysisResult val) {
    switch (val) {
    case enzymexla::GuaranteedAnalysisResult::GUARANTEED:
      return State::GUARANTEED;
    case enzymexla::GuaranteedAnalysisResult::NOTGUARANTEED:
      return State::NOTGUARANTEED;
    case enzymexla::GuaranteedAnalysisResult::UNKNOWN:
      return State::UNKNOWN;
    default:
      llvm_unreachable("Unhandled state");
    }
  }

  State lookupGuaranteedFromIR(Value val, PatternRewriter &rewriter) {
    return GuaranteedAnalysisResultToState(
        getAttributeFromIR<enzymexla::GuaranteedAnalysisResultAttr>(
            val, ((Child *)this)->getAttrName(),
            enzymexla::GuaranteedAnalysisResult::UNKNOWN));
  }

  void setGuaranteedInIR(Value val, bool guaranteed,
                         PatternRewriter &rewriter) {
    setGuaranteedInIR(
        val, guaranteed ? State::GUARANTEED : State::NOTGUARANTEED, rewriter);
  }

  void setGuaranteedInIR(Value val, State state, PatternRewriter &rewriter) {
    if (state == State::UNKNOWN || state == State::PENDING) {
      return;
    }

    auto op = val.getDefiningOp();
    if (!op) {
      return;
    }

    auto attrName = ((Child *)this)->getAttrName();

    enzymexla::GuaranteedAnalysisResult newValue;
    switch (state) {
    case State::GUARANTEED:
      newValue = enzymexla::GuaranteedAnalysisResult::GUARANTEED;
      break;
    case State::NOTGUARANTEED:
      newValue = enzymexla::GuaranteedAnalysisResult::NOTGUARANTEED;
      break;
    default:
      llvm_unreachable("Unexpected state");
    }

    auto newAttrs = getUpdatedAttrList<enzymexla::GuaranteedAnalysisResultAttr>(
        val, attrName, enzymexla::GuaranteedAnalysisResult::UNKNOWN, newValue);

    rewriter.modifyOpInPlace(op, [&]() {
      op->setAttr(attrName, ArrayAttr::get(val.getContext(), newAttrs));
    });
  }
};

class FiniteResultAnalysis;
class NoNanResultAnalysis;
class SymmetricResultAnalysis;
class PurelyRealResultAnalysis;
class PurelyImagResultAnalysis;

class SymmetricResultAnalysis
    : public GuaranteedResultAnalysisBase<SymmetricResultAnalysis> {
public:
  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);

  bool constantComplexCheck(DenseElementsAttr attr) { return false; }
  bool constantFloatCheck(DenseElementsAttr attr);
  bool constantIntCheck(DenseElementsAttr attr);

  StringRef getAttrName() const { return "enzymexla.symmetric_matrix"; }
};

class NoNanResultAnalysis
    : public GuaranteedResultAnalysisBase<NoNanResultAnalysis> {
private:
  std::shared_ptr<FiniteResultAnalysis> finiteResultAnalysis = nullptr;

public:
  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);

  bool constantComplexCheck(DenseElementsAttr attr) { return false; }
  bool constantFloatCheck(DenseElementsAttr attr);
  bool constantIntCheck(DenseElementsAttr attr);

  StringRef getAttrName() const { return "enzymexla.no_nan"; }

  void setFiniteResultAnalysis(std::shared_ptr<FiniteResultAnalysis> analysis) {
    finiteResultAnalysis = analysis;
  }
};

class FiniteResultAnalysis
    : public GuaranteedResultAnalysisBase<FiniteResultAnalysis> {
private:
  std::shared_ptr<NoNanResultAnalysis> noNanResultAnalysis = nullptr;

public:
  bool constantComplexCheck(DenseElementsAttr attr) { return false; }
  bool constantFloatCheck(DenseElementsAttr attr);
  bool constantIntCheck(DenseElementsAttr attr);

  StringRef getAttrName() const { return "enzymexla.finite"; }

  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);

  void setNoNanResultAnalysis(std::shared_ptr<NoNanResultAnalysis> analysis) {
    noNanResultAnalysis = analysis;
  }
};

// TODO: analysis for == 0 case, and use that inside the purely* analysis

class PurelyRealResultAnalysis
    : public GuaranteedResultAnalysisBase<PurelyRealResultAnalysis> {
public:
  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);

  bool constantComplexCheck(DenseElementsAttr attr);
  bool constantFloatCheck(DenseElementsAttr attr) { return true; }
  bool constantIntCheck(DenseElementsAttr attr) { return true; }

  StringRef getAttrName() const { return "enzymexla.complex_is_purely_real"; }
};

class PurelyImagResultAnalysis
    : public GuaranteedResultAnalysisBase<PurelyImagResultAnalysis> {
public:
  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);

  bool constantComplexCheck(DenseElementsAttr attr);
  bool constantFloatCheck(DenseElementsAttr attr) { return true; }
  bool constantIntCheck(DenseElementsAttr attr) { return true; }

  StringRef getAttrName() const {
    return "enzymexla.complex_is_purely_imaginary";
  }
};

NoNanResultAnalysis initNoNanResultAnalysis();
FiniteResultAnalysis initFiniteResultAnalysis();
SymmetricResultAnalysis initSymmetricResultAnalysis();
PurelyRealResultAnalysis initPurelyRealResultAnalysis();
PurelyImagResultAnalysis initPurelyImagResultAnalysis();

template <typename T>
bool runAnalysisOnOperation(T analysis, Operation *op,
                            PatternRewriter &rewriter) {
  if (!op)
    return false;

  for (auto res : op->getResults()) {
    if (!analysis.guaranteed(res, rewriter)) {
      return false;
    }
  }
  return true;
}

inline bool guaranteedNoNanResult(mlir::Value value,
                                  PatternRewriter &rewriter) {
  return initNoNanResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedNoNanResult(Operation *op, PatternRewriter &rewriter) {
  auto analysis = initNoNanResultAnalysis();
  return runAnalysisOnOperation<NoNanResultAnalysis>(analysis, op, rewriter);
}

inline bool guaranteedFiniteResult(mlir::Value value,
                                   PatternRewriter &rewriter) {
  return initFiniteResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedFiniteResult(Operation *op, PatternRewriter &rewriter) {
  auto analysis = initFiniteResultAnalysis();
  return runAnalysisOnOperation<FiniteResultAnalysis>(analysis, op, rewriter);
}

inline bool guaranteedSymmetricResult(mlir::Value value,
                                      PatternRewriter &rewriter) {
  return initSymmetricResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedSymmetricResult(Operation *op,
                                      PatternRewriter &rewriter) {
  auto analysis = initSymmetricResultAnalysis();
  return runAnalysisOnOperation<SymmetricResultAnalysis>(analysis, op,
                                                         rewriter);
}

class NonNegativeResultAnalysis
    : public GuaranteedResultAnalysisBase<NonNegativeResultAnalysis> {
public:
  bool constantComplexCheck(DenseElementsAttr attr) { return false; }
  bool constantFloatCheck(DenseElementsAttr attr);
  bool constantIntCheck(DenseElementsAttr attr);

  StringRef getAttrName() const { return "enzymexla.non_negative"; }

  State localGuaranteed(Value val, SmallVectorImpl<Value> &localtodo,
                        PatternRewriter &rewriter);
};

inline bool guaranteedNonNegativeResult(mlir::Value value,
                                        PatternRewriter &rewriter) {
  return NonNegativeResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedNonNegativeResult(Operation *op,
                                        PatternRewriter &rewriter) {
  auto analysis = NonNegativeResultAnalysis();
  return runAnalysisOnOperation<NonNegativeResultAnalysis>(analysis, op,
                                                           rewriter);
}

inline bool guaranteedPurelyRealResult(mlir::Value value,
                                       PatternRewriter &rewriter) {
  return initPurelyRealResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedPurelyRealResult(Operation *op,
                                       PatternRewriter &rewriter) {
  auto analysis = initPurelyRealResultAnalysis();
  return runAnalysisOnOperation<PurelyRealResultAnalysis>(analysis, op,
                                                          rewriter);
}

inline bool guaranteedPurelyImagResult(mlir::Value value,
                                       PatternRewriter &rewriter) {
  return initPurelyImagResultAnalysis().guaranteed(value, rewriter);
}
inline bool guaranteedPurelyImagResult(Operation *op,
                                       PatternRewriter &rewriter) {
  auto analysis = initPurelyImagResultAnalysis();
  return runAnalysisOnOperation<PurelyImagResultAnalysis>(analysis, op,
                                                          rewriter);
}

bool anyOperandIsConstant(mlir::Operation *op);
bool allOperandsAreConstant(mlir::Operation *op);

/// Swap side of predicate
static arith::CmpIPredicate swapPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::eq:
  case arith::CmpIPredicate::ne:
    return pred;
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::sgt;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::sge;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::slt;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::sle;
  case arith::CmpIPredicate::ult:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::ule:
    return arith::CmpIPredicate::uge;
  case arith::CmpIPredicate::ugt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::uge:
    return arith::CmpIPredicate::ule;
  }
  llvm_unreachable("unknown cmpi predicate kind");
}

/// Whether the predicate compares its operands as unsigned integers.
static bool isUnsignedPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::ult:
  case arith::CmpIPredicate::ule:
  case arith::CmpIPredicate::ugt:
  case arith::CmpIPredicate::uge:
    return true;
  default:
    return false;
  }
}

/// The signed predicate comparing the same way as `pred`; the same as `pred`
/// on values both known non-negative.
static arith::CmpIPredicate signedPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::ult:
    return arith::CmpIPredicate::slt;
  case arith::CmpIPredicate::ule:
    return arith::CmpIPredicate::sle;
  case arith::CmpIPredicate::ugt:
    return arith::CmpIPredicate::sgt;
  case arith::CmpIPredicate::uge:
    return arith::CmpIPredicate::sge;
  default:
    return pred;
  }
}

SmallVector<int64_t> findReshapeInsertionDims(RankedTensorType inputType,
                                              RankedTensorType outputType);
SmallVector<int64_t> findReshapeInsertionDims(ArrayRef<int64_t> inputShape,
                                              ArrayRef<int64_t> outputShape);

bool isInsertDimOp(stablehlo::ReshapeOp reshapeOp);
bool isDeleteDimOp(stablehlo::ReshapeOp reshapeOp);

void getSingletonInsertionDims(stablehlo::BroadcastInDimOp bcastOp,
                               SmallVectorImpl<int64_t> &insertionDims);

bool areValidInsertionDims(RankedTensorType inputType,
                           RankedTensorType outputType,
                           SmallVector<int64_t> insertionDims);

bool getCollapsingMapping(
    llvm::ArrayRef<int64_t> oldShape, llvm::ArrayRef<int64_t> newShape,
    llvm::DenseMap<int64_t, llvm::SmallVector<int64_t, 2>> &mapping);

bool isOnlyUsedInOperation(Operation *operation, Operation *parentOp);
bool isValueOnlyUsedInOperation(Value value, Operation *parentOp);

mlir::RankedTensorType removeBatchedDims(mlir::RankedTensorType Ty,
                                         llvm::ArrayRef<int64_t> dims);

enzymexla::LapackTranspose
transposeLapackTranspose(enzymexla::LapackTranspose trans, bool canBeComplex);

enzymexla::LapackUplo transposeLapackUplo(enzymexla::LapackUplo uplo);

enzymexla::LapackUplo standardizeUplo(enzymexla::LapackUplo uplo);

using InputValidatorFn = std::function<bool(mlir::Value)>;

absl::Status detectConstantSetindexScatterOp(
    stablehlo::ScatterOp scatterOp, bool allowedMultipleUses,
    InputValidatorFn inputValidator, SplatElementsAttr &constSetIndexValue);
absl::Status detectConstantSetindexScatterOp(stablehlo::ScatterOp scatterOp,
                                             bool allowedMultipleUses,
                                             InputValidatorFn inputValidator);

absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp,
                                  mlir::Value *outUpdates,
                                  InputValidatorFn inputValidator);
absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp,
                                  mlir::Value *outUpdates);
absl::Status detectDiagonalTensor(stablehlo::ScatterOp scatterOp);

// Tensor indexing utilities for multi-dimensional arrays

// Compute row-major strides for a given shape
inline llvm::SmallVector<int64_t>
computeStrides(llvm::ArrayRef<int64_t> shape) {
  int64_t rank = shape.size();
  llvm::SmallVector<int64_t> strides(rank, 1);
  for (int64_t i = rank - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

// Convert a linear index to multi-dimensional indices
inline void linearToMultiIndex(int64_t linearIdx,
                               llvm::ArrayRef<int64_t> strides,
                               llvm::SmallVectorImpl<int64_t> &indices) {
  indices.resize(strides.size());
  for (size_t d = 0; d < strides.size(); d++) {
    indices[d] = linearIdx / strides[d];
    linearIdx = linearIdx % strides[d];
  }
}

// Convert multi-dimensional indices to a linear index
inline int64_t multiToLinearIndex(llvm::ArrayRef<int64_t> indices,
                                  llvm::ArrayRef<int64_t> strides) {
  int64_t linearIdx = 0;
  for (size_t d = 0; d < strides.size(); d++) {
    linearIdx += indices[d] * strides[d];
  }
  return linearIdx;
}

struct IotaLikeTensor {
  mlir::TypedAttr start;
  int64_t dimension;
  mlir::TypedAttr scale; // multiplicative factor applied to the iota
  mlir::RankedTensorType tensorType;
};

std::optional<IotaLikeTensor> detectIotaLikeTensor(DenseElementsAttr attr);
std::optional<IotaLikeTensor> detectIotaLikeTensor(mlir::Value tensor);

// The values of the integer computation `v` when it is built of constants
// (and iotas, when `iotas`) alone, through elementwise integer arithmetic,
// comparisons, selects and conversions, and reshapes, broadcasts, transposes,
// slices, pads and concatenations, as the reference interpreter would compute
// them; none when it is not, or when its semantics are not plain (a divide by
// zero, a shift past the width, arithmetic on booleans).
// Each value on the way is computed on at most `maxElements` elements, except
// that a value the operands of which are all splats is computed on one
// element, whatever its size.
std::optional<mlir::DenseElementsAttr>
evaluateIntegerConstant(mlir::Value v, int64_t maxElements = 4096,
                        bool iotas = true);

// Represents a constant tensor that can be expressed as
//   pad(innerTensor, paddingValue, lowPadding, highPadding,
//   interiorPadding=[0,...])
struct PaddedTensor {
  mlir::DenseElementsAttr innerTensorAttr; // The smaller constant tensor
  mlir::Attribute paddingValue;            // The padding value (scalar)
  llvm::SmallVector<int64_t> lowPadding;   // Padding at the start of each dim
  llvm::SmallVector<int64_t> highPadding;  // Padding at the end of each dim
  mlir::RankedTensorType resultType;       // The resulting padded tensor type
};

std::optional<PaddedTensor> detectPaddedTensor(mlir::DenseElementsAttr attr);

bool isZero(mlir::ElementsAttr v);
bool isZero(mlir::Value v);

// Helper to check if a TypedAttr is zero
inline bool isZeroAttr(mlir::TypedAttr attr) {
  if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(attr))
    return intAttr.getValue().isZero();
  if (auto floatAttr = llvm::dyn_cast<mlir::FloatAttr>(attr))
    return floatAttr.getValue().isZero();
  return false;
}

// Helper to check if a TypedAttr is one
inline bool isOneAttr(mlir::TypedAttr attr) {
  if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(attr))
    return intAttr.getValue() == 1;
  if (auto floatAttr = llvm::dyn_cast<mlir::FloatAttr>(attr)) {
    llvm::APFloat one(floatAttr.getValue().getSemantics(), 1);
    return floatAttr.getValue().bitwiseIsEqual(one);
  }
  return false;
}

// Helper to get a double value from a TypedAttr
inline std::optional<double> getDoubleFromAttr(mlir::TypedAttr attr) {
  if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(attr))
    return static_cast<double>(intAttr.getValue().getSExtValue());
  if (auto floatAttr = llvm::dyn_cast<mlir::FloatAttr>(attr))
    return floatAttr.getValueAsDouble();
  return std::nullopt;
}

// Helper to create a TypedAttr from a double value using the given type
inline mlir::TypedAttr createAttrFromDouble(mlir::MLIRContext *ctx,
                                            mlir::Type elemType, double value) {
  if (auto intType = llvm::dyn_cast<mlir::IntegerType>(elemType))
    return mlir::IntegerAttr::get(intType, static_cast<int64_t>(value));
  if (auto floatType = llvm::dyn_cast<mlir::FloatType>(elemType))
    return mlir::FloatAttr::get(floatType, value);
  return nullptr;
}

// The least and greatest values `v` takes, when they are constants: a
// constant, the induction variable of an affine or scf loop or parallel with
// constant bounds, or sums, differences and constant multiples of those,
// through index casts and extensions. The values in between need not all be
// taken (a loop with a step skips some).
std::optional<std::pair<int64_t, int64_t>> getConstantRange(mlir::Value v);

// The least and greatest values the single result of `map` takes over
// `operands`, when it is linear in operands getConstantRange bounds.
std::optional<std::pair<int64_t, int64_t>>
getConstantRange(mlir::AffineMap map, mlir::ValueRange operands);

// TODO: we can do a full analysis and return if the access is on a specific set
// of diagonals. Checks that all accesses for this Op and its users thereoff are
// along the diagonal.
bool allAccessesAreOnMainDiagonal(
    mlir::Operation *op, llvm::SetVector<mlir::Operation *> &opsToReplace);
bool allAccessesAreOnMainDiagonal(
    stablehlo::ReshapeOp op, llvm::SetVector<mlir::Operation *> &opsToReplace);
bool allAccessesAreOnMainDiagonal(
    stablehlo::GatherOp op, llvm::SetVector<mlir::Operation *> &opsToReplace);

// Gives each GPU block its own copy of the static shared memory `root` uses:
// every address of an addrspace(3) global becomes the address of a
// memref.alloca at the start of `blockBody`, one per global. `blockBody` is
// the body of the loop over blocks, so it must dominate those uses.
void privatizeSharedMemory(mlir::RewriterBase &rewriter, mlir::Operation *root,
                           mlir::Block *blockBody,
                           mlir::SymbolTableCollection &symbolTables);

/// Represents a 1D clamped-affine index function over a discrete coordinate
/// `iterIdx` in `[0, numIters)` (`numIters >= 1`):
///   `f(iterIdx) = clamp(stride * iterIdx + offset, minBound, maxBound)`
/// where an absent `minBound` or `maxBound` represents an unbounded side, and
/// `minBound <= maxBound` holds whenever both bounds are present. When
/// `isConstant()` (`stride == 0`), `f(iterIdx) == offset` for every `iterIdx`.
struct ClampedAffineAxis {
  /// Number of discrete domain points (`numIters >= 1`).
  int64_t numIters = 1;
  /// Step per unit increase in `iterIdx` (`0` for a constant axis).
  int64_t stride = 0;
  /// Unclamped value at `iterIdx == 0`, or the constant value when `stride ==
  /// 0`.
  int64_t offset = 0;
  /// Optional inclusive lower clamp bound.
  std::optional<int64_t> minBound;
  /// Optional inclusive upper clamp bound.
  std::optional<int64_t> maxBound;

  /// Creates a constant axis returning `value` across `[0, numIters)`.
  static ClampedAffineAxis constant(int64_t value, int64_t numIters = 1) {
    return ClampedAffineAxis{numIters, 0, value, std::nullopt, std::nullopt};
  }

  /// Returns true if the axis evaluates to `offset` for every `iterIdx`.
  bool isConstant() const { return stride == 0; }

  /// Returns true if either a lower or an upper clamp bound is active.
  bool isClamped() const {
    return minBound.has_value() || maxBound.has_value();
  }

  /// Canonicalizes bounds and collapses degenerate constant axes in place.
  /// Returns failure if `numIters < 1`, bounds are inverted, or the unclamped
  /// endpoint overflows signed 64-bit integer range.
  mlir::LogicalResult normalize();

  /// Evaluates the clamped function at `iterIdx` (requires `0 <= iterIdx <
  /// numIters`).
  int64_t evalAt(int64_t iterIdx) const;

  /// Returns the inclusive `[min, max]` value range over `[0, numIters)`, or
  /// `std::nullopt` if invalid or if endpoint arithmetic overflows `int64_t`.
  std::optional<std::pair<int64_t, int64_t>> getRange() const;

  /// Shifts the function output by `delta` (`f(iterIdx) + delta`) in place.
  /// Returns failure on signed 64-bit overflow or invalid axis state.
  mlir::LogicalResult addConst(int64_t delta);

  /// Scales the function output by `factor` (`f(iterIdx) * factor`) in place.
  /// Returns failure on signed 64-bit overflow or invalid axis state.
  mlir::LogicalResult mulConst(int64_t factor);

  /// Applies an inclusive lower clamp `max(f(iterIdx), lowerBound)` in place.
  /// Returns failure if normalization fails.
  mlir::LogicalResult applyLowerClamp(int64_t lowerBound);

  /// Applies an inclusive upper clamp `min(f(iterIdx), upperBound)` in place.
  /// Returns failure if normalization fails.
  mlir::LogicalResult applyUpperClamp(int64_t upperBound);

  /// Returns `f(iterIdx) / divisor` when `divisor > 0` divides `stride`,
  /// `offset`, and any active bounds exactly, or `std::nullopt` otherwise.
  std::optional<ClampedAffineAxis> divExact(int64_t divisor) const;

  /// Structural equality over all canonicalized axis fields.
  bool operator==(const ClampedAffineAxis &other) const {
    return numIters == other.numIters && stride == other.stride &&
           offset == other.offset && minBound == other.minBound &&
           maxBound == other.maxBound;
  }
};

/// Matches `select(lhs <direction> rhs, onTrue, onFalse)` over `[0, numIters)`
/// when it is equivalent to a single `ClampedAffineAxis`, covering direct
/// min/max selects and boundary-comparison selects. Returns `std::nullopt` if
/// no exact clamped-affine representation exists.
std::optional<ClampedAffineAxis>
matchClampedAffineSelect(int64_t numIters, const ClampedAffineAxis &lhs,
                         const ClampedAffineAxis &rhs,
                         mlir::stablehlo::ComparisonDirection direction,
                         const ClampedAffineAxis &onTrue,
                         const ClampedAffineAxis &onFalse);

/// Recognizes whether `values` forms an exact clamped-affine progression over
/// `[0, values.size())`, returning `std::nullopt` otherwise.
std::optional<ClampedAffineAxis>
detectClampedAffineRamp(llvm::ArrayRef<int64_t> values);

/// Emits a gather-free StableHLO view of `operand` indexed along each dimension
/// `dim` by `axes[dim]` via `slice`, optional edge `broadcast_in_dim` and
/// `concatenate`, and optional `reverse`. Constant axes remain as size-1
/// dimensions for the caller to drop or broadcast. Returns nullptr if `operand`
/// has dynamic or empty dimensions, `axes.size()` does not match rank, or any
/// indexed coordinate falls outside `[0, dimSize)`.
mlir::Value emitClampedAxesView(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value operand,
                                llvm::ArrayRef<ClampedAffineAxis> axes);

} // namespace enzyme

namespace stablehlo {

stablehlo::GatherDimensionNumbersAttr
getGatherDims(mlir::MLIRContext *ctx,
              stablehlo::ScatterDimensionNumbersAttr scatterDimNumbers);

bool isSetindexBlock(mlir::Block *block,
                     std::function<bool(stablehlo::ReturnOp retOp)> fn);

bool isSetindexBlock(mlir::Block *block);
bool isSetindexBlock(mlir::Block *block, mlir::Value &val);
bool isConstantSetindexBlock(mlir::Block *block,
                             mlir::SplatElementsAttr &constant);

// rhs is only considered if commutative is false
template <typename T, bool commutative, bool rhs>
bool isOnlyOpBlock(mlir::Block *block) {
  if (block->getNumArguments() != 2)
    return false;

  if (!hasSingleElement(block->without_terminator()))
    return false;

  auto op = dyn_cast<T>(block->front());
  if (!op)
    return false;

  if (op.getNumOperands() != 2)
    return false;

  if constexpr (commutative) {
    if (!(op->getOperand(0) == block->getArgument(0) &&
          op->getOperand(1) == block->getArgument(1)) &&
        !(op->getOperand(0) == block->getArgument(1) &&
          op->getOperand(1) == block->getArgument(0)))
      return false;
  } else {
    if constexpr (rhs) {
      if (!(op->getOperand(0) == block->getArgument(0) &&
            op->getOperand(1) == block->getArgument(1)))
        return false;
    } else {
      if (!(op->getOperand(0) == block->getArgument(1) &&
            op->getOperand(1) == block->getArgument(0)))
        return false;
    }
  }

  auto returnOp = block->getTerminator();
  auto stablehloReturnOp = dyn_cast<stablehlo::ReturnOp>(returnOp);
  if (!stablehloReturnOp)
    return false;

  if (stablehloReturnOp.getNumOperands() != 1)
    return false;

  // The returned value should be the result of the addition
  return stablehloReturnOp.getOperand(0) == op.getResult();
}

template <typename T, int nonConstantIndex>
bool isOnlyOpConstantBlock(mlir::Block *block,
                           mlir::SplatElementsAttr &constant) {
  if (block->getNumArguments() != 2)
    return false;

  if (!hasSingleElement(block->without_terminator()))
    return false;

  auto op = dyn_cast<T>(block->front());
  if (!op)
    return false;

  if (op.getNumOperands() != 2)
    return false;

  // the non constant operand needs to be the first argument
  auto lhs = op->getOperand(0);
  auto rhs = op->getOperand(1);
  if (matchPattern(lhs, m_Constant(&constant))) {
    if (rhs != block->getArgument(nonConstantIndex))
      return false;
  } else if (matchPattern(rhs, m_Constant(&constant))) {
    if (lhs != block->getArgument(nonConstantIndex))
      return false;
  } else {
    return false;
  }

  auto returnOp = block->getTerminator();
  auto stablehloReturnOp = dyn_cast<stablehlo::ReturnOp>(returnOp);
  if (!stablehloReturnOp)
    return false;

  if (stablehloReturnOp.getNumOperands() != 1)
    return false;

  // The returned value should be the result of the addition
  return stablehloReturnOp.getOperand(0) == op.getResult();
}

SmallVector<int64_t> computeGatherSliceSizes(stablehlo::ScatterOp &scatterOp);

template <typename T>
stablehlo::ConstantOp createConstantOpFromScalar(PatternRewriter &rewriter,
                                                 Operation *op, T value) {
  return stablehlo::ConstantOp::create(
      rewriter, op->getLoc(), op->getResult(0).getType(),
      cast<ElementsAttr>(
          mlir::enzyme::makeAttr(op->getResult(0).getType(), value)));
}

stablehlo::ComparisonDirection
reversedComparisonDirection(stablehlo::ComparisonDirection direction);

stablehlo::ComparisonDirection
negatedComparisonDirection(stablehlo::ComparisonDirection direction);

bool reshapeIsTranspose(stablehlo::ReshapeOp reshapeOp);

mlir::Value reshapeAxisInto(OpBuilder &builder, Value input,
                            ArrayRef<int64_t> &batchSizes, int64_t dim);

mlir::Value reshapeAxisOutOf(OpBuilder &builder, Value input,
                             ArrayRef<int64_t> &batchSizes, int64_t dim);

// matches for hasTrait<OpTrait::Elementwise>. Additionally matches for
// hasTrait<OpTrait::HLOBroadcastingElementwise> if all of the operands are
// of the same shape.
bool hasTraitElementwise(Operation *op);

// currently there are no traits for associative ops
bool isAssociativeOp(Operation *op);

// this doesn't construct the scalar value and instead returns the
// other operand
bool extractMultiplicationFactor(Value v, Value &other, Operation *op,
                                 OpBuilder &builder);
void extractMultiplicationFactor(Value v, Value &scalar, Value &other,
                                 Operation *op, OpBuilder &builder);

Value getScalarValue(Value val, OpBuilder &builder);
Value getScalarValue(Operation *op, OpBuilder &builder);

bool isScalarValue(Value val);
bool isScalarValue(Operation *op);

// The batched form of a dynamic_slice / dynamic_update_slice whose start
// indices vary across the batch, as a gather / scatter: `mapper` gives the
// batched start indices and update. With `operandIsBatched` the operand is
// batched too and every batch element reads / writes its own copy; without,
// the operand is shared, so every batch element reads / writes that one
// tensor.
LogicalResult batchDynamicSliceAsGather(DynamicSliceOp op, OpBuilder &builder,
                                        IRMapping &mapper,
                                        ArrayRef<int64_t> batchSizes,
                                        bool operandIsBatched = true);
LogicalResult batchDynamicUpdateSliceAsScatter(DynamicUpdateSliceOp op,
                                               OpBuilder &builder,
                                               IRMapping &mapper,
                                               ArrayRef<int64_t> batchSizes,
                                               bool operandIsBatched = true);

Value copyTriangularPart(OpBuilder &builder, Value input,
                         enzymexla::LapackUplo uplo);

bool OpIsReshapeLike(stablehlo::BroadcastInDimOp op);
bool OpIsReshapeLike(stablehlo::TransposeOp op);
bool OpIsReshapeLike(stablehlo::TransposeOp op, ArrayRef<int64_t> shape);

bool canMergeSlicesAlongAxis(int dimension, ArrayRef<int64_t> sliceStarts,
                             ArrayRef<int64_t> otherSliceStarts,
                             ArrayRef<int64_t> sliceLimits,
                             ArrayRef<int64_t> otherSliceLimits,
                             ArrayRef<int64_t> sliceStrides,
                             ArrayRef<int64_t> otherSliceStrides);

bool canMergeSlicesAlongAxis(int dimension, stablehlo::SliceOp slice,
                             stablehlo::SliceOp otherSlice);

stablehlo::ConcatenateOp lowerWrap(enzymexla::WrapOp wrap,
                                   PatternRewriter &rewriter, bool replace);

LogicalResult concatSliceSimplify(PatternRewriter &rewriter,
                                  SmallVectorImpl<Value> &operands, int64_t dim,
                                  SmallVectorImpl<Value> &newOperands);
LogicalResult concatReshapeSliceSimplify(PatternRewriter &rewriter,
                                         SmallVectorImpl<Value> &operands,
                                         int64_t dim,
                                         SmallVectorImpl<Value> &newOperands);
LogicalResult concatBroadcastSliceSimplify(PatternRewriter &rewriter,
                                           SmallVectorImpl<Value> &operands,
                                           int64_t dim,
                                           SmallVectorImpl<Value> &newOperands);

// What concat_dim(values[0] at the window of windows[0], values[1] at the
// window of windows[1], ...) amounts to, windows[i] being a slice whose
// window is taken of values[i] (null: all of it, or the window of values[i]
// itself when it is a slice). One value when the windows are adjacent
// windows of one value in order (canMergeSlicesAlongAxis), when the values
// are constants of one splat, or when they are broadcasts of one scalar
// (both also through slices); otherwise a concatenate.
enum class ConcatPieces { OneSplat, OneBroadcast, OneWindow, Concatenate };
ConcatPieces classifyConcatPieces(ArrayRef<Value> values,
                                  ArrayRef<stablehlo::SliceOp> windows,
                                  int64_t dim);
// Builds that: the one constant, broadcast or slice (the value itself when
// the windows cover it), or else the concatenate of the windows with
// adjacent slices merged (concatSliceSimplify).
Value ConcatenatePiecesCreate(PatternRewriter &rewriter, Location loc,
                              ArrayRef<Value> values,
                              ArrayRef<stablehlo::SliceOp> windows,
                              int64_t dim);

Value getIdentityValue(OpBuilder &builder, Location loc, Type elemType,
                       Operation *op);

bool canFuseIntoReduce(Operation *op);

llvm::SmallVector<int64_t> getInversePermutation(ArrayRef<int64_t> perm);

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, stablehlo::SliceOp op);
Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicSliceOp op);

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, ArrayRef<int64_t> starts,
                           ArrayRef<int64_t> limits, ArrayRef<int64_t> strides);

Value transposeSliceHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           ArrayRef<Value> sliceStarts,
                           ArrayRef<int64_t> sliceSizes);

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               stablehlo::SliceOp op);
Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               stablehlo::DynamicSliceOp op);

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               ArrayRef<int64_t> starts,
                               ArrayRef<int64_t> limits,
                               ArrayRef<int64_t> strides);

Value transposeLikeSliceHelper(stablehlo::BroadcastInDimOp transpose,
                               PatternRewriter &rewriter,
                               ArrayRef<Value> sliceStarts,
                               ArrayRef<int64_t> sliceSizes);

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, stablehlo::SliceOp op);
Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicSliceOp op);
Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           stablehlo::DynamicUpdateSliceOp op);

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter, ArrayRef<int64_t> starts,
                           ArrayRef<int64_t> limits, ArrayRef<int64_t> strides);

Value sliceTransposeHelper(stablehlo::TransposeOp transpose,
                           PatternRewriter &rewriter,
                           ArrayRef<Value> sliceStarts,
                           ArrayRef<int64_t> sliceSizes);

// checks if operation 1 can be fused with operation 2. ordering is important
bool isFusible(stablehlo::BroadcastInDimOp transpose, Operation *op);
bool isFusible(stablehlo::TransposeOp transpose, Operation *op);
bool isFusible(Operation *op, stablehlo::BroadcastInDimOp bcast);
bool isFusible(Operation *op, stablehlo::ReshapeOp reshape);

template <typename OpTy>
Value getIdentityValueForOp(OpBuilder &builder, Location loc, Type elemType);

Type GetDotGeneralResultType(Value lhs, Value rhs, Type resElemType,
                             stablehlo::DotDimensionNumbersAttr dotDims);

// these add additional checks that prevent no-op creation
Value ConcatenateOpCreate(
    OpBuilder &builder, Location loc, ArrayRef<Value> inputs, int64_t dimension,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt);

Value ReshapeOpCreate(
    OpBuilder &builder, Location loc, Value input, ArrayRef<int64_t> shape,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt);

// A broadcast_in_dim to the input's own shape along the identity mapping is
// the input.
Value BroadcastInDimOpCreate(OpBuilder &builder, Location loc, Value input,
                             ArrayRef<int64_t> shape,
                             ArrayRef<int64_t> broadcastDimensions);

Value TransposeOpCreate(
    OpBuilder &builder, Location loc, Value input,
    ArrayRef<int64_t> permutation,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt);

Value SliceOpCreate(
    OpBuilder &builder, Location loc, Value input,
    ArrayRef<int64_t> sliceStarts, ArrayRef<int64_t> sliceLimits,
    ArrayRef<int64_t> sliceStrides,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt);

Value DynamicSliceOpCreate(
    OpBuilder &builder, Location loc, Value input, ArrayRef<Value> sliceStarts,
    ArrayRef<int64_t> sliceSizes,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt);

static Value MaybeBroadcastScalarToMatchShape(
    OpBuilder &builder, Location loc, Value src, RankedTensorType targetTy,
    std::optional<sdy::TensorShardingPerValueAttr> sharding) {
  auto srcTy = cast<RankedTensorType>(src.getType());
  if (srcTy == targetTy || targetTy.getRank() == 0) {
    return src;
  }
  assert(srcTy.getRank() == 0);
  auto bcastOp = stablehlo::BroadcastInDimOp::create(
      builder, loc, targetTy, src, builder.getDenseI64ArrayAttr({}));
  if (sharding.has_value()) {
    sdy::setShardings(bcastOp, *sharding);
  }
  return bcastOp.getResult();
}

// allows lhs or rhs to be a scalar in which case it will automatically be
// broadcasted to the correct shape
template <typename OpTy>
Value BinaryOpCreate(
    OpBuilder &builder, Location loc, Value lhs, Value rhs,
    std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt) {
  auto lhsTy = cast<RankedTensorType>(lhs.getType());
  auto rhsTy = cast<RankedTensorType>(rhs.getType());

  lhs = MaybeBroadcastScalarToMatchShape(builder, loc, lhs, rhsTy, sharding);
  rhs = MaybeBroadcastScalarToMatchShape(builder, loc, rhs, lhsTy, sharding);
  auto newOp = OpTy::create(builder, loc, lhs, rhs);
  if (sharding.has_value()) {
    sdy::setShardings(newOp, *sharding);
  }
  return newOp.getResult();
}

#define DEFINE_BINARY_OP_CREATE(OpTy)                                          \
  inline Value OpTy##Create(                                                   \
      OpBuilder &builder, Location loc, Value lhs, Value rhs,                  \
      std::optional<sdy::TensorShardingPerValueAttr> sharding =                \
          std::nullopt) {                                                      \
    return BinaryOpCreate<stablehlo::OpTy>(builder, loc, lhs, rhs, sharding);  \
  }

DEFINE_BINARY_OP_CREATE(AddOp)
DEFINE_BINARY_OP_CREATE(MulOp)
DEFINE_BINARY_OP_CREATE(SubtractOp)
DEFINE_BINARY_OP_CREATE(DivOp)
DEFINE_BINARY_OP_CREATE(MinOp)
DEFINE_BINARY_OP_CREATE(MaxOp)
DEFINE_BINARY_OP_CREATE(AndOp)
DEFINE_BINARY_OP_CREATE(OrOp)
DEFINE_BINARY_OP_CREATE(XorOp)

// walk back starting from `input` and track the operations to determine if
// only part of the matrix is populated.
bool IsTensorFilled(Value input);

// Enum representing the type of reduce operation
enum class ReduceOpKind { Unknown, Add, Min, Max, Mul, And, Or, Xor };

template <typename OpTy> struct CheckCommonReduceLikeOp {
public:
  ReduceOpKind kind;

  CheckCommonReduceLikeOp(OpTy op) {
    auto &region = op.getBody();
    if (region.getBlocks().size() != 1) {
      kind = ReduceOpKind::Unknown;
      return;
    }

    auto &block = region.getBlocks().front();
    if (isOnlyOpBlock<stablehlo::AddOp, true, false>(&block)) {
      kind = ReduceOpKind::Add;
    } else if (isOnlyOpBlock<stablehlo::MinOp, true, false>(&block)) {
      kind = ReduceOpKind::Min;
    } else if (isOnlyOpBlock<stablehlo::MaxOp, true, false>(&block)) {
      kind = ReduceOpKind::Max;
    } else if (isOnlyOpBlock<stablehlo::MulOp, true, false>(&block)) {
      kind = ReduceOpKind::Mul;
    } else if (isOnlyOpBlock<stablehlo::AndOp, true, false>(&block)) {
      kind = ReduceOpKind::And;
    } else if (isOnlyOpBlock<stablehlo::OrOp, true, false>(&block)) {
      kind = ReduceOpKind::Or;
    } else if (isOnlyOpBlock<stablehlo::XorOp, true, false>(&block)) {
      kind = ReduceOpKind::Xor;
    } else {
      kind = ReduceOpKind::Unknown;
    }
  }

  bool isCommutativeOp() const { return kind != ReduceOpKind::Unknown; }

  Value createEquivalentOperation(
      OpBuilder &builder, Location loc, Value lhs, Value rhs,
      std::optional<sdy::TensorShardingPerValueAttr> sharding = std::nullopt) {
    switch (kind) {
    case ReduceOpKind::Add:
      return AddOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::Min:
      return MinOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::Max:
      return MaxOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::Mul:
      return MulOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::And:
      return AndOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::Or:
      return OrOpCreate(builder, loc, lhs, rhs, sharding);
    case ReduceOpKind::Xor:
      return XorOpCreate(builder, loc, lhs, rhs, sharding);
    default:
      llvm_unreachable("Invalid reduce op");
    }
  }
};

// Type alias for backward compatibility
using CheckCommonReduceOp = CheckCommonReduceLikeOp<stablehlo::ReduceOp>;
using CheckCommonReduceWindowOp =
    CheckCommonReduceLikeOp<stablehlo::ReduceWindowOp>;

// Enum representing the type of scatter operation
enum class ScatterOpKind {
  Unknown,
  Setindex,
  ConstantSetindex,
  SetindexOutsideValue,
  Add,
  Min,
  Max,
  Mul,
  And,
  Or,
  Xor,
  Sub,
  MulConstantUpdate,
  MulConstantInput,
  AddConstantUpdate,
  AddConstantInput
};

struct CheckCommonScatterOp {
public:
  ScatterOpKind kind;
  SplatElementsAttr constant;
  Value outsideValue;

  CheckCommonScatterOp(stablehlo::ScatterOp op) {
    auto &updateComputation = op.getUpdateComputation();

    if (!updateComputation.hasOneBlock()) {
      kind = ScatterOpKind::Unknown;
      return;
    }

    auto &block = updateComputation.front();

    // Check for constant operations first (since they are more specific)
    if (isOnlyOpConstantBlock<stablehlo::MulOp, 0>(&block, constant)) {
      kind = ScatterOpKind::MulConstantUpdate;
    } else if (isOnlyOpConstantBlock<stablehlo::MulOp, 1>(&block, constant)) {
      kind = ScatterOpKind::MulConstantInput;
    } else if (isOnlyOpConstantBlock<stablehlo::AddOp, 0>(&block, constant)) {
      kind = ScatterOpKind::AddConstantUpdate;
    } else if (isOnlyOpConstantBlock<stablehlo::AddOp, 1>(&block, constant)) {
      kind = ScatterOpKind::AddConstantInput;
    } else if (isConstantSetindexBlock(&block, constant)) {
      kind = ScatterOpKind::ConstantSetindex;
    } else if (isSetindexBlock(&block)) {
      kind = ScatterOpKind::Setindex;
    } else if (isSetindexBlock(&block, outsideValue)) {
      kind = ScatterOpKind::SetindexOutsideValue;
    } else if (isOnlyOpBlock<stablehlo::AddOp, true, false>(&block)) {
      kind = ScatterOpKind::Add;
    } else if (isOnlyOpBlock<stablehlo::MulOp, true, false>(&block)) {
      kind = ScatterOpKind::Mul;
    } else if (isOnlyOpBlock<stablehlo::MinOp, true, false>(&block)) {
      kind = ScatterOpKind::Min;
    } else if (isOnlyOpBlock<stablehlo::MaxOp, true, false>(&block)) {
      kind = ScatterOpKind::Max;
    } else if (isOnlyOpBlock<stablehlo::AndOp, true, false>(&block)) {
      kind = ScatterOpKind::And;
    } else if (isOnlyOpBlock<stablehlo::OrOp, true, false>(&block)) {
      kind = ScatterOpKind::Or;
    } else if (isOnlyOpBlock<stablehlo::XorOp, true, false>(&block)) {
      kind = ScatterOpKind::Xor;
    } else if (isOnlyOpBlock<stablehlo::SubtractOp, false, true>(&block)) {
      kind = ScatterOpKind::Sub;
    } else {
      kind = ScatterOpKind::Unknown;
    }
  }
};

void ExtractBlockIntoFunction(Block *block, ModuleOp modOp, func::FuncOp &func,
                              llvm::SetVector<Value> &capturedValues,
                              llvm::SmallVectorImpl<Type> &resultTypes,
                              OpBuilder &builder);

} // namespace stablehlo

/// Result layouts of a custom call whose results all alias an operand: each
/// result takes the layout of the operand it aliases. Returns null (and emits
/// an error on `op`) if some result aliases no operand.
static ArrayAttr getAliasedResultLayouts(Operation *op,
                                         ArrayAttr operandLayouts,
                                         ArrayAttr outputOperandAliases) {
  SmallVector<Attribute> layouts;
  for (unsigned idx = 0, e = op->getNumResults(); idx < e; ++idx) {
    Attribute layout = nullptr;
    if (outputOperandAliases) {
      for (auto attr : outputOperandAliases) {
        auto alias = cast<stablehlo::OutputOperandAliasAttr>(attr);
        auto outIdxs = alias.getOutputTupleIndices();
        bool matches = e == 1 ? outIdxs.empty()
                              : (outIdxs.size() == 1 && outIdxs[0] == idx);
        if (matches && alias.getOperandTupleIndices().empty() &&
            alias.getOperandIndex() < (int64_t)operandLayouts.size()) {
          layout = operandLayouts[alias.getOperandIndex()];
          break;
        }
      }
    }
    if (!layout) {
      op->emitError() << "each result should match to an operand, could "
                         "not find operand for result #"
                      << idx;
      return nullptr;
    }
    layouts.push_back(layout);
  }
  return ArrayAttr::get(op->getContext(), layouts);
}

static InFlightDiagnostic &operator<<(InFlightDiagnostic &diag, AffineMap map) {
  std::string str;
  llvm::raw_string_ostream os(str);
  map.print(os);
  return diag << str;
}

static void printAsOperand(InFlightDiagnostic &diag, Value value,
                           const OpPrintingFlags &flags) {
  std::string str;
  llvm::raw_string_ostream os(str);
  value.printAsOperand(os, flags);
  diag << str;
}

} // namespace mlir
