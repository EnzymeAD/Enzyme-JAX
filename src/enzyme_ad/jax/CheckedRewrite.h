#pragma once

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir {
namespace enzyme {

static constexpr StringRef kDisablePatternAttrName =
    "enzymexla.disable_hlo_opts";

/// Whether every operand and result of `op` has a static `RankedTensorType`.
inline bool hasOnlyStaticRankedTensorTypes(Operation *op) {
  for (Type type : op->getResultTypes()) {
    auto rankedType = dyn_cast<RankedTensorType>(type);
    if (!rankedType || !rankedType.hasStaticShape())
      return false;
  }
  for (Type type : op->getOperandTypes()) {
    auto rankedType = dyn_cast<RankedTensorType>(type);
    if (!rankedType || !rankedType.hasStaticShape())
      return false;
  }
  return true;
}

static LogicalResult failIfDynamicShape(Operation *op,
                                        PatternRewriter &rewriter) {
  for (auto type : op->getResultTypes()) {
    auto rType = dyn_cast<RankedTensorType>(type);
    if (!rType || !rType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "unsupported dynamic shape for output.");
  }

  for (auto type : op->getOperandTypes()) {
    auto rType = dyn_cast<RankedTensorType>(type);
    if (!rType || !rType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "unsupported dynamic shape for input.");
  }

  return success();
}

static LogicalResult failIfFuncOpInterfaceHasAttr(Operation *op,
                                                  StringRef attrName,
                                                  PatternRewriter &rewriter) {
  for (Operation *parent = op;
       (parent = parent->getParentWithTrait<OpTrait::IsIsolatedFromAbove>());) {
    auto func = dyn_cast<FunctionOpInterface>(parent);
    if (!func)
      continue;
    if (func->hasDiscardableAttrOfType<UnitAttr>(attrName))
      return rewriter.notifyMatchFailure(op, "disabled by attribute.");
    break;
  }

  return success();
}

/// Whether the patterns are being applied, on this thread, below an op with
/// no function around it or in it that carries `kDisablePatternAttrName`.
/// Every pattern tried on an op otherwise walks to the function of that op.
inline thread_local bool patternsEnabledInScope = false;

/// Whether every op in the current greedy rewrite scope on this thread has
/// only static `RankedTensorType` operands and results. Only enabled when a
/// `RewriterBase::Listener` calls `notifyStaticShapesOp` on insertions and
/// in-place modifications.
inline thread_local bool staticShapesInScope = false;

/// Drops `staticShapesInScope` if `op` has a dynamic or non-tensor type.
inline void notifyStaticShapesOp(Operation *op) {
  if (staticShapesInScope && !hasOnlyStaticRankedTensorTypes(op))
    staticShapesInScope = false;
}

/// Whether `op` is a `FunctionOpInterface` carrying `kDisablePatternAttrName`.
inline bool disablesPatterns(Operation *op) {
  return op->getDiscardableAttr(kDisablePatternAttrName) &&
         isa<FunctionOpInterface>(op);
}

/// Sets `patternsEnabledInScope` (and optionally `staticShapesInScope`) for
/// its lifetime by scanning `root` once. Passing `nullptr` conservatively
/// clears both flags for the lifetime of the guard. Callers passing
/// `trackStaticShapes = true` must attach a listener that forwards insertions
/// and in-place modifications to `notifyStaticShapesOp`.
class CheckedRewriteScope {
public:
  explicit CheckedRewriteScope(Operation *root, bool trackStaticShapes = false)
      : previousPatternsEnabled(patternsEnabledInScope),
        previousStaticShapes(staticShapesInScope) {
    if (!root) {
      patternsEnabledInScope = false;
      staticShapesInScope = false;
      return;
    }
    bool disabled = false;
    for (Operation *op = root; op && !disabled; op = op->getParentOp())
      disabled = disablesPatterns(op);
    bool allStatic = trackStaticShapes;
    if (!disabled || allStatic) {
      root->walk([&](Operation *op) {
        if (!disabled && disablesPatterns(op))
          disabled = true;
        if (allStatic && !hasOnlyStaticRankedTensorTypes(op))
          allStatic = false;
        return (disabled && !allStatic) ? WalkResult::interrupt()
                                        : WalkResult::advance();
      });
    }
    patternsEnabledInScope = !disabled;
    staticShapesInScope = allStatic;
  }
  ~CheckedRewriteScope() {
    patternsEnabledInScope = previousPatternsEnabled;
    staticShapesInScope = previousStaticShapes;
  }
  CheckedRewriteScope(const CheckedRewriteScope &) = delete;
  CheckedRewriteScope &operator=(const CheckedRewriteScope &) = delete;

private:
  bool previousPatternsEnabled;
  bool previousStaticShapes;
};

/// Forwards rewriter notifications while keeping `staticShapesInScope` valid.
class StaticShapesForwardingListener : public RewriterBase::ForwardingListener {
public:
  explicit StaticShapesForwardingListener(OpBuilder::Listener *base)
      : ForwardingListener(base) {}

  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    notifyStaticShapesOp(op);
    ForwardingListener::notifyOperationInserted(op, previous);
  }

  void notifyOperationModified(Operation *op) override {
    notifyStaticShapesOp(op);
    ForwardingListener::notifyOperationModified(op);
  }
};

/// Fails if the function of `op` disables the patterns.
inline LogicalResult failIfPatternsDisabled(Operation *op,
                                            PatternRewriter &rewriter) {
  if (patternsEnabledInScope)
    return success();
  return failIfFuncOpInterfaceHasAttr(op, kDisablePatternAttrName, rewriter);
}

template <typename OpTy, typename Child>
struct CheckedOpRewritePattern : public OpRewritePattern<OpTy> {
  using Base = OpRewritePattern<OpTy>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(OpTy op, PatternRewriter &rewriter) const override final {
    if (failed(failIfPatternsDisabled(op, rewriter)))
      return failure();

    if (!staticShapesInScope && !((Child *)this)->supportsDynamicShapes()) {
      LogicalResult res = failIfDynamicShape(op, rewriter);
      if (res.failed())
        return res;
    }

    return ((Child *)this)->matchAndRewriteImpl(op, rewriter);
  }

  bool supportsDynamicShapes() const { return false; }
};

template <template <typename> class TraitType, typename Child>
struct CheckedOpTraitRewritePattern : public OpTraitRewritePattern<TraitType> {
  using Base = OpTraitRewritePattern<TraitType>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(Operation *op,
                  PatternRewriter &rewriter) const override final {
    if (failed(failIfPatternsDisabled(op, rewriter)))
      return failure();

    if (!staticShapesInScope && !((Child *)this)->supportsDynamicShapes()) {
      auto res = failIfDynamicShape(op, rewriter);
      if (res.failed())
        return res;
    }

    return ((Child *)this)->matchAndRewriteImpl(op, rewriter);
  }

  bool supportsDynamicShapes() const { return false; }
};

} // namespace enzyme
} // namespace mlir
