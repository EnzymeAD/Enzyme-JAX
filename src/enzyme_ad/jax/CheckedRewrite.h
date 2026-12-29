#pragma once

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir {
namespace enzyme {

static constexpr StringRef kDisablePatternAttrName =
    "enzymexla.disable_hlo_opts";

// Per-driver fast-path flags populated once before greedy pattern rewriting so
// CheckedOpRewritePattern does not re-walk parent functions and operand/result
// types on every (op, pattern) probe. Defaults to false for standalone use.
struct CheckedRewriteContext {
  bool skipDisableAttrCheck = false;
  bool allStaticRankedTensors = false;
};

inline thread_local CheckedRewriteContext currentCheckedRewriteContext;

inline bool hasOnlyStaticRankedTensorTypes(Operation *op) {
  for (Type type : op->getResultTypes()) {
    auto rType = dyn_cast<RankedTensorType>(type);
    if (!rType || !rType.hasStaticShape())
      return false;
  }
  for (Type type : op->getOperandTypes()) {
    auto rType = dyn_cast<RankedTensorType>(type);
    if (!rType || !rType.hasStaticShape())
      return false;
  }
  return true;
}

inline bool hasDisablePatternAttr(Operation *op) {
  return isa<FunctionOpInterface>(op) &&
         op->hasDiscardableAttrOfType<UnitAttr>(kDisablePatternAttrName);
}

inline void updateCheckedRewriteContextForOp(Operation *op) {
  auto &ctx = currentCheckedRewriteContext;
  if (ctx.allStaticRankedTensors && !hasOnlyStaticRankedTensorTypes(op))
    ctx.allStaticRankedTensors = false;
  if (ctx.skipDisableAttrCheck && hasDisablePatternAttr(op))
    ctx.skipDisableAttrCheck = false;
}

// Pre-scans `target` once to determine whether the disable attribute is absent
// everywhere inside it (and on its enclosing FunctionOpInterface, if any) and
// whether every op in `target` only uses static RankedTensorTypes.
inline CheckedRewriteContext analyzeCheckedRewriteContext(Operation *target) {
  CheckedRewriteContext ctx;
  ctx.skipDisableAttrCheck = true;
  ctx.allStaticRankedTensors = true;

  if (!isa<FunctionOpInterface>(target)) {
    for (Operation *parent = target;
         (parent =
              parent->getParentWithTrait<OpTrait::IsIsolatedFromAbove>());) {
      if (auto func = dyn_cast<FunctionOpInterface>(parent)) {
        if (func->hasDiscardableAttrOfType<UnitAttr>(kDisablePatternAttrName))
          ctx.skipDisableAttrCheck = false;
        break;
      }
    }
  }

  target->walk([&](Operation *op) {
    if (ctx.skipDisableAttrCheck && hasDisablePatternAttr(op))
      ctx.skipDisableAttrCheck = false;
    if (ctx.allStaticRankedTensors && !hasOnlyStaticRankedTensorTypes(op))
      ctx.allStaticRankedTensors = false;
    if (!ctx.skipDisableAttrCheck && !ctx.allStaticRankedTensors)
      return WalkResult::interrupt();
    return WalkResult::advance();
  });

  return ctx;
}

class ScopedCheckedRewriteContext {
public:
  explicit ScopedCheckedRewriteContext(CheckedRewriteContext next)
      : saved(currentCheckedRewriteContext) {
    currentCheckedRewriteContext = next;
  }
  ~ScopedCheckedRewriteContext() { currentCheckedRewriteContext = saved; }
  ScopedCheckedRewriteContext(const ScopedCheckedRewriteContext &) = delete;
  ScopedCheckedRewriteContext &
  operator=(const ScopedCheckedRewriteContext &) = delete;

private:
  CheckedRewriteContext saved;
};

static LogicalResult failIfDynamicShape(Operation *op,
                                        PatternRewriter &rewriter) {
  if (currentCheckedRewriteContext.allStaticRankedTensors)
    return success();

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
  if (attrName == kDisablePatternAttrName &&
      currentCheckedRewriteContext.skipDisableAttrCheck)
    return success();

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

template <typename OpTy, typename Child>
struct CheckedOpRewritePattern : public OpRewritePattern<OpTy> {
  using Base = OpRewritePattern<OpTy>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(OpTy op, PatternRewriter &rewriter) const override final {
    LogicalResult res =
        failIfFuncOpInterfaceHasAttr(op, kDisablePatternAttrName, rewriter);
    if (res.failed())
      return res;

    if (!((Child *)this)->supportsDynamicShapes()) {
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
    LogicalResult res =
        failIfFuncOpInterfaceHasAttr(op, kDisablePatternAttrName, rewriter);
    if (res.failed())
      return res;

    if (!((Child *)this)->supportsDynamicShapes()) {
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
