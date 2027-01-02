//===- TransformOps.cpp - Definition of transform extension ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/TransformOps/TransformOps.h"

#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/BlockOpOrder.h"
#include "src/enzyme_ad/jax/CheckedRewrite.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Passes/EnzymeHLOPatterns.h"
#include "src/enzyme_ad/jax/TransformOps/OpInterfaces.cpp.inc"

#include <memory>
#include <mutex>

#define GET_OP_CLASSES
#include "src/enzyme_ad/jax/TransformOps/TransformOps.cpp.inc"
#include "src/enzyme_ad/jax/TransformOps/TransformOpsImpl.cpp.inc"

using namespace mlir;
using namespace mlir::enzyme;

namespace mlir {
namespace transform {

void ApplyPadDotGeneralPatterns::populatePatterns(RewritePatternSet &patterns) {
  addPadDotGeneral(patterns, getParameter(), *getContext(),
                   PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanCompareSimplify::populatePatterns(RewritePatternSet &patterns) {
  addNoNanCompareSimplify(patterns, getParameter(), *getContext(),
                          PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanCompareAbs::populatePatterns(RewritePatternSet &patterns) {
  addNoNanCompareAbs(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(1)));
}
void ApplyAbsOfExpSimplify::populatePatterns(RewritePatternSet &patterns) {
  addAbsOfExpSimplify(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDotGeneralSimplify::populatePatterns(RewritePatternSet &patterns) {
  addDotGeneralSimplify(patterns, getParameter(), *getContext(),
                        PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNotCompare::populatePatterns(RewritePatternSet &patterns) {
  addNotCompare(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyCommonCompareExpressionRewrite::populatePatterns(
    RewritePatternSet &patterns) {
  populatePatternsWithBlockOrder(patterns, nullptr);
}
void ApplyCommonCompareExpressionRewrite::populatePatternsWithBlockOrder(
    RewritePatternSet &patterns, enzyme::BlockOpOrder *blockOrder) {
  addCommonCompareExpressionRewrite(patterns, getParameter(), *getContext(),
                                    PatternBenefit(getBenefit().value_or(1)),
                                    blockOrder);
}
void ApplySquareAbsSimplify::populatePatterns(RewritePatternSet &patterns) {
  addSquareAbsSimplify(patterns, getParameter(), *getContext(),
                       PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanSelfSubSimplify::populatePatterns(RewritePatternSet &patterns) {
  addNoNanSelfSubSimplify(patterns, getParameter(), *getContext(),
                          PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanAddSubSimplify::populatePatterns(RewritePatternSet &patterns) {
  addNoNanAddSubSimplify(patterns, getParameter(), *getContext(),
                         PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanMulSimplify::populatePatterns(RewritePatternSet &patterns) {
  addNoNanMulSimplify(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyMulZeroPadPatterns::populatePatterns(RewritePatternSet &patterns) {
  addMulZeroPad(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDivZeroPadPatterns::populatePatterns(RewritePatternSet &patterns) {
  addDivZeroPad(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyBinopPadToConcatMulPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addBinopPadToConcatMul(patterns, getParameter(), *getContext(),
                         PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanDivSimplify::populatePatterns(RewritePatternSet &patterns) {
  addNoNanDivSimplify(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyNoNanZeroBasePowSimplify::populatePatterns(
    RewritePatternSet &patterns) {
  addNoNanZeroBasePowSimplify(patterns, getParameter(), *getContext(),
                              PatternBenefit(getBenefit().value_or(1)));
}
void ApplySelfSubtractToConvolutionLikePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addSelfSubtractToConvolutionLike(patterns, getParameter(), *getContext(),
                                   PatternBenefit(getBenefit().value_or(1)),
                                   getPrecision().value_or(0));
}
void ApplySelfAddToConvolutionLikePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addSelfAddToConvolutionLike(patterns, getParameter(), *getContext(),
                              PatternBenefit(getBenefit().value_or(1)),
                              getPrecision().value_or(0));
}
void ApplySelfMulToConvolutionLikePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addSelfMulToConvolutionLike(patterns, getParameter(), *getContext(),
                              PatternBenefit(getBenefit().value_or(1)),
                              getPrecision().value_or(0));
}
void ApplyWhileSimplifyPatterns::populatePatterns(RewritePatternSet &patterns) {
  addWhileSimplify(patterns, getParameter(), *getContext(),
                   PatternBenefit(getBenefit().value_or(0)));
}
void ApplyWhileLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addWhileLICM(patterns, getParameter(), *getContext(),
               PatternBenefit(getBenefit().value_or(0)));
}
void ApplyLoopUnswitchPatterns::populatePatterns(RewritePatternSet &patterns) {
  addLoopUnswitch(patterns, getParameter(), *getContext(),
                  PatternBenefit(getBenefit().value_or(1)));
}
void ApplySliceLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addSliceLICM(patterns, getParameter(), *getContext(),
               PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDotGeneralLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addDotGeneralLICM(patterns, getParameter(), *getContext(),
                    PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReverseLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addReverseLICM(patterns, getParameter(), *getContext(),
                 PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReduceLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addReduceLICM(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReduceWindowLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addReduceWindowLICM(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDUSLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addDUSLICM(patterns, getParameter(), *getContext(),
             PatternBenefit(getBenefit().value_or(1)));
}
void ApplyPadLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addPadLICM(patterns, getParameter(), *getContext(),
             PatternBenefit(getBenefit().value_or(1)));
}
void ApplyRotateLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addRotateLICM(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyExtendLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addExtendLICM(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyWrapLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addWrapLICM(patterns, getParameter(), *getContext(),
              PatternBenefit(getBenefit().value_or(1)));
}
void ApplyElementwiseLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addElementwiseLICM(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(1)));
}
void ApplyConcatenateLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addConcatenateLICM(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(1)));
}
void ApplyBroadcastInDimLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addBroadcastInDimLICM(patterns, getParameter(), *getContext(),
                        PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReshapeLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addReshapeLICM(patterns, getParameter(), *getContext(),
                 PatternBenefit(getBenefit().value_or(1)));
}
void ApplyTransposeLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addTransposeLICM(patterns, getParameter(), *getContext(),
                   PatternBenefit(getBenefit().value_or(1)));
}
void ApplyConvolutionLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addConvolutionLICM(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDynamicSliceLICMPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addDynamicSliceLICM(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyScatterLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addScatterLICM(patterns, getParameter(), *getContext(),
                 PatternBenefit(getBenefit().value_or(1)));
}
void ApplyGatherLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addGatherLICM(patterns, getParameter(), *getContext(),
                PatternBenefit(getBenefit().value_or(1)));
}
void ApplyIotaLICMPatterns::populatePatterns(RewritePatternSet &patterns) {
  addIotaLICM(patterns, getParameter(), *getContext(),
              PatternBenefit(getBenefit().value_or(1)));
}
void ApplyIotaSimplifyPatterns::populatePatterns(RewritePatternSet &patterns) {
  addIotaSimplify(patterns, getParameter(), *getContext(),
                  PatternBenefit(getBenefit().value_or(1)));
}
void ApplyRecognizeFromConstantPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addRecognizeFromConstant(patterns, getParameter(), *getContext(),
                           PatternBenefit(getBenefit().value_or(1)));
}
void ApplyConcatConstPropPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addConcatConstProp(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(1)));
}
void ApplyScatterConstFoldPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addScatterConstFold(patterns, getParameter(), *getContext(),
                      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyPadSimplifyPatterns::populatePatterns(RewritePatternSet &patterns) {
  addPadSimplify(patterns, getParameter(), *getContext(),
                 PatternBenefit(getBenefit().value_or(1)));
}
void ApplyDynamicUpdateSliceConstPropPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addDynamicUpdateSliceConstProp(patterns, getParameter(), *getContext(),
                                 PatternBenefit(getBenefit().value_or(1)));
}
void ApplyBroadcastInDimSimplifyPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addBroadcastInDimSimplify(patterns, getParameter(), *getContext(),
                            PatternBenefit(getBenefit().value_or(1)));
}
void ConcatenateOpCanonPatterns::populatePatterns(RewritePatternSet &patterns) {
  addConcatenateOpCanon(patterns, getParameter(), *getContext(),
                        PatternBenefit(getBenefit().value_or(1)));
}
void SelectOpCanonPatterns::populatePatterns(RewritePatternSet &patterns) {
  addSelectOpCanon(patterns, getParameter(), *getContext(),
                   PatternBenefit(getBenefit().value_or(1)));
}
void ApplyTransposeElementwisePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  populatePatternsWithBlockOrder(patterns, nullptr);
}
void ApplyTransposeElementwisePatterns::populatePatternsWithBlockOrder(
    RewritePatternSet &patterns, enzyme::BlockOpOrder *blockOrder) {
  addTransposeElementwise(patterns, getParameter(), *getContext(),
                          PatternBenefit(getBenefit().value_or(1)), blockOrder);
}
void ApplyTransposeElementwiseTransposeAbsPatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addTransposeElementwiseTranspose(patterns, getParameter(), *getContext(),
                                   PatternBenefit(getBenefit().value_or(1)));
}
void ApplyTransposeLikeBroadcastElementwisePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addTransposeLikeBroadcastElementwise(
      patterns, getParameter(), *getContext(),
      PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReshapeElementwisePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addReshapeElementwise(patterns, getParameter(), *getContext(),
                        PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReshapeElementwiseOnlyFusiblePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addReshapeElementwiseOnlyFusible(patterns, getParameter(), *getContext(),
                                   PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReshapeSlicePatterns::populatePatterns(RewritePatternSet &patterns) {
  addReshapeSlice(patterns, getParameter(), *getContext(),
                  PatternBenefit(getBenefit().value_or(1)));
}
void ApplyReshapeDynamicSlicePatterns::populatePatterns(
    RewritePatternSet &patterns) {
  addReshapeDynamicSlice(patterns, getParameter(), *getContext(),
                         PatternBenefit(getBenefit().value_or(1)));
}
void ApplySumToConvPatterns::populatePatterns(RewritePatternSet &patterns) {
  addSumToConv(patterns, getParameter(), *getContext(),
               PatternBenefit(getBenefit().value_or(0)),
               getPrecision().value_or(0));
}
void ExtendUnaryElementwise::populatePatterns(RewritePatternSet &patterns) {
  addExtendUnaryElementwise(patterns, getParameter(), *getContext(),
                            PatternBenefit(getBenefit().value_or(0)));
}
void WrapUnaryElementwise::populatePatterns(RewritePatternSet &patterns) {
  addWrapUnaryElementwise(patterns, getParameter(), *getContext(),
                          PatternBenefit(getBenefit().value_or(0)));
}
void EnzymeHLOUnroll::populatePatterns(RewritePatternSet &patterns) {
  addEnzymeHLOUnroll(patterns, getParameter(), *getContext(),
                     PatternBenefit(getBenefit().value_or(0)));
}

namespace {
class BlockOpOrderForwardingListener : public RewriterBase::ForwardingListener {
public:
  BlockOpOrderForwardingListener(OpBuilder::Listener *base,
                                 enzyme::BlockOpOrder &blockOrder)
      : ForwardingListener(base), blockOrder(blockOrder) {}

  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    enzyme::notifyStaticShapesOp(op);
    blockOrder.notifyOperationInserted(op, previous);
    ForwardingListener::notifyOperationInserted(op, previous);
  }
  void notifyOperationModified(Operation *op) override {
    enzyme::notifyStaticShapesOp(op);
    ForwardingListener::notifyOperationModified(op);
  }
  void notifyBlockInserted(Block *block, Region *previous,
                           Region::iterator previousIt) override {
    blockOrder.notifyBlockInserted(block, previous, previousIt);
    ForwardingListener::notifyBlockInserted(block, previous, previousIt);
  }
  void notifyBlockErased(Block *block) override {
    blockOrder.notifyBlockErased(block);
    ForwardingListener::notifyBlockErased(block);
  }
  void notifyOperationErased(Operation *op) override {
    blockOrder.notifyOperationErased(op);
    ForwardingListener::notifyOperationErased(op);
  }
  // Greedy pattern application never inspects match-failure diagnostics;
  // suppress forwarding so TransformRewriter's ErrorCheckingTrackingListener
  // does not construct an mlir::Diagnostic on every failed pattern match.
  void notifyMatchFailure(
      Location loc, function_ref<void(Diagnostic &)> reasonCallback) override {}

private:
  enzyme::BlockOpOrder &blockOrder;
};

struct PatternOpKey {
  const void *name;
  const void *properties;
  const void *attrs;
  bool operator==(const PatternOpKey &other) const {
    return name == other.name && properties == other.properties &&
           attrs == other.attrs;
  }
};

struct FrozenPatternCacheKey {
  size_t numRegisteredOps;
  size_t numLoadedDialects;
  SmallVector<PatternOpKey> ops;
  bool operator==(const FrozenPatternCacheKey &other) const {
    return numRegisteredOps == other.numRegisteredOps &&
           numLoadedDialects == other.numLoadedDialects && ops == other.ops;
  }
};

struct FrozenPatternCache {
  static constexpr size_t kMaxEntries = 32;
  SmallVector<std::pair<FrozenPatternCacheKey, FrozenRewritePatternSet>>
      entries;
};
static FrozenRewritePatternSet
getOrCreateFrozenPatterns(ApplyEnzymeHLOPatternsOp applyOp,
                          TransformState &state,
                          enzyme::BlockOpOrder &blockOrder) {
  MLIRContext *ctx = applyOp.getContext();
  auto *dialect = ctx->getLoadedDialect<enzymexla::EnzymeXLADialect>();
  bool canCache = dialect != nullptr;
  FrozenPatternCacheKey cacheKey;
  if (canCache) {
    cacheKey.numRegisteredOps = ctx->getRegisteredOperations().size();
    cacheKey.numLoadedDialects = ctx->getLoadedDialects().size();
    if (!applyOp.getRegion().empty()) {
      for (Operation &op : applyOp.getRegion().front()) {
        if (!isa<SearchablePatternDescriptorOpInterface>(&op) ||
            op.getNumOperands() != 0 || op.getNumRegions() != 0) {
          canCache = false;
          break;
        }
        cacheKey.ops.push_back(PatternOpKey{
            op.getName().getAsOpaquePointer(),
            op.getPropertiesAsAttribute().getAsOpaquePointer(),
            op.getDiscardableAttrDictionary().getAsOpaquePointer()});
      }
    }
  }

  if (canCache) {
    std::lock_guard<std::mutex> lock(dialect->getPatternSetCacheMutex());
    auto &slot = dialect->getPatternSetCache();
    if (slot) {
      auto *cache = static_cast<FrozenPatternCache *>(slot.get());
      for (const auto &[key, value] : cache->entries) {
        if (key == cacheKey)
          return value;
      }
    }
  }

  RewritePatternSet patterns(ctx);
  if (!applyOp.getRegion().empty()) {
    for (Operation &op : applyOp.getRegion().front()) {
      if (auto blockOrderDesc =
              dyn_cast<BlockOrderPatternDescriptorOpInterface>(&op)) {
        // Cached pattern sets must not capture a stack-allocated
        // `BlockOpOrder *`; patterns resolve the thread-local active order via
        // `enzyme::effectiveBlockOrder`.
        blockOrderDesc.populatePatternsWithBlockOrder(
            patterns, canCache ? nullptr : &blockOrder);
      } else if (canCache) {
        cast<PatternDescriptorOpInterface>(&op).populatePatterns(patterns);
      } else {
        cast<PatternDescriptorOpInterface>(&op).populatePatternsWithState(
            patterns, state);
      }
    }
  }

  FrozenRewritePatternSet frozenPatterns(std::move(patterns));
  if (canCache) {
    std::lock_guard<std::mutex> lock(dialect->getPatternSetCacheMutex());
    auto &slot = dialect->getPatternSetCache();
    if (!slot)
      slot = std::make_shared<FrozenPatternCache>();
    auto *cache = static_cast<FrozenPatternCache *>(slot.get());
    bool alreadyInserted = false;
    for (const auto &entry : cache->entries) {
      if (entry.first == cacheKey) {
        alreadyInserted = true;
        break;
      }
    }
    if (!alreadyInserted) {
      if (cache->entries.size() >= FrozenPatternCache::kMaxEntries)
        cache->entries.erase(cache->entries.begin());
      cache->entries.emplace_back(std::move(cacheKey), frozenPatterns);
    }
  }
  return frozenPatterns;
}
} // namespace

DiagnosedSilenceableFailure
ApplyEnzymeHLOPatternsOp::apply(TransformRewriter &rewriter,
                                TransformResults &results,
                                TransformState &state) {
  SmallVector<Operation *> targets =
      llvm::to_vector(state.getPayloadOps(getTarget()));
  if (targets.empty())
    return DiagnosedSilenceableFailure::success();

  enzyme::BlockOpOrder blockOrder;
  FrozenRewritePatternSet frozenPatterns =
      getOrCreateFrozenPatterns(*this, state, blockOrder);

  BlockOpOrderForwardingListener listener(rewriter.getListener(), blockOrder);
  GreedyRewriteConfig baseConfig;
  baseConfig.setListener(&listener);
  baseConfig.setMaxIterations(getMaxIterations() == -1
                                  ? GreedyRewriteConfig::kNoLimit
                                  : getMaxIterations());
  baseConfig.setMaxNumRewrites(getMaxNumRewrites() == -1
                                   ? GreedyRewriteConfig::kNoLimit
                                   : getMaxNumRewrites());

  enzyme::ActiveBlockOpOrderScope activeOrder(&blockOrder);
  OpBuilder::InsertionGuard guard(rewriter);
  SmallVector<Diagnostic> silenceableStack;
  for (Operation *target : targets) {
    if (target->isAncestor(getOperation())) {
      DiagnosedDefiniteFailure diag =
          emitDefiniteFailure()
          << "cannot apply transform to itself (or one of its ancestors)";
      diag.attachNote(target->getLoc()) << "target payload op";
      return diag;
    }

    blockOrder.clear();
    rewriter.setInsertionPoint(target);

    // The ops the patterns reach are below the isolated op around `target`.
    Operation *isolated =
        target->hasTrait<OpTrait::IsIsolatedFromAbove>()
            ? target
            : target->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
    enzyme::CheckedRewriteScope rewriteScope(isolated,
                                             /*trackStaticShapes=*/true);

    GreedyRewriteConfig config = baseConfig;
    if (target->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      config.enableCSEBetweenIterations(getApplyCse());
      if (failed(applyPatternsGreedily(target, frozenPatterns, config))) {
        DiagnosedSilenceableFailure diag =
            emitSilenceableFailure(target)
            << "greedy pattern application failed";
        diag.takeDiagnostics(silenceableStack);
      }
      continue;
    }

    static constexpr int64_t kNumMaxIterations = 50;
    int64_t iteration = 0;
    bool cseChanged = false;
    bool targetFailed = false;
    do {
      SmallVector<Operation *> ops;
      target->walk([&](Operation *nestedOp) {
        if (target != nestedOp)
          ops.push_back(nestedOp);
      });

      if (failed(applyOpPatternsGreedily(ops, frozenPatterns, config))) {
        DiagnosedSilenceableFailure diag =
            emitSilenceableFailure(target)
            << "greedy pattern application failed";
        diag.takeDiagnostics(silenceableStack);
        targetFailed = true;
        break;
      }

      if (getApplyCse()) {
        DominanceInfo domInfo;
        mlir::eliminateCommonSubExpressions(rewriter, domInfo, target,
                                            &cseChanged);
        // CSE uses the outer rewriter rather than `listener`, so drop cached
        // block labels before the next iteration.
        if (cseChanged)
          blockOrder.clear();
      }
    } while (cseChanged && ++iteration < kNumMaxIterations);

    if (!targetFailed && iteration == kNumMaxIterations)
      return emitDefiniteFailure() << "fixpoint iteration did not converge";
  }

  if (!silenceableStack.empty())
    return DiagnosedSilenceableFailure::silenceableFailure(
        std::move(silenceableStack));
  return DiagnosedSilenceableFailure::success();
}

LogicalResult ApplyEnzymeHLOPatternsOp::verify() {
  if (!getRegion().empty()) {
    for (Operation &op : getRegion().front()) {
      if (!isa<PatternDescriptorOpInterface>(&op)) {
        InFlightDiagnostic diag = emitOpError()
                                  << "expected children ops to implement "
                                     "PatternDescriptorOpInterface";
        diag.attachNote(op.getLoc()) << "op without interface";
        return diag;
      }
    }
  }
  return success();
}

void ApplyEnzymeHLOPatternsOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

void ApplyEnzymeHLOPatternsOp::build(
    OpBuilder &builder, OperationState &result, Value target,
    function_ref<void(OpBuilder &, Location)> bodyBuilder) {
  result.addOperands(target);

  OpBuilder::InsertionGuard g(builder);
  Region *region = result.addRegion();
  builder.createBlock(region);
  if (bodyBuilder)
    bodyBuilder(builder, result.location);
}

} // namespace transform
} // namespace mlir

namespace {
class EnzymeJaxTransformExtension
    : public transform::TransformDialectExtension<EnzymeJaxTransformExtension> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EnzymeJaxTransformExtension)
  using Base::Base;

  void init() {
    registerTransformOps<
#define GET_OP_LIST
#include "src/enzyme_ad/jax/TransformOps/TransformOps.cpp.inc"
        >();
  }
};
} // namespace

void mlir::enzyme::registerEnzymeJaxTransformExtension(
    DialectRegistry &registry) {
  registry.addExtensions<EnzymeJaxTransformExtension>();
}

template <typename... OpType> static SmallVector<StringRef> extractNames() {
  SmallVector<StringRef> names;
  (([&] {
     if constexpr (OpType::template hasTrait<
                       SearchablePatternDescriptorOpInterface::Trait>())
       names.push_back(OpType::getOperationName());
   }()),
   ...);
  return names;
}

SmallVector<StringRef> mlir::enzyme::getTransformOperationNames() {
  return extractNames<
#define GET_OP_LIST
#include "src/enzyme_ad/jax/TransformOps/TransformOps.cpp.inc"
      >();
}
