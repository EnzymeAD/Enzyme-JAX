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
#include "src/enzyme_ad/jax/Passes/EnzymeHLOPatterns.h"
#include "src/enzyme_ad/jax/TransformOps/OpInterfaces.cpp.inc"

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
    blockOrder.notifyOperationInserted(op, previous);
    ForwardingListener::notifyOperationInserted(op, previous);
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

/// Dispatches a group of trait- or interface-rooted patterns that share the
/// same root kind, benefit, and recursion bound in insertion order.
class GroupedRootRewritePattern final : public RewritePattern {
public:
  static std::unique_ptr<GroupedRootRewritePattern>
  createForTrait(TypeID traitID, PatternBenefit benefit, MLIRContext *ctx,
                 bool hasBoundedRecursion) {
    return std::unique_ptr<GroupedRootRewritePattern>(
        new GroupedRootRewritePattern(MatchTraitOpTypeTag(), traitID, benefit,
                                      ctx, hasBoundedRecursion));
  }

  static std::unique_ptr<GroupedRootRewritePattern>
  createForInterface(TypeID interfaceID, PatternBenefit benefit,
                     MLIRContext *ctx, bool hasBoundedRecursion) {
    return std::unique_ptr<GroupedRootRewritePattern>(
        new GroupedRootRewritePattern(MatchInterfaceOpTypeTag(), interfaceID,
                                      benefit, ctx, hasBoundedRecursion));
  }

  void addPattern(std::unique_ptr<RewritePattern> pattern) {
    patterns.push_back(std::move(pattern));
  }

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    for (const std::unique_ptr<RewritePattern> &pattern : patterns) {
      rewriter.setInsertionPoint(op);
      if (succeeded(pattern->matchAndRewrite(op, rewriter)))
        return success();
    }
    return failure();
  }

private:
  GroupedRootRewritePattern(MatchTraitOpTypeTag tag, TypeID traitID,
                            PatternBenefit benefit, MLIRContext *ctx,
                            bool hasBoundedRecursion)
      : RewritePattern(tag, traitID, benefit, ctx) {
    if (hasBoundedRecursion)
      setHasBoundedRewriteRecursion();
    setDebugName("GroupedRootRewritePattern");
  }

  GroupedRootRewritePattern(MatchInterfaceOpTypeTag tag, TypeID interfaceID,
                            PatternBenefit benefit, MLIRContext *ctx,
                            bool hasBoundedRecursion)
      : RewritePattern(tag, interfaceID, benefit, ctx) {
    if (hasBoundedRecursion)
      setHasBoundedRewriteRecursion();
    setDebugName("GroupedRootRewritePattern");
  }

  SmallVector<std::unique_ptr<RewritePattern>> patterns;
};

struct OpenPatternGroup {
  bool isTrait;
  TypeID id;
  PatternBenefit benefit;
  bool hasBoundedRecursion;
  size_t firstIndex;
  GroupedRootRewritePattern *group = nullptr;
};

void closeOpenGroupsAtBenefit(SmallVectorImpl<OpenPatternGroup> &openGroups,
                              PatternBenefit benefit) {
  size_t write = 0;
  for (const OpenPatternGroup &group : openGroups) {
    if (group.benefit != benefit)
      openGroups[write++] = group;
  }
  openGroups.truncate(write);
}

void closeConflictingOpenGroups(SmallVectorImpl<OpenPatternGroup> &openGroups,
                                PatternBenefit benefit,
                                std::optional<RegisteredOperationName> info) {
  size_t write = 0;
  for (const OpenPatternGroup &group : openGroups) {
    bool conflicts = group.benefit == benefit &&
                     (!info || (group.isTrait ? info->hasTrait(group.id)
                                              : info->hasInterface(group.id)));
    if (!conflicts)
      openGroups[write++] = group;
  }
  openGroups.truncate(write);
}

/// Coalesces trait- and interface-rooted patterns without changing the relative
/// matching order of patterns that can match the same operation at the same
/// benefit.
void groupTraitAndInterfacePatterns(RewritePatternSet &patterns) {
  std::vector<std::unique_ptr<RewritePattern>> &nativePatterns =
      patterns.getNativePatterns();
  if (nativePatterns.size() < 2)
    return;

  std::vector<std::unique_ptr<RewritePattern>> grouped;
  grouped.reserve(nativePatterns.size());
  SmallVector<OpenPatternGroup> openGroups;

  for (std::unique_ptr<RewritePattern> &pattern : nativePatterns) {
    PatternBenefit benefit = pattern->getBenefit();
    if (benefit.isImpossibleToMatch()) {
      grouped.push_back(std::move(pattern));
      continue;
    }

    if (std::optional<OperationName> rootName = pattern->getRootKind()) {
      closeConflictingOpenGroups(openGroups, benefit,
                                 rootName->getRegisteredInfo());
      grouped.push_back(std::move(pattern));
      continue;
    }

    std::optional<TypeID> traitID = pattern->getRootTraitID();
    std::optional<TypeID> interfaceID = pattern->getRootInterfaceID();
    if (traitID || interfaceID) {
      bool isTrait = traitID.has_value();
      TypeID id = isTrait ? *traitID : *interfaceID;
      bool bounded = pattern->hasBoundedRewriteRecursion();
      OpenPatternGroup *match = nullptr;
      for (OpenPatternGroup &group : openGroups) {
        if (group.isTrait == isTrait && group.id == id &&
            group.benefit == benefit && group.hasBoundedRecursion == bounded) {
          match = &group;
          break;
        }
      }
      if (match) {
        if (!match->group) {
          std::unique_ptr<GroupedRootRewritePattern> wrapper =
              isTrait ? GroupedRootRewritePattern::createForTrait(
                            id, benefit, pattern->getContext(), bounded)
                      : GroupedRootRewritePattern::createForInterface(
                            id, benefit, pattern->getContext(), bounded);
          wrapper->addPattern(std::move(grouped[match->firstIndex]));
          match->group = wrapper.get();
          grouped[match->firstIndex] = std::move(wrapper);
        }
        match->group->addPattern(std::move(pattern));
        continue;
      }

      // Close open groups at this benefit because a distinct trait or interface
      // can match the same operation.
      closeOpenGroupsAtBenefit(openGroups, benefit);
      openGroups.push_back(OpenPatternGroup{isTrait, id, benefit, bounded,
                                            grouped.size(), nullptr});
      grouped.push_back(std::move(pattern));
      continue;
    }

    // Match-any pattern: close open groups at the same benefit.
    closeOpenGroupsAtBenefit(openGroups, benefit);
    grouped.push_back(std::move(pattern));
  }

  nativePatterns = std::move(grouped);
}
} // namespace

DiagnosedSilenceableFailure ApplyEnzymeHLOPatternsOp::applyToOne(
    TransformRewriter &rewriter, Operation *target,
    ApplyToEachResultList &results, TransformState &state) {
  if (target->isAncestor(getOperation())) {
    DiagnosedDefiniteFailure diag =
        emitDefiniteFailure()
        << "cannot apply transform to itself (or one of its ancestors)";
    diag.attachNote(target->getLoc()) << "target payload op";
    return diag;
  }

  enzyme::BlockOpOrder blockOrder;
  MLIRContext *ctx = target->getContext();
  RewritePatternSet patterns(ctx);
  if (!getRegion().empty()) {
    for (Operation &op : getRegion().front()) {
      if (auto blockOrderDesc =
              dyn_cast<BlockOrderPatternDescriptorOpInterface>(&op)) {
        blockOrderDesc.populatePatternsWithBlockOrder(patterns, &blockOrder);
      } else {
        cast<PatternDescriptorOpInterface>(&op).populatePatternsWithState(
            patterns, state);
      }
    }
  }

  BlockOpOrderForwardingListener listener(rewriter.getListener(), blockOrder);
  GreedyRewriteConfig config;
  config.setListener(&listener);
  groupTraitAndInterfacePatterns(patterns);
  FrozenRewritePatternSet frozenPatterns(std::move(patterns));

  config.setMaxIterations(getMaxIterations() == -1
                              ? GreedyRewriteConfig::kNoLimit
                              : getMaxIterations());
  config.setMaxNumRewrites(getMaxNumRewrites() == -1
                               ? GreedyRewriteConfig::kNoLimit
                               : getMaxNumRewrites());

  if (target->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
    config.enableCSEBetweenIterations(getApplyCse());
    if (failed(applyPatternsGreedily(target, frozenPatterns, config))) {
      return emitSilenceableFailure(target)
             << "greedy pattern application failed";
    }
    return DiagnosedSilenceableFailure::success();
  }

  static constexpr int64_t kNumMaxIterations = 50;
  int64_t iteration = 0;
  bool cseChanged = false;
  do {
    SmallVector<Operation *> ops;
    target->walk([&](Operation *nestedOp) {
      if (target != nestedOp)
        ops.push_back(nestedOp);
    });

    if (failed(applyOpPatternsGreedily(ops, frozenPatterns, config))) {
      return emitSilenceableFailure(target)
             << "greedy pattern application failed";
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

  if (iteration == kNumMaxIterations)
    return emitDefiniteFailure() << "fixpoint iteration did not converge";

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
