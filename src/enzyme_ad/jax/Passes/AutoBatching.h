#pragma once

#include "src/enzyme_ad/jax/CheckedRewrite.h"
#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

// Loading the header causes a bunch of ambiguous errors
// #include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
namespace mlir {
namespace enzyme {
struct WhileLoopInfo;
struct WhileLoopInvariance;
}; // namespace enzyme
}; // namespace mlir

enum class BatchLiftingMode {
  DYNAMIC_SLICE,
  DEFINED_OUTSIDE_WHILE,
  CONSTANT,
  NEEDS_HOISTING_OUTSIDE_WHILE,
  AFFINE_INDEX,
};

template <typename OpTy> struct SliceInfo {
  OpTy sliceOp;
  llvm::SmallVector<int64_t> dimensions;
  bool intermediateReshape;
  std::optional<llvm::SmallVector<int64_t>> explicitReshapeShape;
};

template <typename OpTy> struct BatchOperandConstructionInfo {
  llvm::SmallVector<SliceInfo<OpTy>> slices;
  int32_t sliceOperandIndex;
  bool intermediateReshape;
};

SliceInfo<mlir::stablehlo::SliceOp>
constructSliceInfo(mlir::stablehlo::SliceOp sliceOp);

void ComputeSliceDimension(
    llvm::ArrayRef<SliceInfo<mlir::stablehlo::SliceOp>> slices,
    int64_t *sliceDim);

inline mlir::Operation *CheckElementwise(mlir::Operation *op) {
  if (op && mlir::stablehlo::hasTraitElementwise(op)) {
    return op;
  }
  return nullptr;
}

struct ConcatInsertDimToBatchBase
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::ConcatenateOp, ConcatInsertDimToBatchBase> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::ConcatenateOp,
                                            ConcatInsertDimToBatchBase>;
  using Base::Base;

  ConcatInsertDimToBatchBase(
      std::function<mlir::Operation *(mlir::Operation *)> isValidTargetOp,
      mlir::MLIRContext *ctx, mlir::PatternBenefit benefit = 1)
      : Base(ctx, benefit), isValidTargetOp(isValidTargetOp) {}

  llvm::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::ConcatenateOp concatOp,
                      mlir::PatternRewriter &rewriter) const;

protected:
  std::function<mlir::Operation *(mlir::Operation *)> isValidTargetOp;
};

template <typename OpTy>
struct ConcatInsertDimToBatch : public ConcatInsertDimToBatchBase {
  ConcatInsertDimToBatch(mlir::MLIRContext *ctx,
                         mlir::PatternBenefit benefit = 1)
      : ConcatInsertDimToBatchBase(
            [](mlir::Operation *op) -> mlir::Operation * {
              return llvm::dyn_cast_or_null<OpTy>(op);
            },
            ctx, benefit) {}
};

struct ConcatInsertDimElementwiseToBatch : public ConcatInsertDimToBatchBase {
  ConcatInsertDimElementwiseToBatch(mlir::MLIRContext *ctx,
                                    mlir::PatternBenefit benefit = 1)
      : ConcatInsertDimToBatchBase(CheckElementwise, ctx, benefit) {}
};

// TODO: we can support the general case once our batch op allows batching
//       specific inputs or once we define the reduce op batching to
//       support batched init values
template <typename OpTy>
mlir::Operation *checkValidReduceOpForBatching(mlir::Operation *op) {
  if (auto reduceOp = llvm::dyn_cast_or_null<OpTy>(op)) {
    return llvm::all_of(reduceOp.getInitValues(),
                        [](mlir::Value v) {
                          mlir::SplatElementsAttr attr;
                          return matchPattern(v, m_Constant(&attr));
                        })
               ? reduceOp
               : nullptr;
  }
  return nullptr;
}

template <typename OpTy>
struct ConcatInsertDimToBatchReduceLike : public ConcatInsertDimToBatchBase {
  ConcatInsertDimToBatchReduceLike(mlir::MLIRContext *ctx,
                                   mlir::PatternBenefit benefit = 1)
      : ConcatInsertDimToBatchBase(checkValidReduceOpForBatching<OpTy>, ctx,
                                   benefit) {}
};

struct SliceToBatchBase
    : public mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::SliceOp,
                                                   SliceToBatchBase> {
  using Base = mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::SliceOp,
                                                     SliceToBatchBase>;
  using Base::Base;

  SliceToBatchBase(
      std::function<mlir::Operation *(mlir::Operation *)> isValidTargetOp,
      mlir::MLIRContext *ctx, mlir::PatternBenefit benefit = 1)
      : Base(ctx, benefit), isValidTargetOp(isValidTargetOp) {}

  llvm::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::SliceOp sliceOp,
                      mlir::PatternRewriter &rewriter) const;

protected:
  std::function<mlir::Operation *(mlir::Operation *)> isValidTargetOp;
};

template <typename OpTy> struct SliceToBatch : public SliceToBatchBase {
  SliceToBatch(mlir::MLIRContext *ctx, mlir::PatternBenefit benefit = 1)
      : SliceToBatchBase(
            [](mlir::Operation *op) -> mlir::Operation * {
              return llvm::dyn_cast_or_null<OpTy>(op);
            },
            ctx, benefit) {}
};

template <typename OpTy>
struct SliceToBatchWithReshapeLikeCheck : public SliceToBatchBase {
  SliceToBatchWithReshapeLikeCheck(mlir::MLIRContext *ctx,
                                   mlir::PatternBenefit benefit = 1)
      : SliceToBatchBase(
            [](mlir::Operation *op) -> mlir::Operation * {
              if (!op) {
                return nullptr;
              }
              if (auto reshapeLike = llvm::dyn_cast<OpTy>(op)) {
                if (!mlir::stablehlo::OpIsReshapeLike(reshapeLike)) {
                  return reshapeLike;
                }
              }
              return nullptr;
            },
            ctx, benefit) {}
};

template <typename OpTy>
struct SliceToBatchReduceLike : public SliceToBatchBase {
  SliceToBatchReduceLike(mlir::MLIRContext *ctx,
                         mlir::PatternBenefit benefit = 1)
      : SliceToBatchBase(checkValidReduceOpForBatching<OpTy>, ctx, benefit) {}
};

struct SliceToBatchElementwise : public SliceToBatchBase {
  SliceToBatchElementwise(mlir::MLIRContext *ctx,
                          mlir::PatternBenefit benefit = 1)
      : SliceToBatchBase(CheckElementwise, ctx, benefit) {}
};

bool raiseDynamicSliceToGather(
    mlir::PatternRewriter &rewriter, mlir::stablehlo::WhileOp whileOp,
    llvm::ArrayRef<SliceInfo<mlir::stablehlo::DynamicSliceOp>> slices,
    mlir::stablehlo::DynamicSliceOp dsOp, mlir::enzyme::WhileLoopInfo &info,
    mlir::enzyme::WhileLoopInvariance &invariance);

bool liftOperationByBatching(
    mlir::PatternRewriter &rewriter, mlir::stablehlo::WhileOp whileOp,
    llvm::ArrayRef<SliceInfo<mlir::stablehlo::DynamicSliceOp>> slices,
    mlir::Operation *op, mlir::enzyme::WhileLoopInfo &info,
    mlir::enzyme::WhileLoopInvariance &invariance);

bool liftReduceLikeOperation(
    mlir::PatternRewriter &rewriter, mlir::stablehlo::WhileOp whileOp,
    llvm::ArrayRef<SliceInfo<mlir::stablehlo::DynamicSliceOp>> slices,
    mlir::Operation *op, mlir::enzyme::WhileLoopInfo &info,
    mlir::enzyme::WhileLoopInvariance &invariance);

struct GreedyWhileLoopBatchFission
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::WhileOp, GreedyWhileLoopBatchFission> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::WhileOp,
                                            GreedyWhileLoopBatchFission>;
  using Base::Base;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::WhileOp whileOp,
                      mlir::PatternRewriter &rewriter) const;

private:
  enum class IsValidForBatchingResult {
    VALID,
    OPERAND_NOT_ACCESSIBLE_FROM_PARENT,
    DYNAMIC_START_INDEX,
    NO_INDUCTION_VARIABLE_DETECTED,
  };

  static bool isValidForBatchingResult(IsValidForBatchingResult result) {
    return result == IsValidForBatchingResult::VALID;
  }

  struct ValidBatchingInfo {
    IsValidForBatchingResult result;
    llvm::SmallVector<int64_t> dimensions;
  };

  ValidBatchingInfo
  isDynamicSliceValidForBatching(mlir::stablehlo::DynamicSliceOp sliceOp,
                                 mlir::enzyme::WhileLoopInfo &loopInfo,
                                 mlir::enzyme::WhileLoopInvariance &invariance,
                                 mlir::Block &whileBody,
                                 mlir::stablehlo::WhileOp whileOp) const;
};

struct WhileElementwiseReductionToReduce
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::WhileOp, WhileElementwiseReductionToReduce> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::WhileOp,
                                            WhileElementwiseReductionToReduce>;
  using Base::Base;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::WhileOp whileOp,
                      mlir::PatternRewriter &rewriter) const;
};

/*
Analyzes loop arguments and checks if a

while (%iterarg = %x) {
  dynamic_slice %iterarg %idxs...
  ...
  %iterarg = dynamic_update_slice %iterarg %idxs2...
}

If dynamic_slice only reads indices of %iterarg only before they are updated,
we can transform the code into the following:

while (%iterarg = %x) {
  dynamic_slice %x %idxs...
  ...
  %iterarg = dynamic_update_slice %x %idxs2...
}
*/
struct RemoveLoopCarriedDependenciesFromWhileLoadOperations
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::WhileOp,
          RemoveLoopCarriedDependenciesFromWhileLoadOperations> {
  using Base = mlir::enzyme::CheckedOpRewritePattern<
      mlir::stablehlo::WhileOp,
      RemoveLoopCarriedDependenciesFromWhileLoadOperations>;
  using Base::Base;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::WhileOp whileOp,
                      mlir::PatternRewriter &rewriter) const;
};

struct WhileIsCopySimplify
    : public mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::WhileOp,
                                                   WhileIsCopySimplify> {
  using Base = mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::WhileOp,
                                                     WhileIsCopySimplify>;

  using Base::Base;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::WhileOp whileOp,
                      mlir::PatternRewriter &rewriter) const;

private:
  std::optional<llvm::SmallVector<mlir::Operation *>> extractValidUpdateChain(
      mlir::PatternRewriter &rewriter,
      mlir::stablehlo::DynamicUpdateSliceOp dusOp,
      mlir::stablehlo::WhileOp whileOp,
      const llvm::MapVector<mlir::Value,
                            mlir::enzyme::WhileLoopInfo::AffineIndexInfo>
          &affineIndexInfo,
      mlir::enzyme::WhileLoopInfo &info) const;

  bool extractValidUpdateChainInner(
      mlir::PatternRewriter &rewriter, mlir::Operation *op,
      mlir::stablehlo::WhileOp whileOp,
      llvm::SmallVectorImpl<mlir::Operation *> &updateChain) const;

  template <typename OpTy>
  llvm::SmallVector<int64_t> getInductionVariableDimension(
      OpTy op,
      const llvm::MapVector<mlir::Value,
                            mlir::enzyme::WhileLoopInfo::AffineIndexInfo>
          &affineIndexInfo,
      mlir::stablehlo::WhileOp whileOp,
      mlir::enzyme::WhileLoopInfo &info) const;

  llvm::SmallVector<int64_t> getInductionVariableDimension(
      mlir::OperandRange startIndices,
      const llvm::MapVector<mlir::Value,
                            mlir::enzyme::WhileLoopInfo::AffineIndexInfo>
          &affineIndexInfo,
      mlir::stablehlo::WhileOp whileOp,
      mlir::enzyme::WhileLoopInfo &info) const;
};

// A while loop tagged enzymexla.parallel iterates a raised kernel's parallel
// dimension whose extent was dynamic at raise time (peelDynamicParallelDims);
// once the runtime specializes that extent the loop has a constant trip
// count, its iterations are independent by construction, and the buffers it
// carries are written only through scatters. Such a loop is the batched
// computation of every iteration's indices and updates over an iota of the
// trip count, followed by one scatter per scatter of the body: a few kernels
// instead of a host-driven loop of trip-count iterations. A constant-trip
// loop nested in the body (a raised kernel's loop over quadrature points or
// degrees of freedom) keeps running, over the batched values: the parallel
// loop and it interchange.
struct ParallelWhileToBatchedScatter
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::WhileOp, ParallelWhileToBatchedScatter> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::WhileOp,
                                            ParallelWhileToBatchedScatter>;

  ParallelWhileToBatchedScatter(mlir::MLIRContext *context,
                                mlir::PatternBenefit benefit = 1,
                                int64_t maxNestedWhileBatchSize = 100000,
                                int64_t minParallelChunkSize = 1024)
      : Base(context, benefit),
        maxNestedWhileBatchSize(maxNestedWhileBatchSize),
        minParallelChunkSize(minParallelChunkSize) {}

  // Invariant operands broadcast to the batch are materialized; refuse when
  // that would be large (a table read through dynamic_slice is gathered, not
  // broadcast).
  static constexpr int64_t kMaxBroadcastElements = int64_t(1) << 24;

  int64_t maxNestedWhileBatchSize;
  int64_t minParallelChunkSize;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::WhileOp whileOp,
                      mlir::PatternRewriter &rewriter) const;
};

/// Lowers single-element batched 2D `stablehlo.gather` ops on small per-lane
/// arrays (`numCols <= maxCols`) into static column slices and select chains.
struct SmallBatchedGatherToSelect
    : public mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::GatherOp,
                                                   SmallBatchedGatherToSelect> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::GatherOp,
                                            SmallBatchedGatherToSelect>;

  SmallBatchedGatherToSelect(mlir::MLIRContext *context,
                             mlir::PatternBenefit benefit = 1,
                             int64_t maxCols = 16)
      : Base(context, benefit), maxCols(maxCols) {}

  int64_t maxCols;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::GatherOp gatherOp,
                      mlir::PatternRewriter &rewriter) const;
};

/// Fuses contiguous strided 1D `stablehlo.gather` ops in the same block into a
/// 2D row gather followed by static column slices.
struct FuseContiguousStridedGathers
    : public mlir::enzyme::CheckedOpRewritePattern<
          mlir::stablehlo::GatherOp, FuseContiguousStridedGathers> {
  using Base =
      mlir::enzyme::CheckedOpRewritePattern<mlir::stablehlo::GatherOp,
                                            FuseContiguousStridedGathers>;

  FuseContiguousStridedGathers(mlir::MLIRContext *context,
                               mlir::PatternBenefit benefit = 1,
                               int64_t maxStride = 32,
                               int64_t maxTableBytes = int64_t{1} << 23)
      : Base(context, benefit), maxStride(maxStride),
        maxTableBytes(maxTableBytes) {}

  int64_t maxStride;
  int64_t maxTableBytes;

  mlir::LogicalResult
  matchAndRewriteImpl(mlir::stablehlo::GatherOp gatherOp,
                      mlir::PatternRewriter &rewriter) const;
};

namespace mlir {
namespace enzyme {

struct AutoBatchingPassPipelineOptions {
  bool enableSliceToBatch;
  bool enableConcatInsertDimToBatch;
  std::string whileLoopBatchingMode;
  bool enableWhileElementwiseReductionToReduce;
  bool enableWhileIsCopySimplify;
  bool enableRemoveLoopCarriedDependenciesFromWhileLoadOperations;
  bool enableParallelWhileToBatchedScatter;
  int64_t parallelWhileMaxNestedBatchSize = 100000;
  int64_t parallelWhileMinChunkSize = 1024;
  bool enableGatherFusion = true;
  int64_t maxSmallArrayGatherCols = 16;
  int64_t maxRowGatherStride = 32;
  int64_t maxRowGatherTableBytes = int64_t{1} << 23;
};

void populateAutoBatchingPassPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx,
                                      AutoBatchingPassPipelineOptions options);

} // namespace enzyme
} // namespace mlir
