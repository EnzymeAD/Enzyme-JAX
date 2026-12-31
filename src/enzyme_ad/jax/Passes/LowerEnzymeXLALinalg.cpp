#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Passes/EnzymeBatchPass.h"
#include "mhlo/IR/hlo_ops.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/LinalgUtils.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <limits>

#define DEBUG_TYPE "lower-enzymexla-linalg"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERENZYMEXLALINALGPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzymexla;

struct LUFactorizationOpLowering
    : public OpRewritePattern<enzymexla::LUFactorizationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::LUFactorizationOp op,
                                PatternRewriter &rewriter) const override {
    auto getrfOp = enzymexla::GetrfOp::create(
        rewriter, op.getLoc(), op->getResultTypes(), op.getInput());
    rewriter.replaceOp(op, getrfOp);
    return success();
  }
};

// Slices the last two matrix dims to [0:rows, 0:cols], keeping all batch dims.
static Value sliceMatrixDims(OpBuilder &builder, Location loc, Value input,
                             int64_t rows, int64_t cols) {
  auto shape = cast<RankedTensorType>(input.getType()).getShape();
  auto rank = shape.size();
  SmallVector<int64_t> starts(rank, 0);
  SmallVector<int64_t> limits(shape.begin(), shape.end());
  SmallVector<int64_t> strides(rank, 1);
  limits[rank - 2] = rows;
  limits[rank - 1] = cols;
  return stablehlo::SliceOpCreate(builder, loc, input, starts, limits, strides);
}

static Value makeZeroConstant(OpBuilder &builder, Location loc,
                              RankedTensorType type) {
  ElementsAttr attr = type.getNumElements() == 0
                          ? DenseElementsAttr::get(type, ArrayRef<Attribute>{})
                          : cast<ElementsAttr>(makeAttr(type, 0));
  return stablehlo::ConstantOp::create(builder, loc, type, attr);
}

// Masks entries strictly below the main diagonal (row > col) to zero.
static Value zeroBelowDiagonal(OpBuilder &builder, Location loc, Value input) {
  auto type = cast<RankedTensorType>(input.getType());
  auto rank = type.getRank();
  int64_t maxDim =
      std::max(type.getDimSize(rank - 2), type.getDimSize(rank - 1));
  IntegerType idxElemType = maxDim > std::numeric_limits<int32_t>::max()
                                ? builder.getI64Type()
                                : builder.getI32Type();
  auto idxType = RankedTensorType::get(type.getShape(), idxElemType);

  Value rows = stablehlo::IotaOp::create(builder, loc, idxType, rank - 2);
  Value cols = stablehlo::IotaOp::create(builder, loc, idxType, rank - 1);
  Value isUpper = stablehlo::CompareOp::create(
      builder, loc, rows, cols, stablehlo::ComparisonDirection::LE);
  Value zero = makeZeroConstant(builder, loc, type);
  return stablehlo::SelectOp::create(builder, loc, isUpper, input, zero);
}

struct QRFactorizationOpLowering
    : public OpRewritePattern<enzymexla::QRFactorizationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::QRFactorizationOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    if (inputType.getRank() < 2 || !inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "requires statically shaped input with rank >= 2");

    auto batchShape = inputType.getShape().drop_back(2);
    int64_t m = inputType.getDimSize(inputType.getRank() - 2);
    int64_t n = inputType.getDimSize(inputType.getRank() - 1);
    int64_t k = std::min(m, n);

    SmallVector<int64_t> qShape(batchShape.begin(), batchShape.end());
    qShape.append({m, k});
    SmallVector<int64_t> rShape(batchShape.begin(), batchShape.end());
    rShape.append({k, n});
    auto qType = RankedTensorType::get(qShape, inputType.getElementType());
    auto rType = RankedTensorType::get(rShape, inputType.getElementType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    if (op.getQ().getType() != qType || op.getR().getType() != rType ||
        infoType.getShape() != batchShape ||
        !isa<IntegerType>(infoType.getElementType()))
      return rewriter.notifyMatchFailure(op, "expected thin QR result shapes");

    // Skip LAPACK on empty inputs; Fortran geqrf/orgqr require lda >= max(1,
    // m).
    if (inputType.getNumElements() == 0) {
      Value Q = makeZeroConstant(rewriter, op.getLoc(), qType);
      Value R = makeZeroConstant(rewriter, op.getLoc(), rType);
      Value info = makeZeroConstant(rewriter, op.getLoc(), infoType);
      rewriter.replaceOp(op, ValueRange{Q, R, info});
      return success();
    }

    SmallVector<int64_t> tauShape(batchShape.begin(), batchShape.end());
    tauShape.push_back(k);
    auto tauType = RankedTensorType::get(tauShape, inputType.getElementType());

    auto geqrfOp = enzymexla::GeqrfOp::create(
        rewriter, op.getLoc(), TypeRange{inputType, tauType, infoType},
        op.getInput());
    Value packed = geqrfOp.getOutput();
    Value tau = geqrfOp.getTau();
    Value info = geqrfOp.getInfo();

    // orgqr requires at least as many rows as columns; slice wide matrices to
    // [..., m, k].
    Value reflectors = sliceMatrixDims(rewriter, op.getLoc(), packed, m, k);
    Value Q = enzymexla::OrgqrOp::create(rewriter, op.getLoc(), qType,
                                         reflectors, tau)
                  .getOutput();

    // geqrf packs Householder reflectors below the diagonal; slice to
    // [..., k, n] and zero them.
    Value R = sliceMatrixDims(rewriter, op.getLoc(), packed, k, n);
    R = zeroBelowDiagonal(rewriter, op.getLoc(), R);

    rewriter.replaceOp(op, ValueRange{Q, R, info});
    return success();
  }
};

struct SVDFactorizationOpLowering
    : public OpRewritePattern<enzymexla::SVDFactorizationOp> {
  std::string backend;

  SVDFactorizationOpLowering(std::string backend, MLIRContext *context)
      : OpRewritePattern(context), backend(backend) {}

  LogicalResult matchAndRewrite(enzymexla::SVDFactorizationOp op,
                                PatternRewriter &rewriter) const override {
    SVDAlgorithm algorithm = op.getAlgorithm();
    if (algorithm == SVDAlgorithm::DEFAULT) {
      if (backend == "cpu") {
        algorithm = SVDAlgorithm::DivideAndConquer;
      } else if (backend == "cuda" || backend == "tpu" || backend == "rocm") {
        algorithm = SVDAlgorithm::Jacobi;
      } else {
        op->emitOpError() << "Unsupported backend: " << backend;
        return failure();
      }
    }

    bool computeUv =
        !op.getResult(0).use_empty() || !op.getResult(2).use_empty();

    switch (algorithm) {
    case SVDAlgorithm::QRIteration: {
      auto gesddOp = enzymexla::GesvdOp::create(
          rewriter, op.getLoc(), op->getResultTypes(), op.getInput(),
          /*full=*/op.getFull(), computeUv);
      rewriter.replaceOp(op, gesddOp);
      break;
    }
    case SVDAlgorithm::DivideAndConquer: {
      auto gesvjOp = enzymexla::GesddOp::create(
          rewriter, op.getLoc(), op->getResultTypes(), op.getInput(),
          /*full=*/op.getFull(), computeUv);
      rewriter.replaceOp(op, gesvjOp);
      break;
    }
    case SVDAlgorithm::Jacobi: {
      auto gesvdOp = enzymexla::GesvjOp::create(
          rewriter, op.getLoc(), op->getResultTypes(), op.getInput(),
          /*full=*/op.getFull(), computeUv);
      rewriter.replaceOp(op, gesvdOp);
      break;
    }
    case SVDAlgorithm::DEFAULT:
      llvm_unreachable("Default should have already been handled");
    }

    return success();
  }
};

struct TridiagonalSolveOpLowering
    : public OpRewritePattern<enzymexla::TridiagonalSolveOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::TridiagonalSolveOp op,
                                PatternRewriter &rewriter) const override {
    auto gtsvOp =
        enzymexla::GtsvOp::create(rewriter, op.getLoc(), op->getResultTypes(),
                                  op.getDl(), op.getD(), op.getDu(), op.getB());
    rewriter.replaceOp(op, gtsvOp);
    return success();
  }
};

static WalkResult checkLinalgOp(Operation *op) {
  if (isa<enzymexla::LUFactorizationOp, enzymexla::QRFactorizationOp,
          enzymexla::SVDFactorizationOp, enzymexla::TridiagonalSolveOp>(op))
    return WalkResult::interrupt();
  return WalkResult::advance();
}

struct LowerEnzymeXLALinalgPass
    : public enzyme::impl::LowerEnzymeXLALinalgPassBase<
          LowerEnzymeXLALinalgPass> {
  using Base::Base;

  void runOnOperation() override {
    Operation *op = getOperation();
    if (!op->walk(checkLinalgOp).wasInterrupted()) {
      markAllAnalysesPreserved();
      return;
    }

    auto context = op->getContext();
    RewritePatternSet patterns(context);

    patterns.add<LUFactorizationOpLowering, QRFactorizationOpLowering,
                 TridiagonalSolveOpLowering>(context);
    patterns.add<SVDFactorizationOpLowering>(backend, context);

    GreedyRewriteConfig config;
    config.enableFolding();
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }

    // Verify that all illegal ops have been lowered
    auto walkResult = getOperation()->walk([&](Operation *op) {
      if (isa<enzymexla::LUFactorizationOp, enzymexla::QRFactorizationOp,
              enzymexla::SVDFactorizationOp, enzymexla::TridiagonalSolveOp>(
              op)) {
        op->emitError("Failed to lower enzymexla linalg operation");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    if (walkResult.wasInterrupted()) {
      signalPassFailure();
    }
  }
};
