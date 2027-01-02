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

struct QRFactorizationOpLowering
    : public OpRewritePattern<enzymexla::QRFactorizationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::QRFactorizationOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto rank = inputType.getRank();
    if (rank < 2 || !inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "requires statically shaped input with rank >= 2");

    auto elemType = inputType.getElementType();
    auto batchShape = inputType.getShape().drop_back(2);
    int64_t m = inputType.getDimSize(rank - 2);
    int64_t n = inputType.getDimSize(rank - 1);
    int64_t k = std::min(m, n);
    int64_t innerDim = op.getFull() ? m : k;

    auto makeType = [&](ArrayRef<int64_t> trailing) {
      SmallVector<int64_t> shape(batchShape.begin(), batchShape.end());
      shape.append(trailing.begin(), trailing.end());
      return RankedTensorType::get(shape, elemType);
    };

    auto qType = makeType({m, innerDim});
    auto rType = makeType({innerDim, n});
    auto tauType = makeType({k});
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    if (op.getQ().getType() != qType || op.getR().getType() != rType ||
        infoType.getShape() != batchShape ||
        !isa<IntegerType>(infoType.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "unexpected QR result shapes for mode");

    auto geqrfOp = enzymexla::GeqrfOp::create(
        rewriter, loc, TypeRange{inputType, tauType, infoType}, op.getInput());
    Value packed = geqrfOp.getOutput();
    Value tau = geqrfOp.getTau();
    Value info = geqrfOp.getInfo();

    SmallVector<int64_t> zeros(rank, 0);
    SmallVector<int64_t> strides(rank, 1);

    // orgqr forms Q in-place from a [..., m, innerDim] buffer with k
    // reflectors: pad tall matrices for full QR, or slice wide matrices to
    // [..., m, m].
    Value reflectors;
    if (innerDim > n) {
      auto padElemType = RankedTensorType::get({}, elemType);
      Value padVal = stablehlo::ConstantOp::create(
          rewriter, loc, padElemType,
          cast<ElementsAttr>(makeAttr(padElemType, 0)));
      auto zeroPad = rewriter.getDenseI64ArrayAttr(zeros);
      SmallVector<int64_t> padHigh(zeros);
      padHigh.back() = innerDim - n;
      reflectors = stablehlo::PadOp::create(
          rewriter, loc, packed, padVal, zeroPad,
          rewriter.getDenseI64ArrayAttr(padHigh), zeroPad);
    } else {
      reflectors = stablehlo::SliceOpCreate(rewriter, loc, packed, zeros,
                                            qType.getShape(), strides);
    }
    Value Q = enzymexla::OrgqrOp::create(rewriter, loc, qType, reflectors, tau)
                  .getOutput();

    // geqrf packs Householder reflectors below the diagonal; slice to rType
    // and zero entries with row > col.
    Value R = stablehlo::SliceOpCreate(rewriter, loc, packed, zeros,
                                       rType.getShape(), strides);
    auto idxType =
        RankedTensorType::get(rType.getShape(), rewriter.getI64Type());
    Value rows = stablehlo::IotaOp::create(rewriter, loc, idxType, rank - 2);
    Value cols = stablehlo::IotaOp::create(rewriter, loc, idxType, rank - 1);
    Value isUpper = stablehlo::CompareOp::create(
        rewriter, loc, rows, cols, stablehlo::ComparisonDirection::LE);
    Value zeroR = stablehlo::ConstantOp::create(
        rewriter, loc, rType, cast<ElementsAttr>(makeAttr(rType, 0)));
    R = stablehlo::SelectOp::create(rewriter, loc, isUpper, R, zeroR);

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

struct EigOpLowering : public OpRewritePattern<enzymexla::EigOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::EigOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getHermitian()) {
      rewriter.replaceOpWithNewOp<enzymexla::GeevOp>(
          op, op->getResultTypes(), op.getInput(),
          /*compute_left_eigenvectors=*/true,
          /*compute_right_eigenvectors=*/true);
      return success();
    }

    auto uplo = op.getUplo().value_or(enzymexla::LapackUplo::F);
    SmallVector<Type> resultTypes = {op.getEigenvalues().getType(),
                                     op.getRightEigenvectors().getType(),
                                     op.getInfo().getType()};
    Operation *evdOp;
    if (isa<ComplexType>(op.getInput().getType().getElementType()))
      evdOp = enzymexla::HeevdOp::create(rewriter, op.getLoc(), resultTypes,
                                         op.getInput(), uplo,
                                         /*compute_eigenvectors=*/true);
    else
      evdOp = enzymexla::SyevdOp::create(rewriter, op.getLoc(), resultTypes,
                                         op.getInput(), uplo,
                                         /*compute_eigenvectors=*/true);

    // the left and right eigenvectors of a Hermitian matrix are the same
    rewriter.replaceOp(op,
                       ValueRange{evdOp->getResult(0), evdOp->getResult(1),
                                  evdOp->getResult(1), evdOp->getResult(2)});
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
          enzymexla::SVDFactorizationOp, enzymexla::EigOp,
          enzymexla::TridiagonalSolveOp>(op))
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
                 EigOpLowering, TridiagonalSolveOpLowering>(context);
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
              enzymexla::SVDFactorizationOp, enzymexla::EigOp,
              enzymexla::TridiagonalSolveOp>(op)) {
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
