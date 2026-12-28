#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "mhlo/IR/hlo_ops.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/JITCallOpBuilder.h"
#include "src/enzyme_ad/jax/Passes/LinalgUtils.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <numeric>

#define DEBUG_TYPE "lower-enzymexla-lapack"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERENZYMEXLALAPACKPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

struct GeqrfOpLowering : public OpRewritePattern<enzymexla::GeqrfOp> {
  std::string backend;
  int64_t blasIntWidth;

  GeqrfOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GeqrfOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);
    else
      return rewriter.notifyMatchFailure(op, "Unknown backend: \"" + backend +
                                                 "\"");
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GeqrfOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputElementType = inputType.getElementType();
    if (!inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = inputType.getShape().drop_back(2);
    int64_t mSize = inputType.getShape().take_back(2)[0];
    int64_t nSize = inputType.getShape().back();
    if (cast<RankedTensorType>(op.getInfo().getType()).getShape() != batchShape)
      return rewriter.notifyMatchFailure(
          op, "`info` must have one element per matrix");

    std::string fn = "geqrf_";
    if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
      fn = *prefix + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    SmallVector<int64_t> tauShape(batchShape);
    tauShape.push_back(std::min(mSize, nSize));

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapacke_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.constant(blasIntType, mSize);
    JITOperand n = jit.constant(blasIntType, nSize);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.constant(blasIntType, mSize);
    JITOperand tau =
        jit.out(RankedTensorType::get(tauShape, inputElementType), 0);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `101` for row-major, `102` for col-major
      Value result = body.call("enzymexla_lapacke_" + fn,
                               {body.imm(blasIntType, 102), body.load(m),
                                body.load(n), a, body.load(lda), tau},
                               blasIntType);
      LLVM::StoreOp::create(body, op.getLoc(), result, body.arg(info));
    });

    SmallVector<Value> results = jit.create();
    // `info` comes back as a LAPACK int, which can differ from the op's type
    results.back() = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results.back());
    rewriter.replaceOp(op, results);

    return success();
  }

  LogicalResult matchAndRewriteGPU(enzymexla::GeqrfOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand();
    auto type_input = cast<RankedTensorType>(input.getType());
    auto rank_input = type_input.getRank();

    auto type_info = cast<RankedTensorType>(op.getInfo().getType());
    if (!type_info.hasStaticShape())
      return rewriter.notifyMatchFailure(op,
                                         "dynamic batch shapes not supported");

    auto type_tau = cast<RankedTensorType>(op.getResult(1).getType());
    auto rank_tau = type_tau.getRank();

    // emit `stablehlo.custom_call` to `@(cu|hip)solver_geqrf_ffi` from jaxlib
    SmallVector<Attribute> aliases = {
        stablehlo::OutputOperandAliasAttr::get(ctx, {0}, 0, {})};
    SmallVector<int64_t> ranks_operands = {rank_input};
    SmallVector<int64_t> ranks_results = {rank_input, rank_tau};
    SmallVector<bool> isColMajorArrOperands = {true};
    SmallVector<bool> isColMajorArrOutputs = {true, true};

    StringRef targetName =
        backend == "cuda" ? "cusolver_geqrf_ffi" : "hipsolver_geqrf_ffi";
    auto cusolver_call_op = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange{type_input, type_tau},
        ValueRange{input}, rewriter.getStringAttr(targetName),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, ranks_operands, isColMajorArrOperands,
                      rank_input),
        /*result_layouts*/
        getSHLOLayout(rewriter, ranks_results, isColMajorArrOutputs,
                      rank_input),
        /*output_operand_aliases*/ rewriter.getArrayAttr(aliases),
        /*result_tilings*/ nullptr);

    rewriter.replaceAllUsesWith(op.getResult(0), cusolver_call_op.getResult(0));
    rewriter.replaceAllUsesWith(op.getResult(1), cusolver_call_op.getResult(1));

    // Netlib's LAPACK returns `info`, but cuSOLVER doesn't
    // TODO what does JAX do?
    auto info_op = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), type_info,
        cast<ElementsAttr>(makeAttr(type_info, 0)));
    rewriter.replaceAllUsesWith(op.getResult(2), info_op.getResult());

    rewriter.eraseOp(op);

    return success();
  }

  LogicalResult matchAndRewriteTPU(enzymexla::GeqrfOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand();
    auto type_input = cast<RankedTensorType>(input.getType());

    auto type_info = cast<RankedTensorType>(op.getInfo().getType());
    if (!type_info.hasStaticShape())
      return rewriter.notifyMatchFailure(op,
                                         "dynamic batch shapes not supported");

    // emit `stablehlo.custom_call` to `@Qr` kernel from XLA
    auto type_tau = cast<RankedTensorType>(op.getResult(1).getType());

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange{type_input, type_tau},
        ValueRange{input}, rewriter.getStringAttr("Qr"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    rewriter.replaceAllUsesWith(op.getResult(0), customCall.getResult(0));
    rewriter.replaceAllUsesWith(op.getResult(1), customCall.getResult(1));

    // Netlib's LAPACK returns `info`, but TPU kernel doesn't
    auto info_op = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), type_info,
        cast<ElementsAttr>(makeAttr(type_info, 0)));
    rewriter.replaceAllUsesWith(op.getResult(2), info_op.getResult());

    return success();
  }
};

// NOTE CUDA (cuSOLVER) and TPU (XLA) do not have specific implementations :(
// but could work if we lower directly to StableHLO
struct GeqrtOpLowering : public OpRewritePattern<enzymexla::GeqrtOp> {
  std::string backend;
  int64_t blasIntWidth;

  GeqrtOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GeqrtOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    // else if (backend == "cuda")
    //   return matchAndRewriteCUDA(op, rewriter);
    // else if (backend == "tpu")
    //   return matchAndRewriteTPU(op, rewriter);
    else
      return rewriter.notifyMatchFailure(op, "Unknown backend: \"" + backend +
                                                 "\"");
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GeqrtOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputElementType = inputType.getElementType();
    if (!inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = inputType.getShape().drop_back(2);
    int64_t mSize = inputType.getShape().take_back(2)[0];
    int64_t nSize = inputType.getShape().back();
    if (cast<RankedTensorType>(op.getInfo().getType()).getShape() != batchShape)
      return rewriter.notifyMatchFailure(
          op, "`info` must have one element per matrix");

    std::string fn = "geqrt_";
    if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
      fn = *prefix + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    // default block size is min(m, n)
    int64_t minMN = std::min(mSize, nSize);
    int64_t blockSize = op.getBlocksize().value_or(minMN);
    assert(minMN >= blockSize &&
           "Block size must be less than or equal to min(m, n)");
    assert((!op.getBlocksize() || blockSize >= 1) &&
           "Block size must be greater than or equal to 1");

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    SmallVector<int64_t> tShape(batchShape);
    tShape.append({blockSize, minMN});

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapacke_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.constant(blasIntType, mSize);
    JITOperand n = jit.constant(blasIntType, nSize);
    JITOperand nb = jit.constant(blasIntType, blockSize);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.constant(blasIntType, mSize);
    JITOperand t =
        jit.out(RankedTensorType::get(tShape, inputElementType), 0, ColMajor);
    JITOperand ldt = jit.constant(blasIntType, blockSize);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `101` for row-major, `102` for col-major
      Value result =
          body.call("enzymexla_lapacke_" + fn,
                    {body.imm(blasIntType, 102), body.load(m), body.load(n),
                     body.load(nb), a, body.load(lda), t, body.load(ldt)},
                    blasIntType);
      LLVM::StoreOp::create(body, op.getLoc(), result, body.arg(info));
    });

    SmallVector<Value> results = jit.create();
    // `info` comes back as a LAPACK int, which can differ from the op's type
    results.back() = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results.back());
    rewriter.replaceOp(op, results);

    return success();
  }
};

struct OrgqrOpLowering : public OpRewritePattern<enzymexla::OrgqrOp> {
  std::string backend;
  int64_t blasIntWidth;

  OrgqrOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::OrgqrOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);
    else
      return rewriter.notifyMatchFailure(op, "Unknown backend: \"" + backend +
                                                 "\"");
  }

  LogicalResult matchAndRewriteCPU(enzymexla::OrgqrOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputElementType = inputType.getElementType();
    if (!inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = inputType.getShape().drop_back(2);
    int64_t mSize = inputType.getShape().take_back(2)[0];
    int64_t nSize = inputType.getShape().back();
    auto tauShape = cast<RankedTensorType>(op.getTau().getType()).getShape();
    if (tauShape.drop_back() != batchShape || tauShape.back() < 0)
      return rewriter.notifyMatchFailure(
          op,
          "`tau` must be static and have the batch dimensions of the input");

    std::string fn = "gqr_";
    if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
      if (prefix == "s" || prefix == "d")
        fn = *prefix + "or" + fn;
      else
        fn = *prefix + "un" + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapacke_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.constant(blasIntType, mSize);
    JITOperand n = jit.constant(blasIntType, nSize);
    // one elementary reflector per entry of `tau`
    JITOperand k = jit.constant(blasIntType, tauShape.back());
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.constant(blasIntType, mSize);
    JITOperand tau = jit.in(op.getTau());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `101` for row-major, `102` for col-major
      body.call("enzymexla_lapacke_" + fn,
                {body.imm(blasIntType, 102), body.load(m), body.load(n),
                 body.load(k), a, body.load(lda), tau},
                blasIntType);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }

  LogicalResult matchAndRewriteGPU(enzymexla::OrgqrOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand(0);
    auto type_input = cast<RankedTensorType>(input.getType());
    auto rank_input = type_input.getRank();

    auto tau = op.getOperand(1);
    auto type_tau = cast<RankedTensorType>(tau.getType());
    auto rank_tau = type_tau.getRank();

    // emit `stablehlo.custom_call` to `@(cu|hip)solver_orgqr_ffi` from jaxlib
    SmallVector<Attribute> aliases = {
        stablehlo::OutputOperandAliasAttr::get(ctx, {}, 0, {})};
    SmallVector<int64_t> ranks_operands = {rank_input, rank_tau};
    SmallVector<int64_t> ranks_results = {rank_input};
    SmallVector<bool> isColMajorArrOperands = {true, true};
    SmallVector<bool> isColMajorArrOutputs = {true};

    StringRef targetName =
        backend == "cuda" ? "cusolver_orgqr_ffi" : "hipsolver_orgqr_ffi";
    auto cusolver_call_op = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange{type_input}, ValueRange{input, tau},
        rewriter.getStringAttr(targetName),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, ranks_operands, isColMajorArrOperands,
                      rank_input),
        /*result_layouts*/
        getSHLOLayout(rewriter, ranks_results, isColMajorArrOutputs,
                      rank_input),
        /*output_operand_aliases*/ rewriter.getArrayAttr(aliases),
        /*result_tilings*/ nullptr);

    rewriter.replaceAllUsesWith(op.getResult(), cusolver_call_op.getResult(0));
    rewriter.eraseOp(op);

    return success();
  }

  LogicalResult matchAndRewriteTPU(enzymexla::OrgqrOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand(0);
    auto type_input = cast<RankedTensorType>(input.getType());
    auto tau = op.getOperand(1);

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange{type_input}, ValueRange{input, tau},
        rewriter.getStringAttr("ProductOfElementaryHouseholderReflectors"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    rewriter.replaceAllUsesWith(op.getResult(), customCall.getResult(0));

    return success();
  }
};

struct OrmqrOpLowering : public OpRewritePattern<enzymexla::OrmqrOp> {
  std::string backend;
  int64_t blasIntWidth;

  OrmqrOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::OrmqrOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    // else if (backend == "cuda")
    //   return matchAndRewriteCUDA(op, rewriter);
    // else if (backend == "tpu")
    //   return matchAndRewriteTPU(op, rewriter);
    else
      return rewriter.notifyMatchFailure(op, "Unknown backend: \"" + backend +
                                                 "\"");
  }

  LogicalResult matchAndRewriteCPU(enzymexla::OrmqrOp op,
                                   PatternRewriter &rewriter) const {
    auto A = op.getOperand(0);
    auto A_type = cast<RankedTensorType>(A.getType());
    auto A_shape = A_type.getShape().take_back(2);
    auto A_eltype = A_type.getElementType();

    auto tau = op.getOperand(1);
    auto tau_type = cast<RankedTensorType>(tau.getType());
    auto tau_shape = tau_type.getShape().take_back();
    auto tau_eltype = tau_type.getElementType();

    auto C = op.getOperand(2);
    auto C_type = cast<RankedTensorType>(C.getType());
    auto C_shape = C_type.getShape().take_back(2);
    auto C_eltype = C_type.getElementType();

    auto output = op.getResult();
    auto output_type = cast<RankedTensorType>(output.getType());

    if (!A_type.hasStaticShape() || !tau_type.hasStaticShape() ||
        !C_type.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = C_type.getShape().drop_back(2);
    if (A_type.getShape().drop_back(2) != batchShape ||
        tau_type.getShape().drop_back() != batchShape)
      return rewriter.notifyMatchFailure(
          op, "all operands must have the same batch dimensions");

    auto side_value = op.getSide() == enzymexla::LapackSide::left ? 'L' : 'R';
    char trans_value = 'N';
    switch (op.getTranspose()) {
    case enzymexla::LapackTranspose::none:
      trans_value = 'N';
      break;
    case enzymexla::LapackTranspose::transpose:
      trans_value = 'T';
      break;
    case enzymexla::LapackTranspose::adjoint:
      trans_value = 'C';
      break;
    }

    (void)output_type;
    assert(output_type == C_type && "`enzymexla.lapack.ormqr` requires `C` "
                                    "and `output` to have the same shape");
    (void)A_eltype;
    (void)C_eltype;
    (void)tau_eltype;
    assert(A_eltype == C_eltype && A_eltype == tau_eltype &&
           "`enzymexla.lapack.ormqr` requires the same element type for all "
           "operands");

    auto mA = A_shape[0];
    auto mC = C_shape[0];
    auto nC = C_shape[1];
    auto k_value = tau_shape[0];

    (void)A_shape;
    assert(A_shape[0] >= A_shape[1] &&
           "`lapack.ormqr` with wide QR not yet supported. use "
           "`stablehlo.dynamic_update_slice` first");
    assert(A_shape[1] == k_value &&
           "second dimension of A and dimension of tau must match");

    (void)mA;
    if (side_value == 'L') {
      assert(mC == mA && "for a left-sided multiplication, the first dimension "
                         "of C, must equal the first dimension of A");
      assert(mC >= k_value && "invalid number of reflectors: k should be <= m");
    } else { // side_value == 'R'
      assert(nC == mA && "for a right-sided multiplication, the second "
                         "dimension of C, must equal the first dimension of A");
      assert(nC >= k_value && "invalid number of reflectors: k should be <= n");
    }

    std::string fn = "mqr_";
    if (auto prefix = lapackPrecisionPrefix(A_eltype)) {
      if (prefix == "s" || prefix == "d")
        fn = *prefix + "or" + fn;
      else
        fn = *prefix + "un" + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << A_eltype;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto charType = rewriter.getIntegerType(8);

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapacke_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand side = jit.constant(charType, side_value);
    JITOperand trans = jit.constant(charType, trans_value);
    JITOperand m = jit.constant(blasIntType, mC);
    JITOperand n = jit.constant(blasIntType, nC);
    JITOperand k = jit.constant(blasIntType, k_value);
    JITOperand a = jit.in(A, ColMajor);
    JITOperand lda = jit.constant(blasIntType, A_shape[0]);
    JITOperand reflectors = jit.in(tau);
    JITOperand c = jit.inout(C, ColMajor);
    JITOperand ldc = jit.constant(blasIntType, C_shape[0]);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `101` for row-major, `102` for col-major
      body.call("enzymexla_lapacke_" + fn,
                {body.imm(blasIntType, 102), body.load(side), body.load(trans),
                 body.load(m), body.load(n), body.load(k), a, body.load(lda),
                 reflectors, c, body.load(ldc)},
                blasIntType);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct GemqrtOpLowering : public OpRewritePattern<enzymexla::GemqrtOp> {
  std::string backend;
  int64_t blasIntWidth;

  GemqrtOpLowering(std::string backend, int64_t blasIntWidth,
                   MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GemqrtOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    // else if (backend == "cuda")
    //   return matchAndRewriteCUDA(op, rewriter);
    // else if (backend == "tpu")
    //   return matchAndRewriteTPU(op, rewriter);
    else
      return rewriter.notifyMatchFailure(op, "Unknown backend: \"" + backend +
                                                 "\"");
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GemqrtOp op,
                                   PatternRewriter &rewriter) const {
    auto V = op.getOperand(0);
    auto V_type = cast<RankedTensorType>(V.getType());
    auto V_shape = V_type.getShape().take_back(2);
    auto V_eltype = V_type.getElementType();

    auto T = op.getOperand(1);
    auto T_type = cast<RankedTensorType>(T.getType());
    auto T_shape = T_type.getShape().take_back(2);
    auto T_eltype = T_type.getElementType();

    auto C = op.getOperand(2);
    auto C_type = cast<RankedTensorType>(C.getType());
    auto C_shape = C_type.getShape().take_back(2);
    auto C_eltype = C_type.getElementType();

    auto output = op.getResult();
    auto output_type = cast<RankedTensorType>(output.getType());

    if (!V_type.hasStaticShape() || !T_type.hasStaticShape() ||
        !C_type.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = C_type.getShape().drop_back(2);
    if (V_type.getShape().drop_back(2) != batchShape ||
        T_type.getShape().drop_back(2) != batchShape)
      return rewriter.notifyMatchFailure(
          op, "all operands must have the same batch dimensions");

    auto side_value = op.getSide() == enzymexla::LapackSide::left ? 'L' : 'R';
    char trans_value = 'N';
    switch (op.getTranspose()) {
    case enzymexla::LapackTranspose::none:
      trans_value = 'N';
      break;
    case enzymexla::LapackTranspose::transpose:
      trans_value = 'T';
      break;
    case enzymexla::LapackTranspose::adjoint:
      trans_value = 'C';
      break;
    }

    (void)output_type;
    assert(output_type == C_type && "`enzymexla.lapack.gemqrt` requires `C` "
                                    "and `output` to have the same shape");

    (void)V_eltype;
    (void)T_eltype;
    assert(V_eltype == C_eltype && V_eltype == T_eltype &&
           "`enzymexla.lapack.gemqrt` requires the same element type for all "
           "operands");

    auto nb_value = T_shape[0];
    auto k_value = T_shape[1];
    assert(k_value >= nb_value &&
           "Block size must be less than or equal to min(m, n)");
    assert(nb_value >= 1 && "Block size must be greater than or equal to 1");
    assert(V_shape[1] == k_value && "invalid number of reflectors (k) on T");

    auto ldv_value = V_shape[0];
    auto ldt_value = T_shape[0];
    auto ldc_value = C_shape[0];

    assert(ldt_value >= nb_value && "ldt must be >= nb");
    if (side_value == 'L') {
      assert(ldv_value == C_shape[0] &&
             "on left-sided muliplication, the first dimension "
             "of V must equal the first dimension of C");
      assert(C_shape[0] >= k_value &&
             "invalid number of reflectors: k should be <= m");
    } else { // side_value == 'R'
      assert(ldv_value == C_shape[1] &&
             "on right-sided multiplication, the first dimension"
             "of V must equal the second dimension of C");
      assert(C_shape[1] >= k_value &&
             "invalid number of reflectors: k should be <= n");
    }

    std::string fn = "gemqrt_";
    if (auto prefix = lapackPrecisionPrefix(C_eltype)) {
      fn = *prefix + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << C_eltype;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto charType = rewriter.getIntegerType(8);

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapacke_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand side = jit.constant(charType, side_value);
    JITOperand trans = jit.constant(charType, trans_value);
    JITOperand m = jit.constant(blasIntType, C_shape[0]);
    JITOperand n = jit.constant(blasIntType, C_shape[1]);
    JITOperand k = jit.constant(blasIntType, k_value);
    JITOperand nb = jit.constant(blasIntType, nb_value);
    JITOperand v = jit.in(V, ColMajor);
    JITOperand ldv = jit.constant(blasIntType, ldv_value);
    JITOperand t = jit.in(T, ColMajor);
    JITOperand ldt = jit.constant(blasIntType, ldt_value);
    JITOperand c = jit.inout(C, ColMajor);
    JITOperand ldc = jit.constant(blasIntType, ldc_value);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `101` for row-major, `102` for col-major
      body.call("enzymexla_lapacke_" + fn,
                {body.imm(blasIntType, 102), body.load(side), body.load(trans),
                 body.load(m), body.load(n), body.load(k), body.load(nb), v,
                 body.load(ldv), t, body.load(ldt), c, body.load(ldc)},
                blasIntType);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

Value anyNonFiniteValue(PatternRewriter &rewriter, Location loc, Type outType,
                        Value input, int64_t inputRank) {
  auto realFinite = stablehlo::IsFiniteOp::create(
      rewriter, loc, stablehlo::RealOp::create(rewriter, loc, input));
  auto imagFinite = stablehlo::IsFiniteOp::create(
      rewriter, loc, stablehlo::ImagOp::create(rewriter, loc, input));
  auto areFinite =
      stablehlo::AndOp::create(rewriter, loc, realFinite, imagFinite);

  SmallVector<int64_t> reductionDims;
  for (int i = inputRank - 2; i < inputRank; i++)
    reductionDims.push_back(i);

  auto initValType = RankedTensorType::get({}, rewriter.getI1Type());
  auto initVal = stablehlo::ConstantOp::create(
      rewriter, loc, initValType, cast<ElementsAttr>(makeAttr(initValType, 1)));

  auto allFinite = stablehlo::ReduceOp::create(
      rewriter, loc, ValueRange{areFinite.getResult()}, ValueRange{initVal},
      rewriter.getDenseI64ArrayAttr(reductionDims));

  {
    OpBuilder::InsertionGuard guard(rewriter);
    auto &region = allFinite.getBody();
    auto *block = rewriter.createBlock(&region, {}, {initValType, initValType},
                                       {loc, loc});

    rewriter.setInsertionPointToStart(block);
    stablehlo::ReturnOp::create(
        rewriter, loc,
        ValueRange{stablehlo::AndOp::create(rewriter, loc,
                                            block->getArgument(0),
                                            block->getArgument(1))
                       .getResult()});
  }

  // 0 is success, 1 is failure
  return stablehlo::ConvertOp::create(
      rewriter, loc, outType,
      stablehlo::NotOp::create(rewriter, loc, allFinite.getResult(0)));
}

// Computes LAPACK getrf `info` from the factored LU matrix on backends (TPU)
// whose LU kernel does not return `info`: returns the 1-based index of the
// first zero entry on the diagonal of U (min(m, n) entries), or 0 if all
// diagonal entries are nonzero.
static Value firstZeroDiagonalIndex(PatternRewriter &rewriter, Location loc,
                                    RankedTensorType infoType, Value lu) {
  auto luType = cast<RankedTensorType>(lu.getType());
  auto luShape = luType.getShape();
  int64_t rank = luType.getRank();
  int64_t batchRank = rank - 2;
  int64_t diagLen = std::min(luShape[rank - 2], luShape[rank - 1]);

  if (diagLen == 0 || infoType.getNumElements() == 0) {
    return stablehlo::ConstantOp::create(
        rewriter, loc, infoType, cast<ElementsAttr>(makeAttr(infoType, 0)));
  }

  SmallVector<int64_t> batchDims;
  SmallVector<int64_t> diagShape;
  for (int64_t i = 0; i < batchRank; ++i) {
    batchDims.push_back(i);
    diagShape.push_back(luShape[i]);
  }
  diagShape.push_back(diagLen);

  SmallVector<int64_t> gatherIndicesShape(diagShape);
  gatherIndicesShape.push_back(2);
  auto i32Type = rewriter.getI32Type();
  auto gatherIndices = stablehlo::IotaOp::create(
      rewriter, loc, RankedTensorType::get(gatherIndicesShape, i32Type),
      batchRank);

  // Use batching dims rather than offset dims so TPU avoids transposing
  // batched LU tensors and can offload the gather to SparseCore.
  auto gatherDims = stablehlo::GatherDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*offsetDims=*/{},
      /*collapsedSliceDims=*/{rank - 2, rank - 1},
      /*operandBatchingDims=*/batchDims,
      /*startIndicesBatchingDims=*/batchDims,
      /*startIndexMap=*/{rank - 2, rank - 1},
      /*indexVectorDim=*/batchRank + 1);
  auto sliceSizesAttr =
      rewriter.getDenseI64ArrayAttr(SmallVector<int64_t>(rank, 1));
  auto sortedAttr = rewriter.getBoolAttr(batchRank == 0);

  Type scalarElemType = luType.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(scalarElemType))
    scalarElemType = complexType.getElementType();
  auto diagType = RankedTensorType::get(diagShape, scalarElemType);
  auto zeroDiag = stablehlo::ConstantOp::create(
      rewriter, loc, diagType, cast<ElementsAttr>(makeAttr(diagType, 0)));
  auto diagIsZero = [&](Value src) -> Value {
    Value diag =
        stablehlo::GatherOp::create(rewriter, loc, diagType, src, gatherIndices,
                                    gatherDims, sliceSizesAttr, sortedAttr);
    return stablehlo::CompareOp::create(rewriter, loc, diag, zeroDiag,
                                        stablehlo::ComparisonDirection::EQ,
                                        stablehlo::ComparisonType::FLOAT);
  };

  Value isZero;
  if (isa<ComplexType>(luType.getElementType())) {
    // Gather real and imaginary parts separately so EnzymeHLOOpt's
    // SplitComplexGather does not materialize an [..., M, N, 2] concatenate
    // buffer before gathering.
    Value realIsZero = diagIsZero(stablehlo::RealOp::create(rewriter, loc, lu));
    Value imagIsZero = diagIsZero(stablehlo::ImagOp::create(rewriter, loc, lu));
    isZero = stablehlo::AndOp::create(rewriter, loc, realIsZero, imagIsZero);
  } else {
    isZero = diagIsZero(lu);
  }

  // Use UINT32_MAX as the "no zero" sentinel so adding 1 wraps UINT32_MAX to 0
  // while mapping any 0-based index i < min(m, n) <= INT32_MAX to i + 1.
  auto u32Type = rewriter.getIntegerType(32, /*isSigned=*/false);
  auto sentinelVal = llvm::APInt::getAllOnes(32);
  auto diagIdxType = RankedTensorType::get(diagShape, u32Type);
  auto diagIdx =
      stablehlo::IotaOp::create(rewriter, loc, diagIdxType, batchRank);
  auto sentinelDiag = stablehlo::ConstantOp::create(
      rewriter, loc, diagIdxType,
      cast<ElementsAttr>(makeAttr(diagIdxType, sentinelVal)));
  auto candidates =
      stablehlo::SelectOp::create(rewriter, loc, isZero, diagIdx, sentinelDiag);

  auto initType = RankedTensorType::get({}, u32Type);
  auto initVal = stablehlo::ConstantOp::create(
      rewriter, loc, initType,
      cast<ElementsAttr>(makeAttr(initType, sentinelVal)));
  auto minIdx = stablehlo::ReduceOp::create(
      rewriter, loc, ValueRange{candidates}, ValueRange{initVal},
      rewriter.getDenseI64ArrayAttr({batchRank}));
  {
    OpBuilder::InsertionGuard guard(rewriter);
    auto &region = minIdx.getBody();
    auto *block =
        rewriter.createBlock(&region, {}, {initType, initType}, {loc, loc});
    rewriter.setInsertionPointToStart(block);
    auto minOp = stablehlo::MinOp::create(rewriter, loc, block->getArgument(0),
                                          block->getArgument(1));
    stablehlo::ReturnOp::create(rewriter, loc, ValueRange{minOp.getResult()});
  }

  auto infoU32Type = RankedTensorType::get(infoType.getShape(), u32Type);
  auto oneInfo = stablehlo::ConstantOp::create(
      rewriter, loc, infoU32Type,
      cast<ElementsAttr>(makeAttr(infoU32Type, llvm::APInt(32, 1))));
  Value infoU32 =
      stablehlo::AddOp::create(rewriter, loc, minIdx.getResult(0), oneInfo);
  if (infoU32Type == infoType)
    return infoU32;
  return stablehlo::ConvertOp::create(rewriter, loc, infoType, infoU32);
}

struct GetrfOpLowering : public OpRewritePattern<enzymexla::GetrfOp> {
  std::string backend;
  int64_t blasIntWidth;

  GetrfOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GetrfOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter, backend);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

private:
  LogicalResult matchAndRewriteCPU(enzymexla::GetrfOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();

    auto inputType = cast<RankedTensorType>(input.getType());
    auto pivotType = cast<RankedTensorType>(op.getResult(1).getType());
    auto infoType = cast<RankedTensorType>(op.getResult(3).getType());
    if (!inputType.hasStaticShape() || !pivotType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto inputElementType = inputType.getElementType();
    auto numBatchDims = inputType.getRank() - 2;
    auto matrixShape = inputType.getShape().take_back(2);

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto blasPivotType =
        RankedTensorType::get(pivotType.getShape(), blasIntType);

    std::string lapackFn;
    auto prefix = lapackPrecisionPrefix(inputElementType);
    if (prefix) {
      lapackFn = "enzymexla_lapack_" + *prefix + "getrf_";
    } else {
      op->emitOpError() << "Unsupported input element type: "
                        << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported input element type");
    }

    // TODO: Implement batched LU factorizations by directly calling MKL
    // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2024-0/getrf-batch-strided.html.
    JITCallOpBuilder jit(rewriter, op.getLoc(), lapackFn + "wrapper",
                         /*sideEffectFree=*/true,
                         inputType.getShape().drop_back(2));
    JITOperand m = jit.constant(blasIntType, matrixShape[0]);
    JITOperand n = jit.constant(blasIntType, matrixShape[1]);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.constant(blasIntType, matrixShape[0]);
    JITOperand pivot = jit.out(blasPivotType, -1);
    JITOperand info =
        jit.out(RankedTensorType::get(infoType.getShape(), blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      body.call(lapackFn, {m, n, a, lda, pivot, info});
    });

    SmallVector<Value> results = jit.create();
    Value factorizedResult = results[0];
    Value pivotResult = results[1];
    Value infoResult = results[2];

    auto iterType = RankedTensorType::get({}, rewriter.getI32Type());
    auto iter = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), iterType,
        cast<ElementsAttr>(makeAttr(iterType, 0)));
    auto zeroConst = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), iterType,
        cast<ElementsAttr>(makeAttr(iterType, 0)));

    auto pivots0indexed = stablehlo::SubtractOp::create(
        rewriter, op.getLoc(), pivotResult,
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), blasPivotType,
            cast<ElementsAttr>(makeAttr(blasPivotType, 1))));

    // the permutation has one entry per row, which for tall matrices is more
    // than the number of pivots
    auto permutationType = cast<RankedTensorType>(op.getResult(2).getType());
    auto blasPermutationType = RankedTensorType::get(
        permutationType.getShape(), rewriter.getIntegerType(blasIntWidth));

    auto permutation = stablehlo::IotaOp::create(
        rewriter, op.getLoc(), blasPermutationType,
        rewriter.getI64IntegerAttr(blasPermutationType.getRank() - 1));

    auto pivotToPermReturnTypes = {iterType, blasPermutationType};
    auto pivotToPermWhileOp = stablehlo::WhileOp::create(
        rewriter, op.getLoc(), TypeRange{iterType, blasPermutationType},
        ValueRange{iter, permutation});

    {
      OpBuilder::InsertionGuard guard(rewriter);

      Block *block = rewriter.createBlock(&pivotToPermWhileOp.getCond());
      rewriter.setInsertionPointToStart(block);

      for (auto type : pivotToPermReturnTypes)
        block->addArgument(type, pivotToPermWhileOp.getLoc());

      auto pivotShapeConst = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), iterType,
          cast<ElementsAttr>(makeAttr(
              iterType, pivotType.getShape()[pivotType.getRank() - 1])));

      auto comparison = stablehlo::CompareOp::create(
          rewriter, op.getLoc(), block->getArgument(0), pivotShapeConst,
          stablehlo::ComparisonDirection::LT);

      stablehlo::ReturnOp::create(rewriter, op.getLoc(),
                                  ValueRange{comparison.getResult()});
    }

    {
      OpBuilder::InsertionGuard guard(rewriter);

      Block *block = rewriter.createBlock(&pivotToPermWhileOp.getBody());
      rewriter.setInsertionPointToStart(block);

      for (auto type : pivotToPermReturnTypes)
        block->addArgument(type, pivotToPermWhileOp.getLoc());

      auto iterArg = block->getArgument(0);

      auto updatedIter = stablehlo::AddOp::create(
          rewriter, op.getLoc(), iterArg,
          stablehlo::ConstantOp::create(
              rewriter, op.getLoc(), iterType,
              cast<ElementsAttr>(makeAttr(iterType, 1))));

      /*
      for i in range(pivot.shape[-1]):
        j = pivot[..., i]        # dynamic slice
        x = permutation[..., i]  # dynamic slice
        y = permutation[j]       # gather
        permutation[..., i] = y  # dynamic update slice
        permutation[j] = x       # scatter
      */

      SmallVector<Value> indices;
      SmallVector<int64_t> sliceShape, batchDims;
      for (int i = 0; i < numBatchDims; i++) {
        indices.push_back(zeroConst);
        sliceShape.push_back(pivotType.getShape()[i]);
        batchDims.push_back(i);
      }
      indices.push_back(iterArg);
      sliceShape.push_back(1);
      SmallVector<int64_t> gatherSliceSizes(numBatchDims + 1, 1);

      auto pivotJ = stablehlo::DynamicSliceOp::create(
          rewriter, op.getLoc(), pivots0indexed, indices, sliceShape);
      auto permutationX = stablehlo::DynamicSliceOp::create(
          rewriter, op.getLoc(), block->getArgument(1), indices, sliceShape);

      auto gatherDims = stablehlo::GatherDimensionNumbersAttr::get(
          op.getContext(),
          /*offsetDims=*/{numBatchDims},
          /*collapsedSliceDims=*/{},
          /*operandBatchingDims=*/batchDims,
          /*startIndicesBatchingDims=*/batchDims,
          /*startIndexMap=*/{numBatchDims},
          /*indexVectorDim=*/numBatchDims);
      auto permutationY = stablehlo::GatherOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(sliceShape, cast<RankedTensorType>(
                                                block->getArgument(1).getType())
                                                .getElementType()),
          block->getArgument(1), pivotJ.getResult(), gatherDims,
          gatherSliceSizes);

      auto permutationUpdate1 = stablehlo::DynamicUpdateSliceOp::create(
          rewriter, op.getLoc(), block->getArgument(1),
          permutationY->getResult(0), indices);

      auto scatterDims = stablehlo::ScatterDimensionNumbersAttr::get(
          op.getContext(),
          /*updateWindowDims=*/{},
          /*insertedWindowDims=*/{numBatchDims},
          /*inputBatchingDims=*/batchDims,
          /*scatterIndicesBatchingDims=*/batchDims,
          /*scatterDimsToOperandDims=*/{numBatchDims},
          /*indexVectorDim=*/numBatchDims);
      SmallVector<int64_t> scatterShape(sliceShape.begin(),
                                        sliceShape.end() - 1);
      auto permutationUpdate2 = stablehlo::ScatterOp::create(
          rewriter, op.getLoc(),
          TypeRange{permutationUpdate1->getResult(0).getType()},
          ValueRange(permutationUpdate1->getResult(0)), pivotJ,
          ValueRange(stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get(scatterShape,
                                    permutationX.getType().getElementType()),
              permutationX)),
          scatterDims);
      // LAPACK guarantees every pivot lands in [1, m].
      permutationUpdate2->setAttr("enzymexla.inbounds", rewriter.getUnitAttr());

      {
        OpBuilder::InsertionGuard guard(rewriter);
        auto *block =
            rewriter.createBlock(&permutationUpdate2.getUpdateComputation());
        block->addArgument(RankedTensorType::get({}, blasIntType), op.getLoc());
        block->addArgument(RankedTensorType::get({}, blasIntType), op.getLoc());
        rewriter.setInsertionPointToStart(block);

        stablehlo::ReturnOp::create(rewriter, op.getLoc(),
                                    ValueRange{block->getArgument(1)});
      }

      stablehlo::ReturnOp::create(
          rewriter, op.getLoc(),
          ValueRange{updatedIter, permutationUpdate2->getResult(0)});
    }

    auto finalPermutation = stablehlo::AddOp::create(
        rewriter, op.getLoc(), pivotToPermWhileOp.getResult(1),
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), blasPermutationType,
            cast<ElementsAttr>(makeAttr(blasPermutationType, 1))));

    rewriter.replaceAllUsesWith(op.getResult(0), factorizedResult);
    rewriter.replaceAllUsesWith(
        op.getResult(1), stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                      pivotType, pivotResult));
    rewriter.replaceAllUsesWith(
        op.getResult(2),
        stablehlo::ConvertOp::create(rewriter, op.getLoc(), permutationType,
                                     finalPermutation));
    rewriter.replaceAllUsesWith(
        op.getResult(3), stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                      infoType, infoResult));

    return success();
  }

  LogicalResult matchAndRewriteGPU(enzymexla::GetrfOp op,
                                   PatternRewriter &rewriter,
                                   const std::string &backend) const {
    auto input = op.getInput();

    auto inputType = cast<RankedTensorType>(input.getType());
    auto pivotType = cast<RankedTensorType>(op.getResult(1).getType());
    auto infoType = cast<RankedTensorType>(op.getResult(3).getType());

    auto inputRank = inputType.getRank();
    auto pivotRank = pivotType.getRank();
    auto infoRank = infoType.getRank();

    auto pivotCuSolverType =
        RankedTensorType::get(pivotType.getShape(), rewriter.getI32Type());
    auto infoCuSolverType =
        RankedTensorType::get(infoType.getShape(), rewriter.getI32Type());

    auto solverDispatch =
        backend == "cuda" ? "cusolver_getrf_ffi" : "hipsolver_getrf_ffi";

    auto gpusolverGetrfFFI = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(),
        TypeRange{inputType, pivotCuSolverType, infoCuSolverType},
        ValueRange{input}, rewriter.getStringAttr(solverDispatch),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, {inputRank}, SmallVector<bool>{true},
                      inputRank),
        /*result_layouts*/
        getSHLOLayout(rewriter, {inputRank, pivotRank, infoRank},
                      SmallVector<bool>(3, true), inputRank),
        /*output_operand_aliases*/
        rewriter.getArrayAttr({stablehlo::OutputOperandAliasAttr::get(
            op.getContext(), std::vector<int64_t>{0}, 0,
            std::vector<int64_t>{})}),
        /*result_tilings*/ nullptr);

    // unused custom call not getting optimized away. so adding a manual
    // check
    if (!op.getResult(2).getUses().empty()) {
      auto pivotOnes = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), pivotCuSolverType,
          cast<ElementsAttr>(makeAttr(pivotCuSolverType, 1)));

      auto pivots0Indexed = stablehlo::SubtractOp::create(
          rewriter, op.getLoc(), gpusolverGetrfFFI.getResult(1), pivotOnes);

      auto pivotFn = backend == "cuda" ? "cu_lu_pivots_to_permutation"
                                       : "hip_lu_pivots_to_permutation";

      // the permutation has one entry per row, which for tall matrices is
      // more than the number of pivots
      auto permutationType = cast<RankedTensorType>(op.getResult(2).getType());
      auto permutationCuSolverType = RankedTensorType::get(
          permutationType.getShape(), rewriter.getI32Type());

      auto permutation = stablehlo::CustomCallOp::create(
          rewriter, op.getLoc(), TypeRange{permutationCuSolverType},
          ValueRange{pivots0Indexed.getResult()},
          rewriter.getStringAttr(pivotFn),
          /*has_side_effect*/ nullptr,
          /*backend_config*/ nullptr,
          /*api_version*/
          stablehlo::CustomCallApiVersionAttr::get(
              rewriter.getContext(),
              mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
          /*calledcomputations*/ nullptr,
          /*operand_layouts*/
          getSHLOLayout(rewriter, {pivotRank}, SmallVector<bool>{true},
                        inputRank),
          /*result_layouts*/
          getSHLOLayout(rewriter, {pivotRank}, SmallVector<bool>{true},
                        inputRank),
          /*output_operand_aliases*/ nullptr,
          /*result_tilings*/ nullptr);
      auto permutationOnes = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), permutationCuSolverType,
          cast<ElementsAttr>(makeAttr(permutationCuSolverType, 1)));
      auto permutation1Indexed = stablehlo::AddOp::create(
          rewriter, op.getLoc(), permutation.getResult(0), permutationOnes);
      rewriter.replaceAllUsesWith(
          op.getResult(2),
          stablehlo::ConvertOp::create(rewriter, op.getLoc(), permutationType,
                                       permutation1Indexed));
    }

    rewriter.replaceAllUsesWith(op.getResult(0),
                                gpusolverGetrfFFI.getResult(0));
    rewriter.replaceAllUsesWith(
        op.getResult(1),
        stablehlo::ConvertOp::create(rewriter, op.getLoc(), pivotType,
                                     gpusolverGetrfFFI.getResult(1)));
    rewriter.replaceAllUsesWith(
        op.getResult(3),
        stablehlo::ConvertOp::create(rewriter, op.getLoc(), infoType,
                                     gpusolverGetrfFFI.getResult(2)));
    rewriter.eraseOp(op);

    return success();
  }

  LogicalResult matchAndRewriteTPU(enzymexla::GetrfOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();

    auto inputType = cast<RankedTensorType>(input.getType());
    auto pivotType = cast<RankedTensorType>(op.getResult(1).getType());
    auto infoType = cast<RankedTensorType>(op.getResult(3).getType());

    auto inputShape = inputType.getShape();
    auto inputRank = inputType.getRank();

    SmallVector<int64_t> permutationShape(inputShape.begin(),
                                          inputShape.end() - 2);
    permutationShape.push_back(inputShape[inputRank - 2]);
    auto permutationType =
        RankedTensorType::get(permutationShape, rewriter.getI32Type());

    auto pivotTPUType =
        RankedTensorType::get(pivotType.getShape(), rewriter.getI32Type());

    // TPU's LuDecomposition returns (LU, pivots, permutation) without `info`
    // and guards zero pivots against division by zero, so singular matrices
    // produce a zero on the diagonal of U rather than NaN.
    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(),
        TypeRange{inputType, pivotTPUType, permutationType}, ValueRange{input},
        rewriter.getStringAttr("LuDecomposition"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    // LAPACK returns 1-indexed pivots, while XLA returns 0-indexed pivots.
    // We make it consistent with LAPACK by adding 1 to the pivots.
    auto pivotOne = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), pivotType,
        cast<ElementsAttr>(makeAttr(pivotType, 1)));
    auto pivots = stablehlo::ConvertOp::create(rewriter, op.getLoc(), pivotType,
                                               customCall.getResult(1));
    auto pivots1Indexed =
        stablehlo::AddOp::create(rewriter, op.getLoc(), pivotOne, pivots);

    auto permutationOutType = cast<RankedTensorType>(op.getResult(2).getType());
    auto permutationOne = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), permutationOutType,
        cast<ElementsAttr>(makeAttr(permutationOutType, 1)));
    auto permutation = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), permutationOutType, customCall.getResult(2));
    auto permutation1Indexed = stablehlo::AddOp::create(
        rewriter, op.getLoc(), permutationOne, permutation);

    rewriter.replaceAllUsesWith(op.getResult(0), customCall.getResult(0));
    rewriter.replaceAllUsesWith(op.getResult(1), pivots1Indexed);
    rewriter.replaceAllUsesWith(op.getResult(2), permutation1Indexed);
    if (!op.getResult(3).use_empty()) {
      auto info = firstZeroDiagonalIndex(rewriter, op.getLoc(), infoType,
                                         customCall.getResult(0));
      rewriter.replaceAllUsesWith(op.getResult(3), info);
    }
    rewriter.eraseOp(op);

    return success();
  }
};

struct GetriOpLowering : public OpRewritePattern<enzymexla::GetriOp> {
  std::string backend;
  int64_t blasIntWidth;

  GetriOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GetriOp op,
                                PatternRewriter &rewriter) const override {
    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }
};

RankedTensorType getVType(RankedTensorType VtType) {
  auto inputShape = VtType.getShape();
  auto inputRank = VtType.getRank();

  SmallVector<int64_t> VShape(inputShape.begin(), inputShape.end() - 2);
  VShape.push_back(inputShape[inputRank - 1]);
  VShape.push_back(inputShape[inputRank - 2]);

  return RankedTensorType::get(VShape, VtType.getElementType());
}

template <typename OpTy>
LogicalResult lowerSVDAlgorithmCPU(OpTy op, PatternRewriter &rewriter,
                                   int64_t blasIntWidth) {
  enzymexla::SVDAlgorithm algorithm;
  std::string fn;
  if constexpr (std::is_same_v<OpTy, enzymexla::GesvdOp>) {
    algorithm = enzymexla::SVDAlgorithm::QRIteration;
    fn = "gesvd_";
  } else if constexpr (std::is_same_v<OpTy, enzymexla::GesddOp>) {
    algorithm = enzymexla::SVDAlgorithm::DivideAndConquer;
    fn = "gesdd_";
  } else {
    op->emitOpError() << "Unsupported algorithm";
    return failure();
  }

  auto input = op.getInput();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto inputElementType = inputType.getElementType();
  auto UType = cast<RankedTensorType>(op.getResult(0).getType());
  auto SType = cast<RankedTensorType>(op.getResult(1).getType());
  auto VTType = cast<RankedTensorType>(op.getResult(2).getType());
  if (!inputType.hasStaticShape() || !UType.hasStaticShape() ||
      !SType.hasStaticShape() || !VTType.hasStaticShape())
    return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

  if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
    fn = *prefix + fn;
  } else {
    op->emitOpError() << "Unsupported element type: " << inputElementType;
    return rewriter.notifyMatchFailure(op, "unsupported input element type");
  }

  auto realType = inputElementType;
  bool isComplex = false;
  if (auto complexType = dyn_cast<ComplexType>(inputElementType)) {
    isComplex = true;
    realType = complexType.getElementType();
  }

  auto blasIntType = rewriter.getIntegerType(blasIntWidth);
  auto charType = rewriter.getIntegerType(8);
  auto ptrType = LLVM::LLVMPointerType::get(op->getContext());

  auto batchShape = inputType.getShape().drop_back(2);
  int64_t mSize = inputType.getShape().take_back(2)[0];
  int64_t nSize = inputType.getShape().back();
  int64_t minMN = std::min(mSize, nSize);
  int64_t maxMN = std::max(mSize, nSize);

  const bool computeUv = op.getComputeUv();
  const bool isQRIteration = algorithm == enzymexla::SVDAlgorithm::QRIteration;
  char job = computeUv ? (op.getFull() ? 'A' : 'S') : 'N';

  // `U` and `VT` are not referenced if they are not computed
  SmallVector<int64_t> uShape(UType.getShape());
  SmallVector<int64_t> vtShape(VTType.getShape());
  if (!computeUv)
    uShape.back() = vtShape.back() = 0;

  JITCallOpBuilder jit(rewriter, op.getLoc(), "enzymexla_wrapper_lapack_" + fn,
                       /*sideEffectFree=*/true, batchShape);

  // ?gesvd chooses `U` and `VT` separately, ?gesdd has one job for both
  SmallVector<JITOperand> jobs(isQRIteration ? 2 : 1);
  for (JITOperand &jobOperand : jobs)
    jobOperand = jit.constant(charType, job);
  JITOperand m = jit.constant(blasIntType, mSize);
  JITOperand n = jit.constant(blasIntType, nSize);
  // lapack mutates the input buffer
  JITOperand a = jit.inout(input, ColMajor);
  JITOperand lda = jit.constant(blasIntType, mSize);
  JITOperand s = jit.out(SType, 0);
  JITOperand u =
      jit.out(RankedTensorType::get(uShape, inputElementType), 0, ColMajor);
  JITOperand ldu =
      jit.constant(blasIntType, UType.getDimSize(UType.getRank() - 2));
  JITOperand vt =
      jit.out(RankedTensorType::get(vtShape, inputElementType), 0, ColMajor);
  JITOperand ldvt =
      jit.constant(blasIntType, VTType.getDimSize(VTType.getRank() - 2));
  JITOperand info = jit.out(RankedTensorType::get(batchShape, blasIntType), 0);

  // sizes of the workspaces that the wrapper allocates
  JITOperand rworkSize, iworkSize;
  if (isComplex) {
    int64_t size;
    if (isQRIteration)
      size = 5 * minMN;
    else if (!computeUv)
      size = 7 * minMN;
    else
      size = minMN * std::max(5 * minMN + 5, 2 * maxMN + 2 * minMN + 1);
    rworkSize = jit.constant(blasIntType, size);
  }
  if (!isQRIteration)
    iworkSize = jit.constant(blasIntType, 8 * minMN);

  jit.body([&](JITCallOpBodyBuilder &body) {
    Value lwork = body.stackSlot(blasIntType, -1);
    // `work` holds elements of the input type, and a complex element takes two
    // reals
    Value realsPerElement = body.imm(blasIntType, isComplex ? 2 : 1);
    Value rwork, iwork;
    if (isComplex)
      rwork = LLVM::AllocaOp::create(body, op.getLoc(), ptrType, realType,
                                     body.load(rworkSize));
    if (!isQRIteration)
      iwork = LLVM::AllocaOp::create(body, op.getLoc(), ptrType, blasIntType,
                                     body.load(iworkSize));
    // Fortran passes the length of each character argument by value
    Value charLen = body.imm(body.getI64Type(), 1);

    // first call extracts the optimal size for the workspace
    Value query = LLVM::AllocaOp::create(body, op.getLoc(), ptrType, realType,
                                         realsPerElement);
    SmallVector<JITCallArg> args(jobs.begin(), jobs.end());
    args.append({m, n, a, lda, s, u, ldu, vt, ldvt});
    size_t workIndex = args.size();
    args.append({query, lwork});
    // ?gesdd takes rwork between lwork and iwork
    if (rwork)
      args.push_back(rwork);
    if (iwork)
      args.push_back(iwork);
    args.push_back(info);
    args.append(jobs.size(), charLen);
    body.call("enzymexla_lapack_" + fn, args);

    // load and allocate the optimal size for the workspace
    Value optimalSize =
        LLVM::LoadOp::create(body, op.getLoc(), realType, query);
    Value workSize =
        LLVM::FPToSIOp::create(body, op.getLoc(), blasIntType, optimalSize);
    LLVM::StoreOp::create(body, op.getLoc(), workSize, lwork);
    Value workReals =
        LLVM::MulOp::create(body, op.getLoc(), workSize, realsPerElement);
    Value work =
        LLVM::AllocaOp::create(body, op.getLoc(), ptrType, realType, workReals);
    args[workIndex] = work;
    body.call("enzymexla_lapack_" + fn, args);
  });

  SmallVector<Value> results = jit.create({u, s, vt, info});
  if (!computeUv) {
    results[0] = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), UType, cast<ElementsAttr>(makeAttr(UType, 0)));
    results[2] = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), VTType, cast<ElementsAttr>(makeAttr(VTType, 0)));
  }
  // `info` comes back as a LAPACK int, which can differ from the op's type
  results[3] = stablehlo::ConvertOp::create(
      rewriter, op.getLoc(), op.getResult(3).getType(), results[3]);
  rewriter.replaceOp(op, results);

  return success();
}

template <typename OpTy>
LogicalResult lowerSVDAlgorithmGPU(OpTy op, PatternRewriter &rewriter,
                                   DictionaryAttr &options,
                                   bool skipUVAllocation, bool returnsV,
                                   std::string targetName) {
  auto input = op.getOperand();
  auto type_input = cast<RankedTensorType>(input.getType());
  auto rank_input = type_input.getRank();

  auto type_u = cast<RankedTensorType>(op.getResult(0).getType());
  auto rank_u = type_u.getRank();

  auto type_input_element_real = type_input.getElementType();
  if (auto complex_type = dyn_cast<ComplexType>(type_input_element_real)) {
    type_input_element_real = complex_type.getElementType();
  }
  auto type_s = cast<RankedTensorType>(op.getResult(1).getType());
  auto rank_s = type_s.getRank();

  auto type_vt = cast<RankedTensorType>(op.getResult(2).getType());
  auto rank_vt = type_vt.getRank();
  auto type_v = getVType(type_vt);

  auto type_info_out = cast<RankedTensorType>(op.getResult(3).getType());
  auto type_info = RankedTensorType::get(type_info_out.getShape(),
                                         rewriter.getIntegerType(32));
  auto rank_info = type_info.getRank();

  // emit `stablehlo.custom_call` to `@cusolver_geqrf_ffi` kernel from jaxlib
  SmallVector<Attribute> aliases = {};
  SmallVector<int64_t> ranks_operands = {rank_input};
  SmallVector<bool> isColMajorArrOperands = {true};

  SmallVector<int64_t> ranks_results;
  SmallVector<Type> outTypes;
  if (skipUVAllocation) {
    auto empty_type_u = RankedTensorType::get({}, type_u.getElementType());
    auto empty_type_vt = RankedTensorType::get({}, type_vt.getElementType());

    outTypes = {type_input, type_s, empty_type_u, empty_type_vt, type_info};
    ranks_results = {rank_input, rank_s, 0, 0, rank_info};
  } else {
    outTypes = {type_input, type_s, type_u, returnsV ? type_v : type_vt,
                type_info};
    ranks_results = {rank_input, rank_s, rank_u, rank_vt, rank_info};
  }
  SmallVector<bool> isColMajorArrOutputs = {true, true, true, true, true};

  auto gpusolverCallOp = stablehlo::CustomCallOp::create(
      rewriter, op.getLoc(), outTypes, ValueRange{input},
      rewriter.getStringAttr(targetName),
      /*has_side_effect*/ nullptr,
      /*backend_config*/ options,
      /*api_version*/
      stablehlo::CustomCallApiVersionAttr::get(
          rewriter.getContext(),
          mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
      /*calledcomputations*/ nullptr,
      /*operand_layouts*/
      getSHLOLayout(rewriter, ranks_operands, isColMajorArrOperands,
                    rank_input),
      /*result_layouts*/
      getSHLOLayout(rewriter, ranks_results, isColMajorArrOutputs, rank_input),
      /*output_operand_aliases*/ rewriter.getArrayAttr(aliases),
      /*result_tilings*/ nullptr);

  auto info = stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                           op.getResult(3).getType(),
                                           gpusolverCallOp.getResult(4));

  // replace enzymexla.linalg.svd with stablehlo.custom_call
  rewriter.replaceAllUsesWith(op.getResult(1), gpusolverCallOp.getResult(1));

  Value Ures, Vtres;
  if (skipUVAllocation) {
    // return empty tensors for U and Vt
    Ures = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), type_u, cast<ElementsAttr>(makeAttr(type_u, 0)));
    Vtres =
        stablehlo::ConstantOp::create(rewriter, op.getLoc(), type_vt,
                                      cast<ElementsAttr>(makeAttr(type_vt, 0)));
  } else {
    Ures = gpusolverCallOp.getResult(2);
    Vtres = gpusolverCallOp.getResult(3);

    if (returnsV) {
      // gesvdj returns `U` and `V`. We need the adjoint of `V` to match the
      // return convention of `enzymexla.linalg.svd`.
      SmallVector<int64_t> permutation(rank_input);
      std::iota(permutation.begin(), permutation.end() - 2, 0);
      permutation[rank_input - 1] = rank_input - 2;
      permutation[rank_input - 2] = rank_input - 1;
      Vtres = stablehlo::TransposeOp::create(rewriter, op.getLoc(), Vtres,
                                             permutation);
      if (isa<ComplexType>(type_vt.getElementType()))
        Vtres = chlo::ConjOp::create(rewriter, op.getLoc(), Vtres);
    }
  }
  rewriter.replaceAllUsesWith(op.getResult(0), Ures);
  rewriter.replaceAllUsesWith(op.getResult(2), Vtres);

  rewriter.replaceAllUsesWith(op.getResult(3), info.getResult());
  rewriter.eraseOp(op);

  return success();
}

struct GesvdOpLowering : public OpRewritePattern<enzymexla::GesvdOp> {
  std::string backend;
  int64_t blasIntWidth;

  GesvdOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GesvdOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter, backend);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GesvdOp op,
                                   PatternRewriter &rewriter) const {
    return lowerSVDAlgorithmCPU(op, rewriter, blasIntWidth);
  }

  LogicalResult matchAndRewriteGPU(enzymexla::GesvdOp op,
                                   PatternRewriter &rewriter,
                                   const std::string &backend) const {
    auto backend_config = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr("full_matrices", op.getFullAttr()),
        rewriter.getNamedAttr("compute_uv", op.getComputeUvAttr()),
        rewriter.getNamedAttr("transposed", rewriter.getBoolAttr(false)),
    });

    auto solverDispatch =
        backend == "cuda" ? "cusolver_gesvd_ffi" : "hipsolver_gesvd_ffi";

    // gesvd returns `U` and `V^H` directly
    return lowerSVDAlgorithmGPU(op, rewriter, backend_config,
                                !op.getComputeUv(), /*returnsV=*/false,
                                solverDispatch);
  }
};

struct GesddOpLowering : public OpRewritePattern<enzymexla::GesddOp> {
  std::string backend;
  int64_t blasIntWidth;

  GesddOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GesddOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GesddOp op,
                                   PatternRewriter &rewriter) const {
    return lowerSVDAlgorithmCPU(op, rewriter, blasIntWidth);
  }
};

struct GesvjOpLowering : public OpRewritePattern<enzymexla::GesvjOp> {
  std::string backend;
  int64_t blasIntWidth;

  GesvjOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GesvjOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter, backend);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

  LogicalResult matchAndRewriteGPU(enzymexla::GesvjOp op,
                                   PatternRewriter &rewriter,
                                   const std::string &backend) const {
    auto backend_config = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr("full_matrices", op.getFullAttr()),
        rewriter.getNamedAttr("compute_uv", op.getComputeUvAttr()),
    });

    auto solverDispatch =
        backend == "cuda" ? "cusolver_gesvdj_ffi" : "hipsolver_gesvdj_ffi";

    return lowerSVDAlgorithmGPU(
        op, rewriter, backend_config,
        false, // https://github.com/jax-ml/jax/blob/43d14afad3e6bc321309054c512c5ffe1d1bca86/jaxlib/gpu/solver_kernels_ffi.cc#L1117
        /*returnsV=*/true, solverDispatch);
  }

  LogicalResult matchAndRewriteTPU(enzymexla::GesvjOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getOperand();
    auto type_input = cast<RankedTensorType>(input.getType());
    auto rank_input = type_input.getRank();

    // emit `stablehlo.custom_call` to `@SVD` kernel from XLA
    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(),
        TypeRange{op.getResult(0).getType(), op.getResult(1).getType(),
                  getVType(cast<RankedTensorType>(op.getResult(2).getType()))},
        ValueRange{input}, rewriter.getStringAttr("SVD"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ nullptr,
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    rewriter.replaceAllUsesWith(op.getResult(0), customCall.getResult(0));
    rewriter.replaceAllUsesWith(op.getResult(1), customCall.getResult(1));

    // @SVD returns `U` and `V`. We need the adjoint of `V` to match the
    // return convention of `enzymexla.linalg.svd`.
    SmallVector<int64_t> permutation(rank_input);
    std::iota(permutation.begin(), permutation.end() - 2, 0);
    permutation[rank_input - 1] = rank_input - 2;
    permutation[rank_input - 2] = rank_input - 1;
    Value Vt = stablehlo::TransposeOp::create(
        rewriter, op.getLoc(), customCall.getResult(2), permutation);
    if (isa<ComplexType>(type_input.getElementType()))
      Vt = chlo::ConjOp::create(rewriter, op.getLoc(), Vt);
    rewriter.replaceAllUsesWith(op.getResult(2), Vt);

    // Netlib's LAPACK returns `info`, but TPU kernel doesn't
    auto info =
        anyNonFiniteValue(rewriter, op.getLoc(),
                          cast<RankedTensorType>(op.getResult(3).getType()),
                          customCall.getResult(0), type_input.getRank());
    rewriter.replaceAllUsesWith(op.getResult(3), info);

    return success();
  }
};

struct PotrfOpLowering : public OpRewritePattern<enzymexla::PotrfOp> {
  std::string backend;
  int64_t blasIntWidth;

  PotrfOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::PotrfOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

  LogicalResult matchAndRewriteCPU(enzymexla::PotrfOp op,
                                   PatternRewriter &rewriter) const {
    auto input = op.getInput();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputElementType = inputType.getElementType();
    if (!inputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto batchShape = inputType.getShape().drop_back(2);
    int64_t nSize = inputType.getShape().back();
    if (cast<RankedTensorType>(op.getInfo().getType()).getShape() != batchShape)
      return rewriter.notifyMatchFailure(
          op, "`info` must have one element per matrix");

    std::string fn = "potrf_";
    if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
      fn = *prefix + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand uplo = jit.constant(rewriter.getIntegerType(8),
                                   op.getUploAttr().getBlasChar());
    JITOperand n = jit.constant(blasIntType, nSize);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.constant(blasIntType, nSize);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      body.call("enzymexla_lapack_" + fn, {uplo, n, a, lda, info});
    });

    SmallVector<Value> results = jit.create();
    // `info` comes back as a LAPACK int, which can differ from the op's type
    results.back() = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results.back());
    rewriter.replaceOp(op, results);

    return success();
  }
};

struct GtsvOpLowering : public OpRewritePattern<enzymexla::GtsvOp> {
  std::string backend;
  int64_t blasIntWidth;

  GtsvOpLowering(std::string backend, int64_t blasIntWidth,
                 MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GtsvOp op,
                                PatternRewriter &rewriter) const override {
    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter, backend);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

private:
  LogicalResult matchAndRewriteCPU(enzymexla::GtsvOp op,
                                   PatternRewriter &rewriter) const {
    auto bType = cast<RankedTensorType>(op.getB().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    auto elementType = bType.getElementType();
    if (!bType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    std::string lapackFn;
    auto prefix = lapackPrecisionPrefix(elementType);
    if (prefix) {
      lapackFn = "enzymexla_lapack_" + *prefix + "gtsv_";
    } else {
      op->emitOpError() << "Unsupported input element type: " << elementType;
      return rewriter.notifyMatchFailure(op, "unsupported input element type");
    }

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    int64_t mSize = bType.getShape().take_back(2)[0];

    JITCallOpBuilder jit(rewriter, op.getLoc(), lapackFn + "wrapper",
                         /*sideEffectFree=*/true,
                         bType.getShape().drop_back(2));
    JITOperand n = jit.constant(blasIntType, mSize);
    JITOperand nrhs = jit.constant(blasIntType, bType.getShape().back());
    // gtsv overwrites the diagonals with the LU factorization
    JITOperand dl = jit.inout(op.getDl());
    JITOperand d = jit.inout(op.getD());
    JITOperand du = jit.inout(op.getDu());
    JITOperand b = jit.inout(op.getB(), ColMajor);
    JITOperand ldb = jit.constant(blasIntType, std::max<int64_t>(1, mSize));
    JITOperand info =
        jit.out(RankedTensorType::get(infoType.getShape(), blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // LAPACK expects the subdiagonal to have m - 1 elements, starting at
      // A[1, 0]
      LLVMTypeConverter typeConverter(op->getContext());
      Value dlPtr = LLVM::GEPOp::create(
          body, op.getLoc(), LLVM::LLVMPointerType::get(op->getContext()),
          typeConverter.convertType(elementType), body.arg(dl),
          ArrayRef<LLVM::GEPArg>{1});
      body.call(lapackFn, {n, nrhs, dlPtr, d, du, b, ldb, info});
    });

    SmallVector<Value> results = jit.create({b, info});
    results[1] = stablehlo::ConvertOp::create(rewriter, op.getLoc(), infoType,
                                              results[1]);
    rewriter.replaceOp(op, results);
    return success();
  }

  // https://github.com/jax-ml/jax/blob/9b99988ae92f408251459b9a4e8249b7ac58b42d/jax/_src/lax/linalg.py#L2959-L2975
  LogicalResult matchAndRewriteGPU(enzymexla::GtsvOp op,
                                   PatternRewriter &rewriter,
                                   const std::string &backend) const {
    auto bType = cast<RankedTensorType>(op.getB().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    auto bRank = bType.getRank();
    auto diagRank = bRank - 1;
    auto m = bType.getShape()[bRank - 2];

    if (!lapackPrecisionPrefix(bType.getElementType())) {
      op->emitOpError() << "Unsupported input element type: "
                        << bType.getElementType();
      return rewriter.notifyMatchFailure(op, "unsupported input element type");
    }

    Value solution;
    if (m <= 2) {
      // gtsv2 requires m >= 3
      solution = solveWithLoop(rewriter, op);
    } else {
      auto solverDispatch =
          backend == "cuda" ? "cusparse_gtsv2_ffi" : "hipsparse_gtsv2_ffi";

      // batched systems with a single right hand side are dispatched to
      // gtsv2StridedBatch
      auto gtsv2FFI = stablehlo::CustomCallOp::create(
          rewriter, op.getLoc(), TypeRange{bType},
          ValueRange{op.getDl(), op.getD(), op.getDu(), op.getB()},
          rewriter.getStringAttr(solverDispatch),
          /*has_side_effect*/ nullptr,
          /*backend_config*/ nullptr,
          /*api_version*/
          stablehlo::CustomCallApiVersionAttr::get(
              rewriter.getContext(),
              mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
          /*calledcomputations*/ nullptr,
          /*operand_layouts*/
          getSHLOLayout(rewriter, {diagRank, diagRank, diagRank, bRank},
                        SmallVector<bool>(4, true), bRank),
          /*result_layouts*/
          getSHLOLayout(rewriter, {bRank}, SmallVector<bool>{true}, bRank),
          /*output_operand_aliases*/
          rewriter.getArrayAttr({stablehlo::OutputOperandAliasAttr::get(
              op.getContext(), std::vector<int64_t>{}, 3,
              std::vector<int64_t>{})}),
          /*result_tilings*/ nullptr);
      solution = gtsv2FFI.getResult(0);
    }

    // gtsv2 doesn't report failures, so flag systems with non-finite
    // solutions instead
    auto info =
        anyNonFiniteValue(rewriter, op.getLoc(), infoType, solution, bRank);

    rewriter.replaceAllUsesWith(op.getX(), solution);
    rewriter.replaceAllUsesWith(op.getInfo(), info);
    rewriter.eraseOp(op);

    return success();
  }

  LogicalResult matchAndRewriteTPU(enzymexla::GtsvOp op,
                                   PatternRewriter &rewriter) const {
    auto bRank = cast<RankedTensorType>(op.getB().getType()).getRank();
    auto solution = solveWithLoop(rewriter, op);
    // the loop doesn't detect failures, so flag systems with non-finite
    // solutions instead
    auto info = anyNonFiniteValue(rewriter, op.getLoc(), op.getInfo().getType(),
                                  solution, bRank);

    rewriter.replaceAllUsesWith(op.getX(), solution);
    rewriter.replaceAllUsesWith(op.getInfo(), info);
    rewriter.eraseOp(op);

    return success();
  }

  // Thomas algorithm without pivoting, as in
  // https://github.com/jax-ml/jax/blob/9b99988ae92f408251459b9a4e8249b7ac58b42d/jax/_src/lax/linalg.py#L3056-L3074
  Value solveWithLoop(PatternRewriter &rewriter, enzymexla::GtsvOp op) const {
    auto loc = op.getLoc();
    auto bType = cast<RankedTensorType>(op.getB().getType());
    auto bShape = bType.getShape();
    auto bRank = bType.getRank();
    auto rowDim = bRank - 2;
    auto m = bShape[rowDim];

    if (m == 0)
      return op.getB();

    // broadcast the diagonals to the shape of B, so that every operation is
    // performed on all the batches and right hand sides at once
    SmallVector<int64_t> broadcastDims(bRank - 1);
    std::iota(broadcastDims.begin(), broadcastDims.end(), 0);
    auto broadcastDiag = [&](Value diag) -> Value {
      return stablehlo::BroadcastInDimOp::create(
          rewriter, loc, bType, diag,
          rewriter.getDenseI64ArrayAttr(broadcastDims));
    };
    auto dl = broadcastDiag(op.getDl());
    auto d = broadcastDiag(op.getD());
    auto du = broadcastDiag(op.getDu());
    auto b = op.getB();

    auto idxType = RankedTensorType::get({}, rewriter.getI64Type());
    auto idxConst = [&](int64_t val) -> Value {
      return stablehlo::ConstantOp::create(
          rewriter, loc, idxType, cast<ElementsAttr>(makeAttr(idxType, val)));
    };
    auto zero = idxConst(0);
    auto one = idxConst(1);

    SmallVector<int64_t> rowShape(bShape);
    rowShape[rowDim] = 1;
    auto rowIndices = [&](Value i) {
      SmallVector<Value> indices(bRank, zero);
      indices[rowDim] = i;
      return indices;
    };
    auto getRow = [&](Value x, Value i) -> Value {
      return stablehlo::DynamicSliceOp::create(rewriter, loc, x, rowIndices(i),
                                               rowShape);
    };
    auto setRow = [&](Value x, Value row, Value i) -> Value {
      return stablehlo::DynamicUpdateSliceOp::create(rewriter, loc, x, row,
                                                     rowIndices(i));
    };
    auto mul = [&](Value a, Value b) -> Value {
      return stablehlo::MulOp::create(rewriter, loc, a, b);
    };
    auto sub = [&](Value a, Value b) -> Value {
      return stablehlo::SubtractOp::create(rewriter, loc, a, b);
    };
    auto div = [&](Value a, Value b) -> Value {
      return stablehlo::DivOp::create(rewriter, loc, a, b);
    };

    // loops over i in [1, m), with `body` computing the new carried values
    auto createLoop =
        [&](ValueRange init,
            function_ref<SmallVector<Value>(Value, ValueRange)> body) {
          SmallVector<Value> initVals = {one};
          initVals.append(init.begin(), init.end());
          SmallVector<Type> types =
              llvm::to_vector(ValueRange(initVals).getTypes());
          auto whileOp =
              stablehlo::WhileOp::create(rewriter, loc, types, initVals);

          OpBuilder::InsertionGuard guard(rewriter);
          SmallVector<Location> locs(types.size(), loc);

          Block *cond =
              rewriter.createBlock(&whileOp.getCond(), {}, types, locs);
          rewriter.setInsertionPointToStart(cond);
          stablehlo::ReturnOp::create(
              rewriter, loc,
              ValueRange{stablehlo::CompareOp::create(
                  rewriter, loc, cond->getArgument(0), idxConst(m),
                  stablehlo::ComparisonDirection::LT)});

          Block *block =
              rewriter.createBlock(&whileOp.getBody(), {}, types, locs);
          rewriter.setInsertionPointToStart(block);
          auto i = block->getArgument(0);
          SmallVector<Value> results = {
              stablehlo::AddOp::create(rewriter, loc, i, one)};
          results.append(body(i, block->getArguments().drop_front()));
          stablehlo::ReturnOp::create(rewriter, loc, results);
          return whileOp;
        };

    // forward sweep:
    //   cp[0] = du[0] / d[0], dp[0] = b[0] / d[0]
    //   cp[i] = du[i] / (d[i] - dl[i] * cp[i-1])
    //   dp[i] = (b[i] - dl[i] * dp[i-1]) / (d[i] - dl[i] * cp[i-1])
    auto d0 = getRow(d, zero);
    auto cp = setRow(b, div(getRow(du, zero), d0), zero);
    auto dp = setRow(b, div(getRow(b, zero), d0), zero);

    auto forward = createLoop({cp, dp}, [&](Value i, ValueRange carried) {
      auto prev = sub(i, one);
      auto a = getRow(dl, i);
      auto di = getRow(d, i);
      auto cpPrev = getRow(carried[0], prev);
      auto denom = sub(di, mul(a, cpPrev));
      auto cpi = div(getRow(du, i), denom);
      auto bi = getRow(b, i);
      auto dpPrev = getRow(carried[1], prev);
      auto dpi = div(sub(bi, mul(a, dpPrev)), denom);
      auto cpNew = setRow(carried[0], cpi, i);
      auto dpNew = setRow(carried[1], dpi, i);
      return SmallVector<Value>{cpNew, dpNew};
    });
    cp = forward.getResult(1);
    dp = forward.getResult(2);

    // backward sweep, with j = m - 1 - i:
    //   x[m-1] = dp[m-1]
    //   x[j] = dp[j] - cp[j] * x[j+1]
    auto lastRow = idxConst(m - 1);
    auto backward = createLoop({dp}, [&](Value i, ValueRange carried) {
      auto j = sub(lastRow, i);
      auto next = stablehlo::AddOp::create(rewriter, loc, j, one);
      auto dpj = getRow(dp, j);
      auto cpj = getRow(cp, j);
      auto xNext = getRow(carried[0], next);
      auto xj = sub(dpj, mul(cpj, xNext));
      return SmallVector<Value>{setRow(carried[0], xj, j)};
    });
    return backward.getResult(1);
  }
};

struct LowerEnzymeXLALapackPass
    : public enzyme::impl::LowerEnzymeXLALapackPassBase<
          LowerEnzymeXLALapackPass> {
  using Base::Base;

  void runOnOperation() override {
    auto context = getOperation()->getContext();
    RewritePatternSet patterns(context);

    patterns.add<GeqrfOpLowering, GeqrtOpLowering, OrgqrOpLowering,
                 OrmqrOpLowering, GemqrtOpLowering, GetrfOpLowering,
                 GetriOpLowering, GesvdOpLowering, GesddOpLowering,
                 GesvjOpLowering, PotrfOpLowering, GtsvOpLowering>(
        backend, blasIntWidth, context);

    GreedyRewriteConfig config;
    config.enableFolding();
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }

    // Verify that all illegal ops have been lowered
    auto walkResult = getOperation()->walk([&](Operation *op) {
      if (isa<enzymexla::GeqrfOp, enzymexla::GeqrtOp, enzymexla::OrgqrOp,
              enzymexla::OrmqrOp, enzymexla::GemqrtOp, enzymexla::GetrfOp,
              enzymexla::GetriOp, enzymexla::GesvdOp, enzymexla::GesddOp,
              enzymexla::GesvjOp, enzymexla::PotrfOp, enzymexla::GtsvOp>(op)) {
        op->emitError("Failed to lower enzymexla.lapack operation");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    if (walkResult.wasInterrupted()) {
      signalPassFailure();
    }
  }
};
