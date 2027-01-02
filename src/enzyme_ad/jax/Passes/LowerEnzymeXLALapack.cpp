#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Passes/EnzymeBatchPass.h"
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
#include "llvm/ADT/SmallVectorExtras.h"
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

// Emits the `jit_call` created by `createCall` from `operands`, and returns its
// results. If `batchShape` is not empty, the operands have these leading batch
// dimensions: `createCall` is then given operands without them, and the call it
// creates is batched.
static SmallVector<Value> createBatchedJITCall(
    PatternRewriter &rewriter, Operation *op, ArrayRef<int64_t> batchShape,
    ValueRange operands,
    function_ref<enzymexla::JITCallOp(ValueRange)> createCall) {
  if (batchShape.empty())
    return llvm::to_vector_of<Value>(createCall(operands)->getResults());

  auto argTypes = llvm::map_to_vector(operands.getTypes(), [&](Type ty) {
    auto tensorType = cast<RankedTensorType>(ty);
    return Type(RankedTensorType::get(
        tensorType.getShape().drop_front(batchShape.size()),
        tensorType.getElementType()));
  });

  // Batching a `jit_call` looks up its callee, so the call to batch has to be
  // nested in the module. The function holding it is erased afterwards.
  func::FuncOp func;
  enzymexla::JITCallOp call;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(
        op->getParentOfType<ModuleOp>().getBody());
    func = func::FuncOp::create(rewriter, op->getLoc(), "unbatched_jit_call",
                                rewriter.getFunctionType(argTypes, {}));
    rewriter.setInsertionPointToStart(func.addEntryBlock());
    call = createCall(func.getArguments());
  }

  IRMapping mapper;
  mapper.map(func.getArguments(), operands);
  std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
      batchedFunctionCache;
  enzyme::batchutils::batchCloneBlock(rewriter, &func.getBody().front(), mapper,
                                      batchShape, batchedFunctionCache,
                                      /*withoutTerminator=*/true);

  auto results = llvm::map_to_vector(
      call->getResults(), [&](Value result) { return mapper.lookup(result); });
  rewriter.eraseOp(func);
  return results;
}

// Allocates a stack slot holding the integer `value` and returns its address.
static Value allocateStackSlot(JITCallOpBodyBuilder &body, Type type,
                               int64_t value) {
  Value address = LLVM::AllocaOp::create(
      body, LLVM::LLVMPointerType::get(body.getContext()), type,
      body.constant(body.getI64Type(), 1));
  LLVM::StoreOp::create(body, body.constant(type, value), address);
  return address;
}

// Allocates a heap buffer of `numElements` elements of type `elementType`. The
// caller must release it with `free`.
// TODO query optimal size offline and allocate via `@CreateBuffer`
static Value allocateWorkspace(JITCallOpBodyBuilder &body, Type elementType,
                               Value numElements) {
  int64_t elementBits = 0;
  if (auto complexType = dyn_cast<ComplexType>(elementType))
    elementBits = 2 * complexType.getElementType().getIntOrFloatBitWidth();
  else
    elementBits = elementType.getIntOrFloatBitWidth();

  Type sizeType = body.getI64Type();
  if (numElements.getType() != sizeType)
    numElements = LLVM::SExtOp::create(body, sizeType, numElements);
  Value numBytes = LLVM::MulOp::create(
      body, numElements, body.constant(sizeType, elementBits / 8));
  return body.call("malloc", {numBytes},
                   LLVM::LLVMPointerType::get(body.getContext()));
}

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
    Type llvmElementType =
        LLVMTypeConverter(rewriter.getContext()).convertType(inputElementType);
    Type realType = inputElementType;
    if (auto complexType = dyn_cast<ComplexType>(inputElementType))
      realType = complexType.getElementType();
    SmallVector<int64_t> tauShape(batchShape);
    tauShape.push_back(std::min(mSize, nSize));

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, nSize)),
        /*batch=*/false);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand tau =
        jit.out(RankedTensorType::get(tauShape, inputElementType), 0);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // `lwork = -1` makes the routine only write the optimal size to `work[0]`
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), llvmElementType,
          body.constant(body.getI64Type(), 1));
      body.call("enzymexla_lapack_" + fn,
                {m, n, a, lda, tau, optimalSize, lwork, info});

      // the size is the real part if the element type is complex
      Value size = LLVM::FPToSIOp::create(
          body, blasIntType, LLVM::LoadOp::create(body, realType, optimalSize));
      LLVM::StoreOp::create(body, size, lwork);
      Value work = allocateWorkspace(body, inputElementType, size);

      // real call
      body.call("enzymexla_lapack_" + fn,
                {m, n, a, lda, tau, work, lwork, info});
      body.call("free", {work});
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
    auto type_info = cast<RankedTensorType>(op.getInfo().getType());
    if (!type_info.hasStaticShape())
      return rewriter.notifyMatchFailure(op,
                                         "dynamic batch shapes not supported");

    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand();
    auto type_input = cast<RankedTensorType>(input.getType());
    auto rank_input = type_input.getRank();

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
    auto type_info = cast<RankedTensorType>(op.getInfo().getType());
    if (!type_info.hasStaticShape())
      return rewriter.notifyMatchFailure(op,
                                         "dynamic batch shapes not supported");

    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand();
    auto type_input = cast<RankedTensorType>(input.getType());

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
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, nSize)),
        /*batch=*/false);
    JITOperand nb = jit.in(stablehlo::ConstantOp::create(
                               rewriter, op.getLoc(),
                               rewriter.getIntegerAttr(blasIntType, blockSize)),
                           /*batch=*/false);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand t =
        jit.out(RankedTensorType::get(tShape, inputElementType), 0, ColMajor);
    JITOperand ldt =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, blockSize)),
               /*batch=*/false);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);
    JITOperand workSize =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getI64IntegerAttr(blockSize * nSize)),
               /*batch=*/false);

    jit.body([&](JITCallOpBodyBuilder &body) {
      Value numElements =
          LLVM::LoadOp::create(body, body.getI64Type(), body.arg(workSize));
      Value work = allocateWorkspace(body, inputElementType, numElements);
      body.call("enzymexla_lapack_" + fn,
                {m, n, nb, a, lda, t, ldt, work, info});
      body.call("free", {work});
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
    Type llvmElementType =
        LLVMTypeConverter(rewriter.getContext()).convertType(inputElementType);
    Type realType = inputElementType;
    if (auto complexType = dyn_cast<ComplexType>(inputElementType))
      realType = complexType.getElementType();

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand m = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, nSize)),
        /*batch=*/false);
    // one elementary reflector per entry of `tau`
    JITOperand k =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, tauShape.back())),
               /*batch=*/false);
    JITOperand a = jit.inout(input, ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, mSize)),
        /*batch=*/false);
    JITOperand tau = jit.in(op.getTau());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // the op has no result to report `info`
      Value info = allocateStackSlot(body, blasIntType, 0);
      // `lwork = -1` makes the routine only write the optimal size to `work[0]`
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), llvmElementType,
          body.constant(body.getI64Type(), 1));
      body.call("enzymexla_lapack_" + fn,
                {m, n, k, a, lda, tau, optimalSize, lwork, info});

      // the size is the real part if the element type is complex
      Value size = LLVM::FPToSIOp::create(
          body, blasIntType, LLVM::LoadOp::create(body, realType, optimalSize));
      LLVM::StoreOp::create(body, size, lwork);
      Value work = allocateWorkspace(body, inputElementType, size);
      body.call("enzymexla_lapack_" + fn,
                {m, n, k, a, lda, tau, work, lwork, info});
      body.call("free", {work});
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
    Type llvmElementType =
        LLVMTypeConverter(rewriter.getContext()).convertType(C_eltype);
    Type realType = C_eltype;
    if (auto complexType = dyn_cast<ComplexType>(C_eltype))
      realType = complexType.getElementType();
    auto charType = rewriter.getIntegerType(8);

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand side = jit.in(stablehlo::ConstantOp::create(
                                 rewriter, op.getLoc(),
                                 rewriter.getIntegerAttr(charType, side_value)),
                             /*batch=*/false);
    JITOperand trans =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(charType, trans_value)),
               /*batch=*/false);
    JITOperand m = jit.in(
        stablehlo::ConstantOp::create(rewriter, op.getLoc(),
                                      rewriter.getIntegerAttr(blasIntType, mC)),
        /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(rewriter, op.getLoc(),
                                      rewriter.getIntegerAttr(blasIntType, nC)),
        /*batch=*/false);
    JITOperand k = jit.in(stablehlo::ConstantOp::create(
                              rewriter, op.getLoc(),
                              rewriter.getIntegerAttr(blasIntType, k_value)),
                          /*batch=*/false);
    JITOperand a = jit.in(A, ColMajor);
    JITOperand lda =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, A_shape[0])),
               /*batch=*/false);
    JITOperand reflectors = jit.in(tau);
    JITOperand c = jit.inout(C, ColMajor);
    JITOperand ldc =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, C_shape[0])),
               /*batch=*/false);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // the op has no result to report `info`
      Value info = allocateStackSlot(body, blasIntType, 0);
      // Fortran compilers append the length of each character argument
      Value charLen = body.constant(rewriter.getI64Type(), 1);
      // `lwork = -1` makes the routine only write the optimal size to `work[0]`
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), llvmElementType,
          body.constant(body.getI64Type(), 1));
      body.call("enzymexla_lapack_" + fn,
                {side, trans, m, n, k, a, lda, reflectors, c, ldc, optimalSize,
                 lwork, info, charLen, charLen});

      // the size is the real part if the element type is complex
      Value size = LLVM::FPToSIOp::create(
          body, blasIntType, LLVM::LoadOp::create(body, realType, optimalSize));
      LLVM::StoreOp::create(body, size, lwork);
      Value work = allocateWorkspace(body, C_eltype, size);
      body.call("enzymexla_lapack_" + fn,
                {side, trans, m, n, k, a, lda, reflectors, c, ldc, work, lwork,
                 info, charLen, charLen});
      body.call("free", {work});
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
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand side = jit.in(stablehlo::ConstantOp::create(
                                 rewriter, op.getLoc(),
                                 rewriter.getIntegerAttr(charType, side_value)),
                             /*batch=*/false);
    JITOperand trans =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(charType, trans_value)),
               /*batch=*/false);
    JITOperand m = jit.in(stablehlo::ConstantOp::create(
                              rewriter, op.getLoc(),
                              rewriter.getIntegerAttr(blasIntType, C_shape[0])),
                          /*batch=*/false);
    JITOperand n = jit.in(stablehlo::ConstantOp::create(
                              rewriter, op.getLoc(),
                              rewriter.getIntegerAttr(blasIntType, C_shape[1])),
                          /*batch=*/false);
    JITOperand k = jit.in(stablehlo::ConstantOp::create(
                              rewriter, op.getLoc(),
                              rewriter.getIntegerAttr(blasIntType, k_value)),
                          /*batch=*/false);
    JITOperand nb = jit.in(stablehlo::ConstantOp::create(
                               rewriter, op.getLoc(),
                               rewriter.getIntegerAttr(blasIntType, nb_value)),
                           /*batch=*/false);
    JITOperand v = jit.in(V, ColMajor);
    JITOperand ldv =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, ldv_value)),
               /*batch=*/false);
    JITOperand t = jit.in(T, ColMajor);
    JITOperand ldt =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, ldt_value)),
               /*batch=*/false);
    JITOperand c = jit.inout(C, ColMajor);
    JITOperand ldc =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(blasIntType, ldc_value)),
               /*batch=*/false);
    JITOperand workSize = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getI64IntegerAttr(
                nb_value * (side_value == 'L' ? C_shape[1] : C_shape[0]))),
        /*batch=*/false);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // the op has no result to report `info`
      Value info = allocateStackSlot(body, blasIntType, 0);
      // Fortran compilers append the length of each character argument
      Value charLen = body.constant(rewriter.getI64Type(), 1);
      Value numElements =
          LLVM::LoadOp::create(body, body.getI64Type(), body.arg(workSize));
      Value work = allocateWorkspace(body, C_eltype, numElements);
      body.call("enzymexla_lapack_" + fn,
                {side, trans, m, n, k, nb, v, ldv, t, ldt, c, ldc, work, info,
                 charLen, charLen});
      body.call("free", {work});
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

// Returns the size of dimension `dim` of `value` as a scalar of type `intType`,
// which is a constant if the dimension is static.
static Value getDimensionSize(PatternRewriter &rewriter, Location loc,
                              Value value, int64_t dim, Type intType) {
  auto scalarType = RankedTensorType::get({}, intType);
  int64_t size = cast<RankedTensorType>(value.getType()).getDimSize(dim);
  if (!ShapedType::isDynamic(size))
    return stablehlo::ConstantOp::create(
        rewriter, loc, scalarType,
        cast<ElementsAttr>(makeAttr(scalarType, size)));
  return stablehlo::ConvertOp::create(
      rewriter, loc, scalarType,
      stablehlo::GetDimensionSizeOp::create(rewriter, loc, value, dim));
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
  func::FuncOp createWrapperFuncOpCPULapack(
      PatternRewriter &rewriter, const std::string &lapackFn,
      RankedTensorType inputType, RankedTensorType blasPivotType,
      RankedTensorType blasInfoType, Type blasIntType,
      const std::string &fnName, enzymexla::GetrfOp op,
      ArrayAttr operandLayouts, ArrayAttr outputOperandAliases) const {
    auto ctx = op->getContext();

    OpBuilder::InsertionGuard guard(rewriter);
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return nullptr;
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    SmallVector<Type> argTypes = {inputType};
    SmallVector<Type> retTypes = {inputType, blasPivotType, blasInfoType};

    FunctionType calleeType = rewriter.getFunctionType(argTypes, retTypes);
    func::FuncOp func =
        func::FuncOp::create(rewriter, op.getLoc(), fnName, calleeType);
    func.setPrivate();

    auto &entryBlock = *func.addEntryBlock();
    rewriter.setInsertionPointToStart(&entryBlock);

    auto input = entryBlock.getArgument(0);
    auto mSize = getDimensionSize(rewriter, op.getLoc(), input, 0, blasIntType);
    auto nSize = getDimensionSize(rewriter, op.getLoc(), input, 1, blasIntType);
    auto pivot = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), blasPivotType,
        cast<ElementsAttr>(makeAttr(blasPivotType, -1)));
    auto info = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), blasInfoType,
        cast<ElementsAttr>(makeAttr(blasInfoType, -1)));

    auto jitCall = enzymexla::JITCallOp::create(
        rewriter, op.getLoc(),
        TypeRange{inputType, blasPivotType, blasInfoType},
        mlir::FlatSymbolRefAttr::get(ctx, lapackFn),
        ValueRange{mSize, nSize, input, mSize, pivot, info},
        rewriter.getStringAttr(""),
        /*operand_layouts=*/operandLayouts,
        /*arg_attrs=*/nullptr,
        /*res_attrs=*/nullptr,
        /*output_operand_aliases=*/outputOperandAliases,
        /*xla_side_effect_free=*/rewriter.getUnitAttr());

    func::ReturnOp::create(rewriter, op.getLoc(),
                           ValueRange{jitCall.getResult(0),
                                      jitCall.getResult(1),
                                      jitCall.getResult(2)});

    return func;
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GetrfOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();

    auto input = op.getInput();

    auto inputType = cast<RankedTensorType>(input.getType());
    auto pivotType = cast<RankedTensorType>(op.getResult(1).getType());
    auto infoType = cast<RankedTensorType>(op.getResult(3).getType());

    auto inputElementType = inputType.getElementType();
    auto inputShape = inputType.getShape();
    auto inputRank = inputType.getRank();

    auto numBatchDims = inputRank - 2;

    auto unbatchedInputType = RankedTensorType::get(
        SmallVector<int64_t>(inputType.getShape().end() - 2,
                             inputType.getShape().end()),
        inputType.getElementType());
    auto unbatchedPivotType = RankedTensorType::get(
        SmallVector<int64_t>(pivotType.getShape().end() - 1,
                             pivotType.getShape().end()),
        pivotType.getElementType());
    auto unbatchedInfoType =
        RankedTensorType::get({}, infoType.getElementType());

    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto llvmPtrType = LLVM::LLVMPointerType::get(ctx);
    auto llvmVoidType = LLVM::LLVMVoidType::get(ctx);

    std::string lapackFn;
    auto prefix = lapackPrecisionPrefix(inputElementType);
    if (prefix) {
      lapackFn = "enzymexla_lapack_" + *prefix + "getrf_";
    } else {
      op->emitOpError() << "Unsupported input element type: "
                        << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported input element type");
    }
    std::string lapackFnWrapper = lapackFn + "wrapper";

    // declare LAPACK function declarations if not present
    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(lapackFn)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      auto funcType =
          LLVM::LLVMFunctionType::get(llvmVoidType,
                                      {llvmPtrType, llvmPtrType, llvmPtrType,
                                       llvmPtrType, llvmPtrType, llvmPtrType},
                                      false);
      LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), lapackFn, funcType,
                               LLVM::Linkage::External);
    }

    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(lapackFnWrapper)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      auto funcType = LLVM::LLVMFunctionType::get(llvmVoidType,
                                                  {
                                                      llvmPtrType,
                                                      llvmPtrType,
                                                      llvmPtrType,
                                                      llvmPtrType,
                                                      llvmPtrType,
                                                      llvmPtrType,
                                                  },
                                                  false);

      auto funcOp =
          LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), lapackFnWrapper,
                                   funcType, LLVM::Linkage::Private);
      rewriter.setInsertionPointToStart(funcOp.addEntryBlock(rewriter));

      funcOp.setArgAttr(0, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      funcOp.setArgAttr(1, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      // 2 is read + write
      funcOp.setArgAttr(3, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      funcOp.setArgAttr(4, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                        rewriter.getUnitAttr());
      funcOp.setArgAttr(5, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                        rewriter.getUnitAttr());
      for (int i = 0; i < 6; i++) {
        funcOp.setArgAttr(i, LLVM::LLVMDialect::getNoFreeAttrName(),
                          rewriter.getUnitAttr());
      }

      LLVM::CallOp::create(rewriter, op.getLoc(), TypeRange{},
                           SymbolRefAttr::get(ctx, lapackFn),
                           ValueRange{
                               funcOp.getArgument(0),
                               funcOp.getArgument(1),
                               funcOp.getArgument(2),
                               funcOp.getArgument(3),
                               funcOp.getArgument(4),
                               funcOp.getArgument(5),
                           });
      LLVM::ReturnOp::create(rewriter, op.getLoc(), ValueRange{});
    }

    // Call tge LLVM function with enzymexla.jit_call
    SmallVector<Attribute> aliases;
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        ctx, std::vector<int64_t>{0}, 2, std::vector<int64_t>{}));
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        ctx, std::vector<int64_t>{1}, 4, std::vector<int64_t>{}));
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        ctx, std::vector<int64_t>{2}, 5, std::vector<int64_t>{}));

    auto unbatchedBLASPivotType = RankedTensorType::get(
        unbatchedPivotType.getShape(), rewriter.getIntegerType(blasIntWidth));
    auto blasPivotType = RankedTensorType::get(
        pivotType.getShape(), rewriter.getIntegerType(blasIntWidth));
    auto unbatchedBLASInfoType = RankedTensorType::get(
        unbatchedInfoType.getShape(), rewriter.getIntegerType(blasIntWidth));
    auto blasInfoType = RankedTensorType::get(
        infoType.getShape(), rewriter.getIntegerType(blasIntWidth));

    auto operandLayouts =
        getSHLOLayout(rewriter, SmallVector<int64_t, 6>{0, 0, 2, 0, 1, 0},
                      SmallVector<bool, 6>(6, true), 2);

    Value factorizedResult, pivotResult, infoResult;
    static int64_t fnNum = 0;
    std::string wrapperFnName = lapackFn + std::to_string(fnNum++);

    func::FuncOp func = createWrapperFuncOpCPULapack(
        rewriter, lapackFnWrapper, unbatchedInputType, unbatchedBLASPivotType,
        unbatchedBLASInfoType, blasIntType, wrapperFnName, op, operandLayouts,
        rewriter.getArrayAttr(aliases));
    if (!func)
      return rewriter.notifyMatchFailure(op,
                                         "failed to create wrapper function");

    SmallVector<enzyme::BatchOp> batchOps;
    SmallVector<FunctionOpInterface> batchFunctions;

    if (numBatchDims > 0) {
      // TODO: Implement batched LU factorizations by directly calling MKL
      // https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2024-0/getrf-batch-strided.html.
      SmallVector<int64_t> batchShape(inputShape.begin(),
                                      inputShape.begin() + numBatchDims);

      auto batchOp = enzyme::BatchOp::create(
          rewriter, op.getLoc(),
          TypeRange{inputType, blasPivotType, blasInfoType},
          mlir::FlatSymbolRefAttr::get(op.getContext(), wrapperFnName),
          ValueRange{input}, rewriter.getDenseI64ArrayAttr(batchShape));

      factorizedResult = batchOp.getResult(0);
      pivotResult = batchOp.getResult(1);
      infoResult = batchOp.getResult(2);

      batchOps.push_back(batchOp);
      batchFunctions.push_back(cast<FunctionOpInterface>(func.getOperation()));
    } else {
      auto callOp =
          func::CallOp::create(rewriter, op.getLoc(), func, ValueRange{input});

      factorizedResult = callOp.getResult(0);
      pivotResult = callOp.getResult(1);
      infoResult = callOp.getResult(2);
    }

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

    std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
        batchedFunctionCache;
    for (auto [batchOp, func] : llvm::zip(batchOps, batchFunctions)) {
      if (failed(enzyme::batchutils::batchOperation(rewriter, batchOp, func,
                                                    batchedFunctionCache))) {
        return rewriter.notifyMatchFailure(op, "failed to batch operation");
      }
    }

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
    if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter);

    op->emitOpError() << "Unsupported backend: " << backend;
    return failure();
  }

private:
  // The GPU solvers have no `?getri`. With P * A = L * U, the inverse is
  // inv(U) * inv(L) * P, which takes two triangular solves.
  LogicalResult matchAndRewriteGPU(enzymexla::GetriOp op,
                                   PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto type = op.getInput().getType();
    if (!type.hasStaticShape())
      return op.emitOpError() << "requires a static shape to be lowered";

    int64_t rank = type.getRank();
    int64_t pivotRank = rank - 1;
    auto i32Type = rewriter.getI32Type();
    auto pivotType =
        RankedTensorType::get(op.getIpiv().getType().getShape(), i32Type);

    // LAPACK pivots are 1-indexed
    Value pivots =
        stablehlo::ConvertOp::create(rewriter, loc, pivotType, op.getIpiv());
    pivots = stablehlo::SubtractOp::create(
        rewriter, loc, pivots,
        stablehlo::ConstantOp::create(
            rewriter, loc, pivotType,
            cast<ElementsAttr>(makeAttr(pivotType, 1))));

    auto pivotFn = backend == "cuda" ? "cu_lu_pivots_to_permutation"
                                     : "hip_lu_pivots_to_permutation";
    auto permutation = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{pivotType}, ValueRange{pivots},
        rewriter.getStringAttr(pivotFn),
        /*has_side_effect*/ rewriter.getBoolAttr(false),
        /*backend_config*/ nullptr,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, {pivotRank}, SmallVector<bool>{true}, rank),
        /*result_layouts*/
        getSHLOLayout(rewriter, {pivotRank}, SmallVector<bool>{true}, rank),
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    // row i of P selects row `permutation[i]` of A
    auto indexType = RankedTensorType::get(type.getShape(), i32Type);
    Value selectedRows = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, indexType, permutation.getResult(0),
        rewriter.getDenseI64ArrayAttr(
            llvm::to_vector(llvm::seq<int64_t>(0, pivotRank))));
    Value columns =
        stablehlo::IotaOp::create(rewriter, loc, indexType, rank - 1);
    Value inverse = stablehlo::ConvertOp::create(
        rewriter, loc, type,
        stablehlo::CompareOp::create(rewriter, loc, selectedRows, columns,
                                     stablehlo::ComparisonDirection::EQ));

    inverse = stablehlo::TriangularSolveOp::create(
        rewriter, loc, TypeRange{type}, op.getInput(), inverse,
        /*left_side=*/true, /*lower=*/true, /*unit_diagonal=*/true,
        /*transpose_a=*/stablehlo::Transpose::NO_TRANSPOSE);
    inverse = stablehlo::TriangularSolveOp::create(
        rewriter, loc, TypeRange{type}, op.getInput(), inverse,
        /*left_side=*/true, /*lower=*/false, /*unit_diagonal=*/false,
        /*transpose_a=*/stablehlo::Transpose::NO_TRANSPOSE);
    rewriter.replaceOp(op, inverse);
    return success();
  }
};

template <typename OpTy>
func::FuncOp createSVDAlgorithmWrapperFuncOpCPULapack(
    PatternRewriter &rewriter, const std::string &lapackFn,
    RankedTensorType inputType, RankedTensorType UType, RankedTensorType SType,
    RankedTensorType VType, Type infoType, Type blasIntType,
    const std::string &fnName, OpTy op, ArrayAttr operandLayouts,
    ArrayAttr outputOperandAliases) {
  auto ctx = op->getContext();

  OpBuilder::InsertionGuard guard(rewriter);
  auto moduleOp = op->template getParentOfType<ModuleOp>();
  if (!moduleOp)
    return nullptr;

  rewriter.setInsertionPointToStart(moduleOp.getBody());

  SmallVector<Type> argTypes = {inputType};
  SmallVector<Type> retTypes = {UType, SType, VType, infoType};

  FunctionType calleeType = rewriter.getFunctionType(argTypes, retTypes);
  func::FuncOp func =
      func::FuncOp::create(rewriter, op.getLoc(), fnName, calleeType);
  func.setPrivate();

  auto &entryBlock = *func.addEntryBlock();
  rewriter.setInsertionPointToStart(&entryBlock);

  auto input = entryBlock.getArgument(0);
  auto mSize = getDimensionSize(rewriter, op.getLoc(), input, 0, blasIntType);
  auto nSize = getDimensionSize(rewriter, op.getLoc(), input, 1, blasIntType);

  RankedTensorType UTypeJitCall, VTypeJitCall;
  if (op.getComputeUv()) {
    UTypeJitCall = UType;
    VTypeJitCall = VType;
  } else {
    UTypeJitCall =
        RankedTensorType::get({UType.getShape()[0], 0}, UType.getElementType());
    VTypeJitCall =
        RankedTensorType::get({VType.getShape()[0], 0}, VType.getElementType());
  }

  auto U = stablehlo::ConstantOp::create(
      rewriter, op.getLoc(), UTypeJitCall,
      cast<ElementsAttr>(makeAttr(UTypeJitCall, 0)));
  auto S = stablehlo::ConstantOp::create(
      rewriter, op.getLoc(), SType, cast<ElementsAttr>(makeAttr(SType, 0)));
  auto VT = stablehlo::ConstantOp::create(
      rewriter, op.getLoc(), VTypeJitCall,
      cast<ElementsAttr>(makeAttr(VTypeJitCall, 0)));
  auto info =
      stablehlo::ConstantOp::create(rewriter, op.getLoc(), infoType,
                                    cast<ElementsAttr>(makeAttr(infoType, 0)));

  auto ldu = getDimensionSize(rewriter, op.getLoc(), U, 0, blasIntType);
  auto ldvt = getDimensionSize(rewriter, op.getLoc(), VT, 0, blasIntType);

  // lapack mutates the input buffer, introduce an additionaly output to fix
  // this during bufferization
  auto jitCall = enzymexla::JITCallOp::create(
      rewriter, op.getLoc(),
      TypeRange{UTypeJitCall, SType, VTypeJitCall, infoType, inputType},
      mlir::FlatSymbolRefAttr::get(ctx, lapackFn),
      ValueRange{mSize, nSize, input, mSize, S, U, ldu, VT, ldvt, info},
      rewriter.getStringAttr(""),
      /*operand_layouts=*/operandLayouts,
      /*arg_attrs=*/nullptr,
      /*res_attrs=*/nullptr,
      /*output_operand_aliases=*/outputOperandAliases,
      /*xla_side_effect_free=*/rewriter.getUnitAttr());

  Value Ures, VTres;
  if (op.getComputeUv()) {
    Ures = jitCall.getResult(0);
    VTres = jitCall.getResult(2);
  } else {
    Ures = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), UType, cast<ElementsAttr>(makeAttr(UType, 0)));
    VTres = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), VType, cast<ElementsAttr>(makeAttr(VType, 0)));
  }

  func::ReturnOp::create(
      rewriter, op.getLoc(),
      ValueRange{Ures, jitCall.getResult(1), VTres, jitCall.getResult(3)});

  return func;
}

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

  auto ctx = op->getContext();
  LLVMTypeConverter typeConverter(ctx);

  auto input = op.getOperand();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto inputRank = inputType.getRank();
  auto inputElementType = inputType.getElementType();

  const int64_t numBatchDims = inputRank - 2;
  const bool isfull = op.getFull();

  auto type_lapack_int = rewriter.getIntegerType(blasIntWidth);
  auto type_lapack_int64 = rewriter.getIntegerType(64);
  auto type_lapack_char = rewriter.getIntegerType(sizeof(char) * 8);
  auto type_llvm_lapack_int = typeConverter.convertType(type_lapack_int);
  auto type_llvm_int64 = typeConverter.convertType(type_lapack_int64);
  auto type_llvm_ptr = LLVM::LLVMPointerType::get(ctx);
  auto type_llvm_void = LLVM::LLVMVoidType::get(ctx);
  auto type_input_element_real = inputElementType;
  bool isComplex = false;
  if (auto complex_type = dyn_cast<ComplexType>(type_input_element_real)) {
    isComplex = true;
    type_input_element_real = complex_type.getElementType();
  }

  if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
    fn = *prefix + fn;
  } else {
    op->emitOpError() << "Unsupported element type: " << inputElementType;
    return rewriter.notifyMatchFailure(op, "unsupported input element type");
  }

  std::string bind_fn = "enzymexla_lapack_" + fn;
  std::string wrapper_fn = "enzymexla_wrapper_lapack_" + fn;

  // the wrapper hard-codes the LAPACK job, so we encode it in its name
  if (!op.getComputeUv())
    wrapper_fn += "_novecs";
  else if (isfull)
    wrapper_fn += "_full";

  // declare LAPACK function declarations if not present
  auto moduleOp = op->template getParentOfType<ModuleOp>();

  if (!moduleOp.template lookupSymbol<LLVM::LLVMFuncOp>(bind_fn)) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    SmallVector<Type> argTypes(14 + isComplex, type_llvm_ptr);
    if (algorithm == enzymexla::SVDAlgorithm::QRIteration) {
      argTypes.push_back(type_llvm_int64);
      argTypes.push_back(type_llvm_int64);
    } else if (algorithm == enzymexla::SVDAlgorithm::DivideAndConquer) {
      argTypes.push_back(type_llvm_int64);
    }

    auto func_type =
        LLVM::LLVMFunctionType::get(type_llvm_void, argTypes, false);
    LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), bind_fn, func_type,
                             LLVM::Linkage::External);
  }

  char lapackJob = op.getComputeUv() ? (isfull ? 'A' : 'S') : 'N';

  if (!moduleOp.template lookupSymbol<LLVM::LLVMFuncOp>(wrapper_fn)) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    auto func_type = LLVM::LLVMFunctionType::get(type_llvm_void,
                                                 {
                                                     type_llvm_ptr, // m
                                                     type_llvm_ptr, // n
                                                     type_llvm_ptr, // a
                                                     type_llvm_ptr, // lda
                                                     type_llvm_ptr, // s
                                                     type_llvm_ptr, // u
                                                     type_llvm_ptr, // ldu
                                                     type_llvm_ptr, // vt
                                                     type_llvm_ptr, // ldvt
                                                     type_llvm_ptr, // info
                                                 },
                                                 false);
    auto funcOp = LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), wrapper_fn,
                                           func_type, LLVM::Linkage::Private);
    rewriter.setInsertionPointToStart(funcOp.addEntryBlock(rewriter));

    auto const1 =
        LLVM::ConstantOp::create(rewriter, op.getLoc(), type_llvm_lapack_int,
                                 rewriter.getIntegerAttr(type_lapack_int, 1));
    auto i64_1 =
        LLVM::ConstantOp::create(rewriter, op.getLoc(), type_lapack_int64,
                                 rewriter.getIntegerAttr(type_lapack_int64, 1));
    auto constM1 =
        LLVM::ConstantOp::create(rewriter, op.getLoc(), type_llvm_lapack_int,
                                 rewriter.getIntegerAttr(type_lapack_int, -1));

    SmallVector<Value> args;

    auto lworkptr = LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                                           type_lapack_int, const1);
    LLVM::StoreOp::create(rewriter, op.getLoc(), constM1, lworkptr);

    // `work` holds elements of the input type, and a complex element takes two
    // reals
    auto realsPerElement = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), type_llvm_lapack_int,
        rewriter.getIntegerAttr(type_lapack_int, isComplex ? 2 : 1));

    // first call extracts the optimal size for the workspace
    auto workBuffer1 =
        LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                               type_input_element_real, realsPerElement);

    if (algorithm == enzymexla::SVDAlgorithm::QRIteration) {
      auto jobuptr = LLVM::AllocaOp::create(
          rewriter, op.getLoc(), type_llvm_ptr, type_lapack_char, const1);
      auto jobvtptr = LLVM::AllocaOp::create(
          rewriter, op.getLoc(), type_llvm_ptr, type_lapack_char, const1);

      auto jobu = LLVM::ConstantOp::create(
          rewriter, op.getLoc(), type_lapack_char,
          rewriter.getIntegerAttr(type_lapack_char, lapackJob));
      auto jobvt = LLVM::ConstantOp::create(
          rewriter, op.getLoc(), type_lapack_char,
          rewriter.getIntegerAttr(type_lapack_char, lapackJob));

      LLVM::StoreOp::create(rewriter, op.getLoc(), jobu, jobuptr);
      LLVM::StoreOp::create(rewriter, op.getLoc(), jobvt, jobvtptr);

      args = {
          jobuptr,
          jobvtptr,
          funcOp.getArgument(0),
          funcOp.getArgument(1),
          funcOp.getArgument(2),
          funcOp.getArgument(3),
          funcOp.getArgument(4),
          funcOp.getArgument(5),
          funcOp.getArgument(6),
          funcOp.getArgument(7),
          funcOp.getArgument(8),
          workBuffer1,
          lworkptr,
          funcOp.getArgument(9),
          i64_1,
          i64_1,
      };

      if (isComplex) {
        auto MVal = LLVM::LoadOp::create(
            rewriter, op.getLoc(), type_llvm_lapack_int, funcOp.getArgument(0));
        auto NVal = LLVM::LoadOp::create(
            rewriter, op.getLoc(), type_llvm_lapack_int, funcOp.getArgument(1));

        auto const5 = LLVM::ConstantOp::create(
            rewriter, op.getLoc(), type_llvm_lapack_int,
            rewriter.getIntegerAttr(type_llvm_lapack_int, 5));
        auto minMN = arith::MinSIOp::create(rewriter, op.getLoc(), MVal, NVal);
        auto const5minMN =
            LLVM::MulOp::create(rewriter, op.getLoc(), const5, minMN);

        auto rworkptr =
            LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                                   type_input_element_real, const5minMN);

        args.insert(args.begin() + 13, rworkptr);
      }
    } else if (algorithm == enzymexla::SVDAlgorithm::DivideAndConquer) {
      auto jobptr = LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                                           type_lapack_char, const1);

      auto job = LLVM::ConstantOp::create(
          rewriter, op.getLoc(), type_lapack_char,
          rewriter.getIntegerAttr(type_lapack_char, lapackJob));

      auto MVal = LLVM::LoadOp::create(
          rewriter, op.getLoc(), type_llvm_lapack_int, funcOp.getArgument(0));
      auto NVal = LLVM::LoadOp::create(
          rewriter, op.getLoc(), type_llvm_lapack_int, funcOp.getArgument(1));
      auto minMN = arith::MinSIOp::create(rewriter, op.getLoc(), MVal, NVal);

      auto const8minMN = LLVM::MulOp::create(
          rewriter, op.getLoc(),
          LLVM::ConstantOp::create(
              rewriter, op.getLoc(), type_llvm_lapack_int,
              rewriter.getIntegerAttr(type_llvm_lapack_int, 8)),
          minMN);

      auto iworkptr = LLVM::AllocaOp::create(
          rewriter, op.getLoc(), type_llvm_ptr, type_lapack_int, const8minMN);

      LLVM::StoreOp::create(rewriter, op.getLoc(), job, jobptr);

      args = {
          jobptr,
          funcOp.getArgument(0),
          funcOp.getArgument(1),
          funcOp.getArgument(2),
          funcOp.getArgument(3),
          funcOp.getArgument(4),
          funcOp.getArgument(5),
          funcOp.getArgument(6),
          funcOp.getArgument(7),
          funcOp.getArgument(8),
          workBuffer1,
          lworkptr,
          iworkptr,
          funcOp.getArgument(9),
          i64_1,
      };

      if (isComplex) {
        auto constInt = [&](int64_t value) {
          return LLVM::ConstantOp::create(
              rewriter, op.getLoc(), type_llvm_lapack_int,
              rewriter.getIntegerAttr(type_llvm_lapack_int, value));
        };
        Value rworkSize;
        if (lapackJob == 'N') {
          // 7*minmn
          rworkSize =
              arith::MulIOp::create(rewriter, op.getLoc(), constInt(7), minMN);
        } else {
          // minmn*max(5*minmn+5, 2*max(m,n)+2*minmn+1)
          auto maxMN =
              arith::MaxSIOp::create(rewriter, op.getLoc(), MVal, NVal);
          auto c1 = constInt(1);
          auto c2 = constInt(2);
          auto c5 = constInt(5);

          // 5*minmn + 5
          auto fiveMin =
              arith::MulIOp::create(rewriter, op.getLoc(), c5, minMN);
          auto termA =
              arith::AddIOp::create(rewriter, op.getLoc(), fiveMin, c5);

          // 2*(max(m,n) + minmn) + 1
          auto sumMN =
              arith::AddIOp::create(rewriter, op.getLoc(), maxMN, minMN);
          auto twoSum = arith::MulIOp::create(rewriter, op.getLoc(), c2, sumMN);
          auto termB = arith::AddIOp::create(rewriter, op.getLoc(), twoSum, c1);

          auto maxTerm =
              arith::MaxSIOp::create(rewriter, op.getLoc(), termA, termB);
          rworkSize =
              arith::MulIOp::create(rewriter, op.getLoc(), minMN, maxTerm);
        }

        auto rworkptr =
            LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                                   type_input_element_real, rworkSize);

        // ?gesdd takes rwork between lwork and iwork
        args.insert(args.begin() + 12, rworkptr);
      }
    }

    LLVM::CallOp::create(rewriter, op.getLoc(), TypeRange{},
                         SymbolRefAttr::get(ctx, bind_fn), ValueRange(args));

    // load and allocate the optimal size for the workspace
    auto workSpaceSizeFloat = LLVM::LoadOp::create(
        rewriter, op.getLoc(), type_input_element_real, workBuffer1);
    auto workSpaceSize = LLVM::FPToSIOp::create(
        rewriter, op.getLoc(), type_llvm_lapack_int, workSpaceSizeFloat);
    Value workSpaceReals = workSpaceSize;
    if (isComplex)
      workSpaceReals = LLVM::MulOp::create(rewriter, op.getLoc(), workSpaceSize,
                                           realsPerElement);
    auto workspace =
        LLVM::AllocaOp::create(rewriter, op.getLoc(), type_llvm_ptr,
                               type_input_element_real, workSpaceReals);

    LLVM::StoreOp::create(rewriter, op.getLoc(), workSpaceSize, lworkptr);

    if (algorithm == enzymexla::SVDAlgorithm::QRIteration) {
      args[11] = workspace;
    } else if (algorithm == enzymexla::SVDAlgorithm::DivideAndConquer) {
      args[10] = workspace;
    }

    LLVM::CallOp::create(rewriter, op.getLoc(), TypeRange{},
                         SymbolRefAttr::get(ctx, bind_fn), ValueRange(args));

    LLVM::ReturnOp::create(rewriter, op.getLoc(), ValueRange{});
  }

  auto blasIntType = rewriter.getIntegerType(blasIntWidth);

  SmallVector<bool> isColMajorArr(10, true);
  SmallVector<int64_t> operandRanks = {0, 0, 2, 0, 1, 2, 0, 2, 0, 0};
  auto operandLayouts = getSHLOLayout(rewriter, operandRanks, isColMajorArr, 2);

  SmallVector<Attribute> aliases;
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      ctx, std::vector<int64_t>{0}, 5, std::vector<int64_t>{}));
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      ctx, std::vector<int64_t>{1}, 4, std::vector<int64_t>{}));
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      ctx, std::vector<int64_t>{2}, 7, std::vector<int64_t>{}));
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      ctx, std::vector<int64_t>{3}, 9, std::vector<int64_t>{}));
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      ctx, std::vector<int64_t>{4}, 2, std::vector<int64_t>{}));

  Value UResult, SResult, VTResult, infoResult;
  static int64_t fn_counter = 0;
  std::string shlo_wrapper_fn =
      "shlo_" + wrapper_fn + "_wrapper_" + std::to_string(fn_counter++);

  auto inputShape = inputType.getShape();

  auto unbatchedInputType = RankedTensorType::get(
      SmallVector<int64_t>(inputShape.end() - 2, inputShape.end()),
      inputType.getElementType());

  auto UResultType = cast<RankedTensorType>(op.getResult(0).getType());
  auto unbatchedUResultType = RankedTensorType::get(
      SmallVector<int64_t>(UResultType.getShape().end() - 2,
                           UResultType.getShape().end()),
      UResultType.getElementType());

  auto SResultType = cast<RankedTensorType>(op.getResult(1).getType());
  auto unbatchedSResultType = RankedTensorType::get(
      SmallVector<int64_t>(SResultType.getShape().end() - 1,
                           SResultType.getShape().end()),
      SResultType.getElementType());

  auto VTResultType = cast<RankedTensorType>(op.getResult(2).getType());
  auto unbatchedVTResultType = RankedTensorType::get(
      SmallVector<int64_t>(VTResultType.getShape().end() - 2,
                           VTResultType.getShape().end()),
      VTResultType.getElementType());

  SmallVector<int64_t> batchShape(inputType.getShape().begin(),
                                  inputType.getShape().end() - 2);
  auto infoType =
      RankedTensorType::get(batchShape, rewriter.getIntegerType(blasIntWidth));
  auto unbatchedInfoType =
      RankedTensorType::get({}, rewriter.getIntegerType(blasIntWidth));

  func::FuncOp func = createSVDAlgorithmWrapperFuncOpCPULapack(
      rewriter, wrapper_fn, unbatchedInputType, unbatchedUResultType,
      unbatchedSResultType, unbatchedVTResultType, unbatchedInfoType,
      blasIntType, shlo_wrapper_fn, op, operandLayouts,
      rewriter.getArrayAttr(aliases));
  if (!func)
    return rewriter.notifyMatchFailure(op, "failed to create wrapper function");

  SmallVector<enzyme::BatchOp> batchOps;
  SmallVector<FunctionOpInterface> batchFunctions;

  if (numBatchDims > 0) {
    SmallVector<int64_t> batchShape(inputShape.begin(),
                                    inputShape.begin() + numBatchDims);

    auto batchOp = enzyme::BatchOp::create(
        rewriter, op.getLoc(),
        TypeRange{UResultType, SResultType, VTResultType, infoType},
        mlir::FlatSymbolRefAttr::get(op.getContext(), shlo_wrapper_fn),
        ValueRange{input}, rewriter.getDenseI64ArrayAttr(batchShape));

    UResult = batchOp.getResult(0);
    SResult = batchOp.getResult(1);
    VTResult = batchOp.getResult(2);
    infoResult = batchOp.getResult(3);

    batchOps.push_back(batchOp);
    batchFunctions.push_back(cast<FunctionOpInterface>(func.getOperation()));
  } else {
    auto callOp =
        func::CallOp::create(rewriter, op.getLoc(), func, ValueRange{input});

    UResult = callOp.getResult(0);
    SResult = callOp.getResult(1);
    VTResult = callOp.getResult(2);
    infoResult = callOp.getResult(3);
  }

  // replace enzymexla.linalg.svd with enzymexla.jit_call
  auto infoFinal = stablehlo::ConvertOp::create(
      rewriter, op.getLoc(), op.getResult(3).getType(), infoResult);

  rewriter.replaceAllUsesWith(op.getResult(0), UResult);
  rewriter.replaceAllUsesWith(op.getResult(1), SResult);
  rewriter.replaceAllUsesWith(op.getResult(2), VTResult);
  rewriter.replaceAllUsesWith(op.getResult(3), infoFinal);
  rewriter.eraseOp(op);

  std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
      batchedFunctionCache;
  for (auto [batchOp, func] : llvm::zip(batchOps, batchFunctions)) {
    if (failed(enzyme::batchutils::batchOperation(rewriter, batchOp, func,
                                                  batchedFunctionCache))) {
      return rewriter.notifyMatchFailure(op, "failed to batch operation");
    }
  }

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
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto input = op.getOperand();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputShape = inputType.getShape().take_back(2);
    auto batchShape = inputType.getShape().drop_back(2);
    auto inputElementType = inputType.getElementType();
    auto unbatchedInputType =
        RankedTensorType::get(inputShape, inputElementType);

    auto type_lapack_int = rewriter.getIntegerType(blasIntWidth);
    auto type_lapack_char = rewriter.getIntegerType(sizeof(char) * 8);
    auto type_llvm_ptr = LLVM::LLVMPointerType::get(ctx);
    auto type_llvm_void = LLVM::LLVMVoidType::get(ctx);

    std::string fn = "potrf_";
    if (auto prefix = lapackPrecisionPrefix(inputElementType)) {
      fn = *prefix + fn;
    } else {
      op->emitOpError() << "Unsupported element type: " << inputElementType;
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    std::string bind_fn = "enzymexla_lapack_" + fn;
    std::string wrapper_fn = "enzymexla_wrapper_lapack_" + fn;

    // declare LAPACK function declarations if not present
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(bind_fn)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      // Fortran subroutine signature: void fn(char* uplo, int* n, T* a, int*
      // lda, int* info)
      SmallVector<Type> argTypes = {type_llvm_ptr, type_llvm_ptr, type_llvm_ptr,
                                    type_llvm_ptr, type_llvm_ptr};
      auto func_type =
          LLVM::LLVMFunctionType::get(type_llvm_void, argTypes, false);
      LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), bind_fn, func_type,
                               LLVM::Linkage::External);
    }

    // generate wrapper if not present
    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(wrapper_fn)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      // wrapper takes: pointers to uplo, A, n, lda and info
      auto func_type = LLVM::LLVMFunctionType::get(
          type_llvm_void,
          {type_llvm_ptr, type_llvm_ptr, type_llvm_ptr, type_llvm_ptr,
           type_llvm_ptr},
          false);

      auto func = LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), wrapper_fn,
                                           func_type);
      rewriter.setInsertionPointToStart(func.addEntryBlock(rewriter));

      auto uplo_ptr = func.getArgument(0);
      auto n_ptr = func.getArgument(1);
      auto a_ptr = func.getArgument(2);
      auto lda_ptr = func.getArgument(3);
      auto info_ptr = func.getArgument(4);

      // call Fortran LAPACK routine
      LLVM::CallOp::create(
          rewriter, op.getLoc(), TypeRange{}, SymbolRefAttr::get(ctx, bind_fn),
          ValueRange{uplo_ptr, n_ptr, a_ptr, lda_ptr, info_ptr});

      LLVM::ReturnOp::create(rewriter, op.getLoc(), ValueRange{});
    }

    auto type_uplo = RankedTensorType::get({}, type_lapack_char);
    auto type_int = RankedTensorType::get({}, type_lapack_int);

    SmallVector<bool> isColMajorArr = {true, true, true, true, true};
    SmallVector<int64_t> operandRanks = {0, 0, 2, 0, 0};
    auto operandLayouts =
        getSHLOLayout(rewriter, operandRanks, isColMajorArr, 2);

    SmallVector<Attribute> aliases{
        // `A` is overwritten with the output
        stablehlo::OutputOperandAliasAttr::get(ctx, {0}, 2, {}),

        // `info` is output argument
        stablehlo::OutputOperandAliasAttr::get(ctx, {1}, 4, {}),
    };

    auto createCall = [&](ValueRange operands) {
      auto uplo = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), type_uplo,
          cast<ElementsAttr>(
              makeAttr(type_uplo, op.getUploAttr().getBlasChar())));
      auto n = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), type_int,
          cast<ElementsAttr>(makeAttr(type_int, inputShape[1])));
      auto lda = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), type_int,
          cast<ElementsAttr>(makeAttr(type_int, inputShape[1])));
      // placeholder for info
      auto info = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), type_int,
          cast<ElementsAttr>(makeAttr(type_int, -1)));
      return enzymexla::JITCallOp::create(
          rewriter, op.getLoc(), TypeRange{unbatchedInputType, type_int},
          mlir::FlatSymbolRefAttr::get(ctx, wrapper_fn),
          ValueRange{uplo, n, operands[0], lda, info},
          rewriter.getStringAttr(""),
          /*operand_layouts=*/operandLayouts,
          /*arg_attrs=*/nullptr,
          /*res_attrs=*/nullptr,
          /*output_operand_aliases=*/rewriter.getArrayAttr(aliases),
          /*xla_side_effect_free=*/rewriter.getUnitAttr());
    };

    // replace enzymexla.lapack.potrf with the jit_call
    auto results =
        createBatchedJITCall(rewriter, op, batchShape, input, createCall);
    rewriter.replaceAllUsesWith(op.getResult(0), results[0]);
    // `info` comes back as a LAPACK int, which can differ from the op's type
    auto infoResult = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getResult(1).getType(), results[1]);
    rewriter.replaceAllUsesWith(op.getResult(1), infoResult);
    rewriter.eraseOp(op);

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
  func::FuncOp createWrapperFuncOpCPULapack(
      PatternRewriter &rewriter, const std::string &lapackFn,
      RankedTensorType diagType, RankedTensorType bType,
      RankedTensorType blasInfoType, Type blasIntType,
      const std::string &fnName, enzymexla::GtsvOp op, ArrayAttr operandLayouts,
      ArrayAttr outputOperandAliases) const {
    auto ctx = op->getContext();

    OpBuilder::InsertionGuard guard(rewriter);
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return nullptr;
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    SmallVector<Type> argTypes = {diagType, diagType, diagType, bType};
    SmallVector<Type> retTypes = {bType, blasInfoType};

    FunctionType calleeType = rewriter.getFunctionType(argTypes, retTypes);
    func::FuncOp func =
        func::FuncOp::create(rewriter, op.getLoc(), fnName, calleeType);
    func.setPrivate();

    auto &entryBlock = *func.addEntryBlock();
    rewriter.setInsertionPointToStart(&entryBlock);

    auto scalarIntType = RankedTensorType::get({}, blasIntType);
    auto m = bType.getShape()[0];
    auto mSize = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), scalarIntType,
        cast<ElementsAttr>(makeAttr(scalarIntType, m)));
    auto nrhsSize = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), scalarIntType,
        cast<ElementsAttr>(makeAttr(scalarIntType, bType.getShape()[1])));
    auto ldb = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), scalarIntType,
        cast<ElementsAttr>(makeAttr(scalarIntType, std::max<int64_t>(1, m))));
    auto info = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), blasInfoType,
        cast<ElementsAttr>(makeAttr(blasInfoType, -1)));

    // gtsv overwrites the diagonals with the LU factorization, so they are
    // passed as aliased operands as well
    auto jitCall = enzymexla::JITCallOp::create(
        rewriter, op.getLoc(),
        TypeRange{diagType, diagType, diagType, bType, blasInfoType},
        mlir::FlatSymbolRefAttr::get(ctx, lapackFn),
        ValueRange{mSize, nrhsSize, entryBlock.getArgument(0),
                   entryBlock.getArgument(1), entryBlock.getArgument(2),
                   entryBlock.getArgument(3), ldb, info},
        rewriter.getStringAttr(""),
        /*operand_layouts=*/operandLayouts,
        /*arg_attrs=*/nullptr,
        /*res_attrs=*/nullptr,
        /*output_operand_aliases=*/outputOperandAliases,
        /*xla_side_effect_free=*/rewriter.getUnitAttr());

    func::ReturnOp::create(
        rewriter, op.getLoc(),
        ValueRange{jitCall.getResult(3), jitCall.getResult(4)});

    return func;
  }

  LogicalResult matchAndRewriteCPU(enzymexla::GtsvOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    LLVMTypeConverter typeConverter(ctx);

    auto diagType = cast<RankedTensorType>(op.getD().getType());
    auto bType = cast<RankedTensorType>(op.getB().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());

    auto bShape = bType.getShape();
    auto bRank = bType.getRank();
    auto numBatchDims = bRank - 2;
    auto elementType = bType.getElementType();

    auto unbatchedDiagType =
        RankedTensorType::get(diagType.getShape().take_back(), elementType);
    auto unbatchedBType =
        RankedTensorType::get(bShape.take_back(2), elementType);

    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto llvmPtrType = LLVM::LLVMPointerType::get(ctx);
    auto llvmVoidType = LLVM::LLVMVoidType::get(ctx);

    std::string lapackFn;
    auto prefix = lapackPrecisionPrefix(elementType);
    if (prefix) {
      lapackFn = "enzymexla_lapack_" + *prefix + "gtsv_";
    } else {
      op->emitOpError() << "Unsupported input element type: " << elementType;
      return rewriter.notifyMatchFailure(op, "unsupported input element type");
    }
    std::string lapackFnWrapper = lapackFn + "wrapper";

    // declare LAPACK function declarations if not present
    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(lapackFn)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      // Fortran subroutine signature: void fn(int* n, int* nrhs, T* dl, T* d,
      // T* du, T* b, int* ldb, int* info)
      auto funcType = LLVM::LLVMFunctionType::get(
          llvmVoidType, SmallVector<Type>(8, llvmPtrType), false);
      LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), lapackFn, funcType,
                               LLVM::Linkage::External);
    }

    if (!moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(lapackFnWrapper)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());

      auto funcType = LLVM::LLVMFunctionType::get(
          llvmVoidType, SmallVector<Type>(8, llvmPtrType), false);

      auto funcOp =
          LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), lapackFnWrapper,
                                   funcType, LLVM::Linkage::Private);
      rewriter.setInsertionPointToStart(funcOp.addEntryBlock(rewriter));

      funcOp.setArgAttr(0, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      funcOp.setArgAttr(1, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      // 2, 3, 4 and 5 are read + write
      funcOp.setArgAttr(6, LLVM::LLVMDialect::getReadonlyAttrName(),
                        rewriter.getUnitAttr());
      funcOp.setArgAttr(7, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                        rewriter.getUnitAttr());
      for (int i = 0; i < 8; i++) {
        funcOp.setArgAttr(i, LLVM::LLVMDialect::getNoFreeAttrName(),
                          rewriter.getUnitAttr());
      }

      // LAPACK expects the subdiagonal to have m - 1 elements, starting at
      // A[1, 0]
      auto llvmElementType = typeConverter.convertType(elementType);
      auto dlPtr = LLVM::GEPOp::create(rewriter, op.getLoc(), llvmPtrType,
                                       llvmElementType, funcOp.getArgument(2),
                                       ArrayRef<LLVM::GEPArg>{1});

      LLVM::CallOp::create(
          rewriter, op.getLoc(), TypeRange{}, SymbolRefAttr::get(ctx, lapackFn),
          ValueRange{funcOp.getArgument(0), funcOp.getArgument(1), dlPtr,
                     funcOp.getArgument(3), funcOp.getArgument(4),
                     funcOp.getArgument(5), funcOp.getArgument(6),
                     funcOp.getArgument(7)});
      LLVM::ReturnOp::create(rewriter, op.getLoc(), ValueRange{});
    }

    // Call the LLVM function with enzymexla.jit_call
    SmallVector<Attribute> aliases;
    for (auto [output, operand] :
         llvm::enumerate(SmallVector<int64_t>{2, 3, 4, 5, 7})) {
      aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
          ctx, std::vector<int64_t>{static_cast<int64_t>(output)}, operand,
          std::vector<int64_t>{}));
    }

    auto unbatchedBLASInfoType = RankedTensorType::get({}, blasIntType);
    auto blasInfoType = RankedTensorType::get(infoType.getShape(), blasIntType);

    auto operandLayouts =
        getSHLOLayout(rewriter, SmallVector<int64_t>{0, 0, 1, 1, 1, 2, 0, 0},
                      SmallVector<bool>(8, true), 2);

    static int64_t fnNum = 0;
    std::string wrapperFnName = lapackFn + std::to_string(fnNum++);

    func::FuncOp func = createWrapperFuncOpCPULapack(
        rewriter, lapackFnWrapper, unbatchedDiagType, unbatchedBType,
        unbatchedBLASInfoType, blasIntType, wrapperFnName, op, operandLayouts,
        rewriter.getArrayAttr(aliases));
    if (!func)
      return rewriter.notifyMatchFailure(op,
                                         "failed to create wrapper function");

    SmallVector<Value> operands = {op.getDl(), op.getD(), op.getDu(),
                                   op.getB()};
    Value solution, infoResult;
    enzyme::BatchOp batchOp;

    if (numBatchDims > 0) {
      batchOp = enzyme::BatchOp::create(
          rewriter, op.getLoc(), TypeRange{bType, blasInfoType},
          mlir::FlatSymbolRefAttr::get(op.getContext(), wrapperFnName),
          operands, rewriter.getDenseI64ArrayAttr(bShape.drop_back(2)));

      solution = batchOp.getResult(0);
      infoResult = batchOp.getResult(1);
    } else {
      auto callOp = func::CallOp::create(rewriter, op.getLoc(), func, operands);

      solution = callOp.getResult(0);
      infoResult = callOp.getResult(1);
    }

    rewriter.replaceAllUsesWith(op.getX(), solution);
    rewriter.replaceAllUsesWith(
        op.getInfo(), stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                   infoType, infoResult));

    if (batchOp) {
      std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
          batchedFunctionCache;
      if (failed(enzyme::batchutils::batchOperation(
              rewriter, batchOp, cast<FunctionOpInterface>(func.getOperation()),
              batchedFunctionCache))) {
        return rewriter.notifyMatchFailure(op, "failed to batch operation");
      }
    }

    rewriter.eraseOp(op);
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

struct SyevdOpLowering : public OpRewritePattern<enzymexla::SyevdOp> {
  std::string backend;
  int64_t blasIntWidth;

  SyevdOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::SyevdOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    if (!inputType.hasStaticShape())
      return op.emitOpError() << "requires a static shape to be lowered";

    if (!lapackPrecisionPrefix(inputType.getElementType()))
      return op.emitOpError() << "Unsupported input element type: "
                              << inputType.getElementType();

    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);

    return op.emitOpError() << "Unsupported backend: " << backend;
  }

private:
  LogicalResult matchAndRewriteCPU(enzymexla::SyevdOp op,
                                   PatternRewriter &rewriter) const {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto elementType = inputType.getElementType();
    auto batchShape = inputType.getShape().drop_back(2);
    int64_t size = inputType.getShape().back();

    auto eigenvaluesType =
        cast<RankedTensorType>(op.getEigenvalues().getType());
    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto charType = rewriter.getI8Type();

    std::string fn = *lapackPrecisionPrefix(elementType) + "syevd_";

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand jobz =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(
                       charType, op.getComputeEigenvectors() ? 'V' : 'N')),
               /*batch=*/false);
    // `F` means that both triangles are valid, but LAPACK only takes `U` or `L`
    JITOperand uplo =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(
                       charType,
                       op.getUplo() == enzymexla::LapackUplo::U ? 'U' : 'L')),
               /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, size)),
        /*batch=*/false);
    JITOperand a = jit.inout(op.getInput(), ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getIntegerAttr(blasIntType, std::max<int64_t>(1, size))),
        /*batch=*/false);
    JITOperand w = jit.out(eigenvaluesType, 0);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // Fortran compilers append the length of each character argument
      Value charLen = body.constant(body.getI64Type(), 1);
      // sizes of -1 make the routine only write the optimal sizes to the first
      // element of each workspace
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value liwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalWorkSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), elementType,
          body.constant(body.getI64Type(), 1));
      Value optimalIworkSize = allocateStackSlot(body, blasIntType, 0);
      body.call("enzymexla_lapack_" + fn,
                {jobz, uplo, n, a, lda, w, optimalWorkSize, lwork,
                 optimalIworkSize, liwork, info, charLen, charLen});

      Value workSize = LLVM::FPToSIOp::create(
          body, blasIntType,
          LLVM::LoadOp::create(body, elementType, optimalWorkSize));
      LLVM::StoreOp::create(body, workSize, lwork);
      Value work = allocateWorkspace(body, elementType, workSize);
      Value iworkSize =
          LLVM::LoadOp::create(body, blasIntType, optimalIworkSize);
      LLVM::StoreOp::create(body, iworkSize, liwork);
      Value iwork = allocateWorkspace(body, blasIntType, iworkSize);

      body.call("enzymexla_lapack_" + fn,
                {jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info,
                 charLen, charLen});
      body.call("free", {work});
      body.call("free", {iwork});
    });

    SmallVector<Value> results = jit.create({w, a, info});
    // LAPACK destroys the input if the eigenvectors are not computed
    if (!op.getComputeEigenvectors())
      results[1] = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), inputType,
          cast<ElementsAttr>(makeAttr(inputType, 0)));
    // `info` comes back as a LAPACK int, which can differ from the op's type
    results[2] = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results[2]);
    rewriter.replaceOp(op, results);

    return success();
  }

  // https://github.com/jax-ml/jax/blob/main/jax/_src/lax/linalg.py
  // (`_eigh_cpu_gpu_lowering`)
  LogicalResult matchAndRewriteGPU(enzymexla::SyevdOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    auto rank = inputType.getRank();

    // The kernel always computes the eigenvectors. `algorithm = 0` lets it pick
    // Jacobi for small matrices and divide and conquer for the rest.
    auto uint8Type = rewriter.getIntegerType(8, /*isSigned=*/false);
    auto backendConfig = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr("algorithm",
                              rewriter.getIntegerAttr(uint8Type, 0)),
        rewriter.getNamedAttr(
            "lower",
            rewriter.getBoolAttr(op.getUplo() != enzymexla::LapackUplo::U)),
    });

    SmallVector<Type> resultTypes = {
        inputType, op.getEigenvalues().getType(),
        RankedTensorType::get(infoType.getShape(), rewriter.getI32Type())};

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, resultTypes, ValueRange{op.getInput()},
        rewriter.getStringAttr(backend == "cuda" ? "cusolver_syevd_ffi"
                                                 : "hipsolver_syevd_ffi"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ backendConfig,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            ctx, stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, {rank}, SmallVector<bool>(1, true), rank),
        /*result_layouts*/
        getSHLOLayout(rewriter, {rank, rank - 1, rank - 2},
                      SmallVector<bool>(3, true), rank),
        /*output_operand_aliases*/
        rewriter.getArrayAttr(
            {stablehlo::OutputOperandAliasAttr::get(ctx, {0}, 0, {})}),
        /*result_tilings*/ nullptr);

    auto info = stablehlo::ConvertOp::create(rewriter, loc, infoType,
                                             customCall.getResult(2));
    rewriter.replaceOp(
        op, ValueRange{customCall.getResult(1), customCall.getResult(0), info});
    return success();
  }

  // https://github.com/jax-ml/jax/blob/main/jax/_src/tpu/linalg/eigh.py
  // (`_eigh_tpu_lowering`)
  LogicalResult matchAndRewriteTPU(enzymexla::SyevdOp op,
                                   PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());

    // emit `stablehlo.custom_call` to the Jacobi `@Eigh` kernel from XLA, whose
    // options are "lower,sort_eigenvalues,max_iterations,tolerance"
    std::string backendConfig =
        op.getUplo() != enzymexla::LapackUplo::U ? "1" : "0";
    backendConfig += ",1,100,1e-6";

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{inputType, op.getEigenvalues().getType()},
        ValueRange{op.getInput()}, rewriter.getStringAttr("Eigh"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ rewriter.getStringAttr(backendConfig),
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    // Netlib's LAPACK returns `info`, but the TPU kernel doesn't
    auto info = anyNonFiniteValue(rewriter, loc, op.getInfo().getType(),
                                  customCall.getResult(0), inputType.getRank());
    rewriter.replaceOp(
        op, ValueRange{customCall.getResult(1), customCall.getResult(0), info});
    return success();
  }
};

struct HeevdOpLowering : public OpRewritePattern<enzymexla::HeevdOp> {
  std::string backend;
  int64_t blasIntWidth;

  HeevdOpLowering(std::string backend, int64_t blasIntWidth,
                  MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::HeevdOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    if (!inputType.hasStaticShape())
      return op.emitOpError() << "requires a static shape to be lowered";

    if (!lapackPrecisionPrefix(inputType.getElementType()))
      return op.emitOpError() << "Unsupported input element type: "
                              << inputType.getElementType();

    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda" || backend == "rocm")
      return matchAndRewriteGPU(op, rewriter);
    else if (backend == "tpu")
      return matchAndRewriteTPU(op, rewriter);

    return op.emitOpError() << "Unsupported backend: " << backend;
  }

private:
  LogicalResult matchAndRewriteCPU(enzymexla::HeevdOp op,
                                   PatternRewriter &rewriter) const {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto elementType = inputType.getElementType();
    auto batchShape = inputType.getShape().drop_back(2);
    int64_t size = inputType.getShape().back();

    auto eigenvaluesType =
        cast<RankedTensorType>(op.getEigenvalues().getType());
    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto charType = rewriter.getI8Type();
    Type realType = eigenvaluesType.getElementType();
    Type llvmElementType =
        LLVMTypeConverter(rewriter.getContext()).convertType(elementType);

    std::string fn = *lapackPrecisionPrefix(elementType) + "heevd_";

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand jobz =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(
                       charType, op.getComputeEigenvectors() ? 'V' : 'N')),
               /*batch=*/false);
    // `F` means that both triangles are valid, but LAPACK only takes `U` or `L`
    JITOperand uplo =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(
                       charType,
                       op.getUplo() == enzymexla::LapackUplo::U ? 'U' : 'L')),
               /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, size)),
        /*batch=*/false);
    JITOperand a = jit.inout(op.getInput(), ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getIntegerAttr(blasIntType, std::max<int64_t>(1, size))),
        /*batch=*/false);
    JITOperand w = jit.out(eigenvaluesType, 0);
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // Fortran compilers append the length of each character argument
      Value charLen = body.constant(body.getI64Type(), 1);
      // sizes of -1 make the routine only write the optimal sizes to the first
      // element of each workspace
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value lrwork = allocateStackSlot(body, blasIntType, -1);
      Value liwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalWorkSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), llvmElementType,
          body.constant(body.getI64Type(), 1));
      Value optimalRworkSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), realType,
          body.constant(body.getI64Type(), 1));
      Value optimalIworkSize = allocateStackSlot(body, blasIntType, 0);
      body.call("enzymexla_lapack_" + fn,
                {jobz, uplo, n, a, lda, w, optimalWorkSize, lwork,
                 optimalRworkSize, lrwork, optimalIworkSize, liwork, info,
                 charLen, charLen});

      // the size of `work` is the real part of its first element
      Value workSize = LLVM::FPToSIOp::create(
          body, blasIntType,
          LLVM::LoadOp::create(body, realType, optimalWorkSize));
      LLVM::StoreOp::create(body, workSize, lwork);
      Value work = allocateWorkspace(body, elementType, workSize);
      Value rworkSize = LLVM::FPToSIOp::create(
          body, blasIntType,
          LLVM::LoadOp::create(body, realType, optimalRworkSize));
      LLVM::StoreOp::create(body, rworkSize, lrwork);
      Value rwork = allocateWorkspace(body, realType, rworkSize);
      Value iworkSize =
          LLVM::LoadOp::create(body, blasIntType, optimalIworkSize);
      LLVM::StoreOp::create(body, iworkSize, liwork);
      Value iwork = allocateWorkspace(body, blasIntType, iworkSize);

      body.call("enzymexla_lapack_" + fn,
                {jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork,
                 liwork, info, charLen, charLen});
      body.call("free", {work});
      body.call("free", {rwork});
      body.call("free", {iwork});
    });

    SmallVector<Value> results = jit.create({w, a, info});
    // LAPACK destroys the input if the eigenvectors are not computed
    if (!op.getComputeEigenvectors())
      results[1] = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), inputType,
          cast<ElementsAttr>(makeAttr(inputType, 0)));
    // `info` comes back as a LAPACK int, which can differ from the op's type
    results[2] = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results[2]);
    rewriter.replaceOp(op, results);

    return success();
  }

  // https://github.com/jax-ml/jax/blob/main/jax/_src/lax/linalg.py
  // (`_eigh_cpu_gpu_lowering`)
  LogicalResult matchAndRewriteGPU(enzymexla::HeevdOp op,
                                   PatternRewriter &rewriter) const {
    auto ctx = op->getContext();
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    auto rank = inputType.getRank();

    // The kernel always computes the eigenvectors. `algorithm = 0` lets it pick
    // Jacobi for small matrices and divide and conquer for the rest.
    auto uint8Type = rewriter.getIntegerType(8, /*isSigned=*/false);
    auto backendConfig = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr("algorithm",
                              rewriter.getIntegerAttr(uint8Type, 0)),
        rewriter.getNamedAttr(
            "lower",
            rewriter.getBoolAttr(op.getUplo() != enzymexla::LapackUplo::U)),
    });

    SmallVector<Type> resultTypes = {
        inputType, op.getEigenvalues().getType(),
        RankedTensorType::get(infoType.getShape(), rewriter.getI32Type())};

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, resultTypes, ValueRange{op.getInput()},
        rewriter.getStringAttr(backend == "cuda" ? "cusolver_syevd_ffi"
                                                 : "hipsolver_syevd_ffi"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ backendConfig,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            ctx, stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, {rank}, SmallVector<bool>(1, true), rank),
        /*result_layouts*/
        getSHLOLayout(rewriter, {rank, rank - 1, rank - 2},
                      SmallVector<bool>(3, true), rank),
        /*output_operand_aliases*/
        rewriter.getArrayAttr(
            {stablehlo::OutputOperandAliasAttr::get(ctx, {0}, 0, {})}),
        /*result_tilings*/ nullptr);

    auto info = stablehlo::ConvertOp::create(rewriter, loc, infoType,
                                             customCall.getResult(2));
    rewriter.replaceOp(
        op, ValueRange{customCall.getResult(1), customCall.getResult(0), info});
    return success();
  }

  // https://github.com/jax-ml/jax/blob/main/jax/_src/tpu/linalg/eigh.py
  // (`_eigh_tpu_lowering`)
  LogicalResult matchAndRewriteTPU(enzymexla::HeevdOp op,
                                   PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());

    // emit `stablehlo.custom_call` to the Jacobi `@Eigh` kernel from XLA, whose
    // options are "lower,sort_eigenvalues,max_iterations,tolerance"
    std::string backendConfig =
        op.getUplo() != enzymexla::LapackUplo::U ? "1" : "0";
    backendConfig += ",1,100,1e-6";

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{inputType, op.getEigenvalues().getType()},
        ValueRange{op.getInput()}, rewriter.getStringAttr("Eigh"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ rewriter.getStringAttr(backendConfig),
        /*api_version*/ nullptr,
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/ nullptr,
        /*result_layouts*/ nullptr,
        /*output_operand_aliases*/ nullptr,
        /*result_tilings*/ nullptr);

    // Netlib's LAPACK returns `info`, but the TPU kernel doesn't
    auto info = anyNonFiniteValue(rewriter, loc, op.getInfo().getType(),
                                  customCall.getResult(0), inputType.getRank());
    rewriter.replaceOp(
        op, ValueRange{customCall.getResult(1), customCall.getResult(0), info});
    return success();
  }
};

// Convert the eigenvectors of a real matrix from the packed format of ?geev to
// complex vectors. `eigenvalues` are the matching complex eigenvalues.
//
// This is needed because both LAPACK and cuSOLVER return the eigenvectors of a
// real matrix as a real matrix, whose columns are not all eigenvectors:
//   - a real eigenvalue takes one column, which is its eigenvector
//   - a conjugate pair of eigenvalues takes two consecutive columns, holding
//     real(v) and imag(v), and its eigenvectors are v and conj(v)
//
// For example, the eigenvalues [2, a+bi, a-bi, 5] give the columns
// [v0, real(v1), imag(v1), v3].
//
// Reshaping the columns into pairs is not enough, because each real eigenvalue
// shifts the pairs after it by one column. Where the pairs are depends on the
// values of the matrix, and differs between the matrices of a batch, so it has
// to be found at runtime from the eigenvalues. Each column is then selected
// from the packed column and its neighbors.
static Value geevUnpackConjugatePairs(PatternRewriter &rewriter, Location loc,
                                      Value eigenvalues, Value packed) {
  auto packedType = cast<RankedTensorType>(packed.getType());
  auto realType = packedType.getElementType();
  auto complexType = packedType.clone(ComplexType::get(realType));
  // `stablehlo.reduce_window` does not accept empty windows
  if (packedType.getNumElements() == 0)
    return stablehlo::ConvertOp::create(rewriter, loc, complexType, packed);

  int64_t rank = packedType.getRank();
  int64_t size = packedType.getShape().back();
  auto boolType = rewriter.getI1Type();

  Value imagParts = stablehlo::ImagOp::create(rewriter, loc, eigenvalues);
  auto imagPartsType = cast<RankedTensorType>(imagParts.getType());
  Value isComplex = stablehlo::CompareOp::create(
      rewriter, loc, imagParts,
      stablehlo::ConstantOp::create(
          rewriter, loc, imagPartsType,
          cast<ElementsAttr>(makeAttr(imagPartsType, 0))),
      stablehlo::ComparisonDirection::NE);

  // The first eigenvalue of a pair is the one with an odd number of complex
  // eigenvalues up to it. The sign of the imaginary part is not enough, because
  // cuSOLVER does not document which one comes first.
  SmallVector<int64_t> windowDimensions(rank - 1, 1);
  windowDimensions.back() = size;
  SmallVector<int64_t> ones(rank - 1, 1);
  SmallVector<int64_t> padding(2 * (rank - 1), 0);
  padding[2 * (rank - 2)] = size - 1;
  auto scalarBoolType = RankedTensorType::get({}, boolType);
  auto parity = stablehlo::ReduceWindowOp::create(
      rewriter, loc, TypeRange{isComplex.getType()}, ValueRange{isComplex},
      ValueRange{stablehlo::ConstantOp::create(
          rewriter, loc, scalarBoolType,
          cast<ElementsAttr>(makeAttr(scalarBoolType, 0)))},
      rewriter.getDenseI64ArrayAttr(windowDimensions),
      /*window_strides=*/rewriter.getDenseI64ArrayAttr(ones),
      /*base_dilations=*/rewriter.getDenseI64ArrayAttr(ones),
      /*window_dilations=*/rewriter.getDenseI64ArrayAttr(ones),
      DenseIntElementsAttr::get(
          RankedTensorType::get({rank - 1, 2}, rewriter.getI64Type()),
          padding));
  {
    OpBuilder::InsertionGuard guard(rewriter);
    auto *block = rewriter.createBlock(
        &parity.getBody(), {}, {scalarBoolType, scalarBoolType}, {loc, loc});
    Value isOdd = stablehlo::XorOp::create(rewriter, loc, block->getArgument(0),
                                           block->getArgument(1));
    stablehlo::ReturnOp::create(rewriter, loc, ValueRange{isOdd});
  }

  // all rows of a column belong to the same eigenvalue
  auto maskType = packedType.clone(boolType);
  auto maskDims = llvm::to_vector(llvm::seq<int64_t>(0, rank - 2));
  maskDims.push_back(rank - 1);
  Value isFirst = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, maskType, parity.getResult(0),
      rewriter.getDenseI64ArrayAttr(maskDims));
  isComplex = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, maskType, isComplex,
      rewriter.getDenseI64ArrayAttr(maskDims));
  Value isSecond = stablehlo::XorOp::create(rewriter, loc, isComplex, isFirst);

  auto scalarRealType = RankedTensorType::get({}, realType);
  Value zero = stablehlo::ConstantOp::create(
      rewriter, loc, scalarRealType,
      cast<ElementsAttr>(makeAttr(scalarRealType, 0)));
  SmallVector<int64_t> noPadding(rank, 0), before(rank, 0), after(rank, 0);
  before.back() = 1;
  after.back() = -1;
  Value previousColumn = stablehlo::PadOp::create(
      rewriter, loc, packed, zero, rewriter.getDenseI64ArrayAttr(before),
      rewriter.getDenseI64ArrayAttr(after),
      rewriter.getDenseI64ArrayAttr(noPadding));
  Value nextColumn = stablehlo::PadOp::create(
      rewriter, loc, packed, zero, rewriter.getDenseI64ArrayAttr(after),
      rewriter.getDenseI64ArrayAttr(before),
      rewriter.getDenseI64ArrayAttr(noPadding));

  Value real = stablehlo::SelectOp::create(rewriter, loc, isSecond,
                                           previousColumn, packed);
  Value imag = stablehlo::SelectOp::create(
      rewriter, loc, isSecond, stablehlo::NegOp::create(rewriter, loc, packed),
      stablehlo::ConstantOp::create(
          rewriter, loc, packedType,
          cast<ElementsAttr>(makeAttr(packedType, 0))));
  imag = stablehlo::SelectOp::create(rewriter, loc, isFirst, nextColumn, imag);
  return stablehlo::ComplexOp::create(rewriter, loc, complexType, real, imag);
}

// Compute the left eigenvectors of a matrix from its right eigenvectors V, as
// inv(V)^H with the columns scaled to unit norm. `eigenvalues` are the matching
// complex eigenvalues.
//
// It follows from A * V = V * diag(W), which gives
// inv(V) * A = diag(W) * inv(V), so the rows of inv(V) are the conjugate
// transposes of the left eigenvectors.
//
// If A is real, `rightEigenvectors` is the packed real matrix P that
// `geevUnpackConjugatePairs` takes, and the inversion is done on P instead:
//   1. P satisfies A * P = P * D, where D is real and block diagonal, with a
//      1x1 block per real eigenvalue and a 2x2 block per conjugate pair
//   2. so inv(P)^T holds the left eigenvectors in the same packed format, up to
//      the scaling of each eigenvector
//   3. unpack inv(P)^T, and only then scale the columns, because the norm of an
//      eigenvector depends on both columns of its pair
// The result is the same as inverting the complex V, but the factorization and
// the solves take real arithmetic, with about 4x fewer operations.
//
// WARNING: the inversion is a possible source of numerical errors. The error
// grows with the condition number of V, which is large if the matrix is far
// from normal or has close eigenvalues. If the matrix is defective, V is
// singular up to rounding and the result can lose most of its accuracy. The
// `info` result of the factorization is dropped, so nothing reports the loss.
//
// The right eigenvectors of A^H are a more accurate alternative, but take a
// second eigendecomposition, whose eigenvalues can be in a different order and
// are ambiguous to match if they are close.
static Value geevInvertRightEigenvectors(PatternRewriter &rewriter,
                                         Location loc, Value eigenvalues,
                                         Value rightEigenvectors) {
  auto type = cast<RankedTensorType>(rightEigenvectors.getType());
  auto shape = type.getShape();
  int64_t rank = type.getRank();
  auto pivotType =
      RankedTensorType::get(shape.drop_back(), rewriter.getI32Type());
  auto infoType =
      RankedTensorType::get(shape.drop_back(2), rewriter.getI32Type());

  auto getrfOp = enzymexla::GetrfOp::create(
      rewriter, loc, TypeRange{type, pivotType, pivotType, infoType},
      rightEigenvectors);
  Value inverse = enzymexla::GetriOp::create(
      rewriter, loc, type, getrfOp.getOutput(), getrfOp.getPivots());

  auto permutation = llvm::to_vector(llvm::seq<int64_t>(0, rank));
  std::swap(permutation[rank - 2], permutation[rank - 1]);
  bool isComplex = isa<ComplexType>(type.getElementType());
  if (isComplex)
    inverse = chlo::ConjOp::create(rewriter, loc, inverse);
  Value adjoint =
      stablehlo::TransposeOp::create(rewriter, loc, type, inverse, permutation);

  if (!isComplex)
    adjoint = geevUnpackConjugatePairs(rewriter, loc, eigenvalues, adjoint);

  auto complexType = cast<RankedTensorType>(adjoint.getType());
  auto realType = complexType.clone(
      cast<ComplexType>(complexType.getElementType()).getElementType());
  Value magnitudes = stablehlo::AbsOp::create(rewriter, loc, realType, adjoint);
  Value squares =
      stablehlo::MulOp::create(rewriter, loc, magnitudes, magnitudes);
  auto scalarType = RankedTensorType::get({}, realType.getElementType());
  Value zero = stablehlo::ConstantOp::create(
      rewriter, loc, scalarType, cast<ElementsAttr>(makeAttr(scalarType, 0)));
  auto sums = stablehlo::ReduceOp::create(
      rewriter, loc, ValueRange{squares}, ValueRange{zero},
      rewriter.getDenseI64ArrayAttr({rank - 2}));
  {
    OpBuilder::InsertionGuard guard(rewriter);
    auto *block = rewriter.createBlock(&sums.getBody(), {},
                                       {scalarType, scalarType}, {loc, loc});
    Value sum = stablehlo::AddOp::create(rewriter, loc, block->getArgument(0),
                                         block->getArgument(1));
    stablehlo::ReturnOp::create(rewriter, loc, ValueRange{sum});
  }

  auto columnDims = llvm::to_vector(llvm::seq<int64_t>(0, rank - 2));
  columnDims.push_back(rank - 1);
  Value norms = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, realType,
      stablehlo::SqrtOp::create(rewriter, loc, sums.getResult(0)),
      rewriter.getDenseI64ArrayAttr(columnDims));
  return stablehlo::DivOp::create(
      rewriter, loc, adjoint,
      stablehlo::ConvertOp::create(rewriter, loc, complexType, norms));
}

struct GeevOpLowering : public OpRewritePattern<enzymexla::GeevOp> {
  std::string backend;
  int64_t blasIntWidth;

  GeevOpLowering(std::string backend, int64_t blasIntWidth,
                 MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit), backend(backend),
        blasIntWidth(blasIntWidth) {}

  LogicalResult matchAndRewrite(enzymexla::GeevOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    if (!inputType.hasStaticShape())
      return op.emitOpError() << "requires a static shape to be lowered";

    if (!lapackPrecisionPrefix(inputType.getElementType()))
      return op.emitOpError() << "Unsupported input element type: "
                              << inputType.getElementType();

    if (backend == "cpu")
      return matchAndRewriteCPU(op, rewriter);
    else if (backend == "cuda")
      return matchAndRewriteCUDA(op, rewriter);

    return op.emitOpError() << "Unsupported backend: " << backend;
  }

private:
  LogicalResult matchAndRewriteCPU(enzymexla::GeevOp op,
                                   PatternRewriter &rewriter) const {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto elementType = inputType.getElementType();
    auto batchShape = inputType.getShape().drop_back(2);
    int64_t size = inputType.getShape().back();
    bool computeLeft = op.getComputeLeftEigenvectors();
    bool computeRight = op.getComputeRightEigenvectors();

    auto blasIntType = rewriter.getIntegerType(blasIntWidth);
    auto charType = rewriter.getI8Type();
    auto complexType = dyn_cast<ComplexType>(elementType);
    Type realType = complexType ? complexType.getElementType() : elementType;
    Type llvmElementType =
        LLVMTypeConverter(rewriter.getContext()).convertType(elementType);

    std::string fn = *lapackPrecisionPrefix(elementType) + "geev_";

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_wrapper_lapack_" + fn,
                         /*sideEffectFree=*/true, batchShape);
    JITOperand jobvl =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(charType, computeLeft ? 'V' : 'N')),
               /*batch=*/false);
    JITOperand jobvr =
        jit.in(stablehlo::ConstantOp::create(
                   rewriter, op.getLoc(),
                   rewriter.getIntegerAttr(charType, computeRight ? 'V' : 'N')),
               /*batch=*/false);
    JITOperand n = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerAttr(blasIntType, size)),
        /*batch=*/false);
    JITOperand a = jit.inout(op.getInput(), ColMajor);
    JITOperand lda = jit.in(
        stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getIntegerAttr(blasIntType, std::max<int64_t>(1, size))),
        /*batch=*/false);

    // for real matrices, LAPACK returns the real and the imaginary parts of the
    // eigenvalues in separate arrays
    auto eigenvaluesType =
        RankedTensorType::get(inputType.getShape().drop_back(), elementType);
    SmallVector<JITOperand> outputs = {jit.out(eigenvaluesType, 0)};
    if (!complexType)
      outputs.push_back(jit.out(eigenvaluesType, 0));
    SmallVector<JITCallArg> args = {jobvl, jobvr, n, a, lda};
    llvm::append_range(args, outputs);

    for (bool isComputed : {computeLeft, computeRight}) {
      // LAPACK does not access the eigenvectors that are not computed
      int64_t vectorsSize = isComputed ? size : 1;
      SmallVector<int64_t> vectorsShape(batchShape);
      vectorsShape.append({vectorsSize, vectorsSize});
      JITOperand vectors = jit.out(
          RankedTensorType::get(vectorsShape, elementType), 0, ColMajor);
      JITOperand ldv =
          jit.in(stablehlo::ConstantOp::create(
                     rewriter, op.getLoc(),
                     rewriter.getIntegerAttr(
                         blasIntType, std::max<int64_t>(1, vectorsSize))),
                 /*batch=*/false);
      outputs.push_back(vectors);
      args.push_back(vectors);
      args.push_back(ldv);
    }
    JITOperand info =
        jit.out(RankedTensorType::get(batchShape, blasIntType), -1);
    outputs.push_back(info);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // LAPACK also uses its output arrays to hold intermediate results, which
      // it reads back
      for (JITOperand output : outputs)
        body.setArgAttr(output, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                        Attribute());

      // Fortran compilers append the length of each character argument
      Value charLen = body.constant(body.getI64Type(), 1);
      // a size of -1 makes the routine only write the optimal size to the first
      // element of the workspace
      Value lwork = allocateStackSlot(body, blasIntType, -1);
      Value optimalWorkSize = LLVM::AllocaOp::create(
          body, LLVM::LLVMPointerType::get(body.getContext()), llvmElementType,
          body.constant(body.getI64Type(), 1));

      SmallVector<JITCallArg> trailingArgs = {lwork};
      Value rwork;
      if (complexType) {
        // the size of `rwork` is fixed to 2 * n
        Value rworkSize = LLVM::MulOp::create(
            body, LLVM::LoadOp::create(body, blasIntType, body.arg(n)),
            body.constant(blasIntType, 2));
        rwork = allocateWorkspace(body, realType, rworkSize);
        trailingArgs.push_back(rwork);
      }
      trailingArgs.append({info, charLen, charLen});

      SmallVector<JITCallArg> queryArgs(args);
      queryArgs.push_back(optimalWorkSize);
      llvm::append_range(queryArgs, trailingArgs);
      body.call("enzymexla_lapack_" + fn, queryArgs);

      // for complex matrices, the size is the real part of the element
      Value workSize = LLVM::FPToSIOp::create(
          body, blasIntType,
          LLVM::LoadOp::create(body, realType, optimalWorkSize));
      LLVM::StoreOp::create(body, workSize, lwork);
      Value work = allocateWorkspace(body, elementType, workSize);

      SmallVector<JITCallArg> computeArgs(args);
      computeArgs.push_back(work);
      llvm::append_range(computeArgs, trailingArgs);
      body.call("enzymexla_lapack_" + fn, computeArgs);

      body.call("free", {work});
      if (rwork)
        body.call("free", {rwork});
    });

    SmallVector<Value> results = jit.create(outputs);
    // `info` comes back as a LAPACK int, which can differ from the op's type
    Value infoResult = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getInfo().getType(), results.pop_back_val());
    Value rightEigenvectors = results.pop_back_val();
    Value leftEigenvectors = results.pop_back_val();
    Value eigenvalues = results[0];
    if (!complexType)
      eigenvalues = stablehlo::ComplexOp::create(rewriter, op.getLoc(),
                                                 op.getEigenvalues().getType(),
                                                 results[0], results[1]);

    auto eigenvectorsType = op.getRightEigenvectors().getType();
    if (!computeLeft)
      leftEigenvectors = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), eigenvectorsType,
          cast<ElementsAttr>(makeAttr(eigenvectorsType, 0)));
    else if (!complexType)
      leftEigenvectors = geevUnpackConjugatePairs(
          rewriter, op.getLoc(), eigenvalues, leftEigenvectors);
    if (!computeRight)
      rightEigenvectors = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(), eigenvectorsType,
          cast<ElementsAttr>(makeAttr(eigenvectorsType, 0)));
    else if (!complexType)
      rightEigenvectors = geevUnpackConjugatePairs(
          rewriter, op.getLoc(), eigenvalues, rightEigenvectors);

    rewriter.replaceOp(op, ValueRange{eigenvalues, leftEigenvectors,
                                      rightEigenvectors, infoResult});
    return success();
  }

  // https://github.com/jax-ml/jax/blob/main/jax/_src/lax/linalg.py
  // (`_eig_gpu_lowering`)
  LogicalResult matchAndRewriteCUDA(enzymexla::GeevOp op,
                                    PatternRewriter &rewriter) const {
    // cuSOLVER only computes the right eigenvectors, so the left ones come from
    // their inverse, which can be inaccurate. see `geevInvertRightEigenvectors`
    bool computeLeft = op.getComputeLeftEigenvectors();
    bool computeVectors = computeLeft || op.getComputeRightEigenvectors();

    auto ctx = op->getContext();
    auto loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto infoType = cast<RankedTensorType>(op.getInfo().getType());
    auto eigenvectorsType = op.getRightEigenvectors().getType();
    auto rank = inputType.getRank();

    // the JAX kernel requires `left`, but it must be false: cuSOLVER has the
    // option in its API and is expected to support it at some point
    // TODO: use it instead of the inverse once cuSOLVER and the kernel support
    // it
    auto backendConfig = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr("left", rewriter.getBoolAttr(false)),
        rewriter.getNamedAttr("right", rewriter.getBoolAttr(computeVectors)),
    });

    // the overwritten input, the eigenvalues, the left and right eigenvectors
    // (packed if the input is real) and `info`
    SmallVector<Type> resultTypes = {
        inputType, op.getEigenvalues().getType(), inputType, inputType,
        RankedTensorType::get(infoType.getShape(), rewriter.getI32Type())};

    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, resultTypes, ValueRange{op.getInput()},
        rewriter.getStringAttr("cusolver_geev_ffi"),
        /*has_side_effect*/ nullptr,
        /*backend_config*/ backendConfig,
        /*api_version*/
        stablehlo::CustomCallApiVersionAttr::get(
            ctx, stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*calledcomputations*/ nullptr,
        /*operand_layouts*/
        getSHLOLayout(rewriter, {rank}, SmallVector<bool>(1, true), rank),
        /*result_layouts*/
        getSHLOLayout(rewriter, {rank, rank - 1, rank, rank, rank - 2},
                      SmallVector<bool>(5, true), rank),
        /*output_operand_aliases*/
        rewriter.getArrayAttr(
            {stablehlo::OutputOperandAliasAttr::get(ctx, {0}, 0, {})}),
        /*result_tilings*/ nullptr);

    Value eigenvalues = customCall.getResult(1);
    Value zeros = stablehlo::ConstantOp::create(
        rewriter, loc, eigenvectorsType,
        cast<ElementsAttr>(makeAttr(eigenvectorsType, 0)));
    Value rightEigenvectors = customCall.getResult(3);
    Value leftEigenvectors = zeros;
    if (computeLeft)
      leftEigenvectors = geevInvertRightEigenvectors(rewriter, loc, eigenvalues,
                                                     rightEigenvectors);

    if (!computeVectors)
      rightEigenvectors = zeros;
    else if (!isa<ComplexType>(inputType.getElementType()))
      rightEigenvectors = geevUnpackConjugatePairs(rewriter, loc, eigenvalues,
                                                   rightEigenvectors);

    auto info = stablehlo::ConvertOp::create(rewriter, loc, infoType,
                                             customCall.getResult(4));
    rewriter.replaceOp(
        op, ValueRange{eigenvalues, leftEigenvectors, rightEigenvectors, info});
    return success();
  }
};

static WalkResult checkLapackOp(Operation *op) {
  if (isa<enzymexla::GeqrfOp, enzymexla::GeqrtOp, enzymexla::OrgqrOp,
          enzymexla::OrmqrOp, enzymexla::GemqrtOp, enzymexla::GetrfOp,
          enzymexla::GetriOp, enzymexla::GesvdOp, enzymexla::GesddOp,
          enzymexla::GesvjOp, enzymexla::PotrfOp, enzymexla::GtsvOp,
          enzymexla::SyevdOp, enzymexla::HeevdOp, enzymexla::GeevOp>(op))
    return WalkResult::interrupt();
  return WalkResult::advance();
}

struct LowerEnzymeXLALapackPass
    : public enzyme::impl::LowerEnzymeXLALapackPassBase<
          LowerEnzymeXLALapackPass> {
  using Base::Base;

  void runOnOperation() override {
    Operation *op = getOperation();
    if (!op->walk(checkLapackOp).wasInterrupted()) {
      markAllAnalysesPreserved();
      return;
    }

    auto context = op->getContext();
    RewritePatternSet patterns(context);

    patterns
        .add<GeqrfOpLowering, GeqrtOpLowering, OrgqrOpLowering, OrmqrOpLowering,
             GemqrtOpLowering, GetrfOpLowering, GetriOpLowering,
             GesvdOpLowering, GesddOpLowering, GesvjOpLowering, PotrfOpLowering,
             GtsvOpLowering, SyevdOpLowering, HeevdOpLowering, GeevOpLowering>(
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
              enzymexla::GesvjOp, enzymexla::PotrfOp, enzymexla::GtsvOp,
              enzymexla::SyevdOp, enzymexla::HeevdOp, enzymexla::GeevOp>(op)) {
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
