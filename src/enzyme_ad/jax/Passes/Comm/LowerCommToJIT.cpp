#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"

#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Ops.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h"
#include "src/enzyme_ad/jax/Passes/Comm/TypeConversion.h"
#include "src/enzyme_ad/jax/Passes/JITCallOpBuilder.h"
#include "src/enzyme_ad/jax/Passes/JITCallOrdering.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"

#define DEBUG_TYPE "lower-comm-to-jit"

namespace mlir::comm {
#define GEN_PASS_DEF_LOWERCOMMTOJITPASS
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h.inc"
} // namespace mlir::comm

using namespace mlir;
using namespace mlir::enzyme;

const char *convertMlirTypeToMpiDatatypeName(Type type,
                                             bool allow_cast = false) {
  // case ffi::DataType::INVALID: return nullptr;
  if (type.isInteger(1)) /*ffi::DataType::PRED:*/
    return "MPI_C_BOOL";
  // case ffi::DataType::S1: return nullptr;
  // case ffi::DataType::S2: return nullptr;
  // case ffi::DataType::S4: return nullptr;
  if (type.isInteger(8)) /*ffi::DataType::S8:*/
    return "MPI_INT8_T";
  if (type.isInteger(16)) /*ffi::DataType::S16:*/
    return "MPI_INT16_T";
  if (type.isInteger(32)) /*ffi::DataType::S32:*/
    return "MPI_INT32_T";
  if (type.isInteger(64)) /*ffi::DataType::S64:*/
    return "MPI_INT64_T";
  // case ffi::DataType::U1: return nullptr;
  // case ffi::DataType::U2: return nullptr;
  // case ffi::DataType::U4: return nullptr;
  if (type.isUnsignedInteger(8)) /*ffi::DataType::U8:*/
    return "MPI_UINT8_T";
  if (type.isUnsignedInteger(16)) /*ffi::DataType::U16:*/
    return "MPI_UINT16_T";
  if (type.isUnsignedInteger(32)) /*ffi::DataType::U32:*/
    return "MPI_UINT32_T";
  if (type.isUnsignedInteger(64)) /*ffi::DataType::U64:*/
    return "MPI_UINT64_T";
  if (type.isFloat(16)) /*ffi::DataType::F16:*/
    return (allow_cast ? "MPI_UINT16_T" : nullptr);
  if (type.isF32()) /*ffi::DataType::F32:*/
    return "MPI_FLOAT";
  if (type.isF64()) /*ffi::DataType::F64:*/
    return "MPI_DOUBLE";
  if (type.isBF16()) /*ffi::DataType::BF16:*/
    return (allow_cast ? "MPI_UINT16_T" : nullptr);
  if (auto complex_type = dyn_cast<ComplexType>(type)) {
    if (complex_type.getElementType().isF32()) /*ffi::DataType::C64:*/
      return "MPI_C_FLOAT_COMPLEX";
    if (complex_type.getElementType().isF64()) /*ffi::DataType::C128:*/
      return "MPI_C_DOUBLE_COMPLEX";
    else
      return nullptr;
  }
  // case ffi::DataType::TOKEN: return nullptr;
  //   if (type) /*ffi::DataType::F8E5M2:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E4M3:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E4M3FN:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E4M3B11FNUZ:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E5M2FNUZ:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E4M3FNUZ:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  //   if (type) /*ffi::DataType::F8E3M4:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  // case ffi::DataType::F4E2M1FN: return nullptr;
  //   if (isa<>(type)) /*ffi::DataType::F8E8M0FNU:*/
  //     return (allow_cast ? "MPI_UINT8_T" : nullptr);
  else
    return nullptr;
}

// Marks comm-related JIT wrappers -- for fuse-jit
static constexpr llvm::StringLiteral kCommWrapperAttrName = "enzymexla.comm";

// MPI constants like `MPI_STATUS_IGNORE` are macros, not linkable symbols, and
// their value may be null (e.g. in Open MPI), which the JIT linker rejects as
// an unresolved symbol. So we embed their value instead of taking the address
// of an external global.
static Value createMpiPtrConstant(OpBuilder &builder, Location loc,
                                  void *value) {
  auto addr = LLVM::ConstantOp::create(
      builder, loc, builder.getI64Type(),
      builder.getI64IntegerAttr(reinterpret_cast<int64_t>(value)));
  return LLVM::IntToPtrOp::create(
      builder, loc, LLVM::LLVMPointerType::get(builder.getContext()),
      addr.getResult());
}

// void *convertMlirTypeToMpiDatatype(Type type, bool allow_cast = false) {
//   const char *name = convertMlirTypeToMpiDatatypeName(type, allow_cast);
//   return nullptr;

//   auto dt = reinterpret_cast<MPI_Datatype>(EnzymeJaXLookupSymbol(name));
//   if (dt == nullptr) {
//     return ffi::Error::Internal(
//         absl::StrFormat("MPI: symbol `%s` not found", name));
//   }

//   return dt;
// }

// The NCCL and CUDA headers are not included, so that these lowerings are
// available in every build. NCCL's `ncclResult_t`, `ncclDataType_t` and
// `ncclRedOp_t` are C enums, i.e. `int`-sized in the NCCL ABI.
using ncclResult_t = int32_t;
using ncclDataType_t = int32_t;
using ncclRedOp_t = int32_t;

namespace {
// Values of NCCL's `ncclDataType_t`, which are part of the NCCL ABI.
enum NcclDataType : ncclDataType_t {
  ncclInt8 = 0, // aka ncclChar
  ncclUint8 = 1,
  ncclInt32 = 2, // aka ncclInt
  ncclUint32 = 3,
  ncclInt64 = 4,
  ncclUint64 = 5,
  ncclFloat16 = 6, // aka ncclHalf
  ncclFloat32 = 7, // aka ncclFloat
  ncclFloat64 = 8, // aka ncclDouble
  ncclBfloat16 = 9,
  ncclFloat8e4m3 = 10,
  ncclFloat8e5m2 = 11,
};
} // namespace

static llvm::Expected<ncclDataType_t> convertMlirTypeToNcclDatatype(Type type) {
  if (type.isInteger(8)) /*ffi::DataType::S8:*/
    return ncclInt8;
  if (type.isInteger(32)) /*ffi::DataType::S32:*/
    return ncclInt32;
  if (type.isInteger(64)) /*ffi::DataType::S64:*/
    return ncclInt64;
  if (type.isUnsignedInteger(8)) /*ffi::DataType::U8:*/
    return ncclUint8;
  if (type.isUnsignedInteger(32)) /*ffi::DataType::U32:*/
    return ncclUint32;
  if (type.isUnsignedInteger(64)) /*ffi::DataType::U64:*/
    return ncclUint64;
  if (type.isFloat(16)) /*ffi::DataType::F16:*/
    return ncclFloat16;
  if (type.isF32()) /*ffi::DataType::F32:*/
    return ncclFloat32;
  if (type.isF64()) /*ffi::DataType::F64:*/
    return ncclFloat64;
  if (type.isBF16()) /*ffi::DataType::BF16:*/
    return ncclBfloat16;
  if (type.isF8E5M2()) /*ffi::DataType::F8E5M2:*/
    return ncclFloat8e5m2;
  if (isa<Float8E4M3Type>(type)) /*ffi::DataType::F8E4M3:*/
    return ncclFloat8e4m3;

  std::string type_name;
  llvm::raw_string_ostream ostream(type_name);
  type.print(ostream);
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "type has no equivalent in NCCL: %s",
                                 type_name.c_str());
}

/// `NcclRedOpEnum` mirrors NCCL's `ncclRedOp_t`, so its value is the NCCL one.
static ncclRedOp_t convertCommNcclRedOpEnumToNcclRedOp(comm::NcclRedOpEnum op) {
  return static_cast<ncclRedOp_t>(op);
}

struct LowerCommMpiConstantOpToJIT
    : public OpConversionPattern<comm::MpiConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();

    auto restype = converter->convertType(op.getResult().getType());
    if (restype == nullptr)
      return failure();

    llvm::StringRef name;
    auto value_attr = op.getValue();
    if (auto attr = dyn_cast<comm::MpiCommAttr>(value_attr)) {
      name = comm::stringifyMpiCommEnum(attr.getValue());
    } else if (auto attr = dyn_cast<comm::MpiOpAttr>(value_attr)) {
      name = comm::stringifyMpiOpEnum(attr.getValue());
    } else {
      return op.emitOpError("unsupported attribute type");
    }

    auto value = lookupSymbol(name.data());
    if (auto err = value.takeError())
      return op.emitOpError(toString(std::move(err)));

    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
        op, restype,
        cast<ElementsAttr>(
            makeAttr(RankedTensorType::get({}, rewriter.getIntegerType(64)),
                     reinterpret_cast<int64_t>(value.get()))));

    return success();
  }
};

struct LowerCommMpiCommRankOpToJIT
    : public OpConversionPattern<comm::MpiCommRankOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Comm_rank";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name,
                         /*sideEffectFree=*/true);
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand rank = jit.out(RankedTensorType::get({}, type_i32), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {comm_ptr, rank}, type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiCommSizeOpToJIT
    : public OpConversionPattern<comm::MpiCommSizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Comm_size";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name,
                         /*sideEffectFree=*/true);
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand size = jit.out(RankedTensorType::get({}, type_i32), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {comm_ptr, size}, type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiCommSplitOpToJIT
    : public OpConversionPattern<comm::MpiCommSplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Comm_split";
    auto type_i32 = rewriter.getI32Type();
    auto type_i64 = rewriter.getI64Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand color = jit.in(adaptor.getColor());
    JITOperand key = jit.in(adaptor.getKey());
    JITOperand newcomm = jit.out(RankedTensorType::get({}, type_i64), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      Value color_val = LLVM::LoadOp::create(body, type_i32, body.arg(color));
      Value key_val = LLVM::LoadOp::create(body, type_i32, body.arg(key));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {comm_ptr, color_val, key_val, newcomm},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiBarrierOpToJIT
    : public OpConversionPattern<comm::MpiBarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Barrier";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {comm_ptr}, type_i32);
    });

    jit.create();
    rewriter.eraseOp(op);

    return success();
  }
};

struct LowerCommMpiSendOpToJIT : public OpConversionPattern<comm::MpiSendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiSendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Send";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getBuffer().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError(
          "support for dynamic buffer shape is not implemented yet");

    // TODO can we pass `datatype` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/true);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.in(adaptor.getBuffer());
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand dest = jit.in(adaptor.getDest());
    JITOperand tag = jit.in(adaptor.getTag());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value dest_val = LLVM::LoadOp::create(body, type_i32, body.arg(dest));
      Value tag_val = LLVM::LoadOp::create(body, type_i32, body.arg(tag));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count_val, datatype_ptr, dest_val, tag_val, comm_ptr},
                type_i32);
    });

    jit.create();
    rewriter.eraseOp(op);

    return success();
  }
};

struct LowerCommMpiIsendOpToJIT : public OpConversionPattern<comm::MpiIsendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiIsendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Isend";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getBuffer().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError(
          "support for dynamic buffer shape is not implemented yet");

    // `MPI_Request` width is implementation-defined, so let the type converter
    // pick it
    auto type_tensor_request = cast<RankedTensorType>(
        getTypeConverter()->convertType(op.getRequest().getType()));

    // TODO can we pass `datatype` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/true);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    // MPI only reads the buffer, but the result keeps it alive until the wait
    JITOperand buffer = jit.inout(adaptor.getBuffer());
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand dest = jit.in(adaptor.getDest());
    JITOperand tag = jit.in(adaptor.getTag());
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand request = jit.out(type_tensor_request, -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value dest_val = LLVM::LoadOp::create(body, type_i32, body.arg(dest));
      Value tag_val = LLVM::LoadOp::create(body, type_i32, body.arg(tag));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count_val, datatype_ptr, dest_val, tag_val, comm_ptr,
                 request},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiRecvOpToJIT : public OpConversionPattern<comm::MpiRecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiRecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Recv";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto status_ignore_val = lookupSymbol("MPI_STATUS_IGNORE");
    if (auto err = status_ignore_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    auto type_buffer = cast<RankedTensorType>(op.getResult().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError("dynamic buffer shape is not supported");

    // TODO can we pass `datatype` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/true);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.out(type_buffer, 0);
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand src = jit.in(adaptor.getSource());
    JITOperand tag = jit.in(adaptor.getTag());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value src_val = LLVM::LoadOp::create(body, type_i32, body.arg(src));
      Value tag_val = LLVM::LoadOp::create(body, type_i32, body.arg(tag));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // we are ignoring `MPI_Status` argument for now
      Value status_ptr =
          createMpiPtrConstant(body, op.getLoc(), status_ignore_val.get());
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count_val, datatype_ptr, src_val, tag_val, comm_ptr,
                 status_ptr},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiIrecvOpToJIT : public OpConversionPattern<comm::MpiIrecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiIrecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Irecv";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getBuffer().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError("dynamic buffer shape is not supported");

    // `MPI_Request` width is implementation-defined, so let the type converter
    // pick it
    auto type_tensor_request = cast<RankedTensorType>(
        getTypeConverter()->convertType(op.getRequest().getType()));

    // TODO can we pass `datatype` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/true);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.out(type_buffer, 0);
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand src = jit.in(adaptor.getSource());
    JITOperand tag = jit.in(adaptor.getTag());
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand request = jit.out(type_tensor_request, -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      // MPI still uses the buffer after the call returns
      body.setArgAttr(buffer, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                      nullptr);
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value src_val = LLVM::LoadOp::create(body, type_i32, body.arg(src));
      Value tag_val = LLVM::LoadOp::create(body, type_i32, body.arg(tag));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count_val, datatype_ptr, src_val, tag_val, comm_ptr,
                 request},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiWaitOpToJIT : public OpConversionPattern<comm::MpiWaitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Wait";
    auto type_i32 = rewriter.getI32Type();

    auto status_ignore_val = lookupSymbol("MPI_STATUS_IGNORE");
    if (auto err = status_ignore_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand request = jit.inout(adaptor.getRequest());
    JITOperand buffer = jit.inout(adaptor.getBuffer());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      // we are ignoring `MPI_Status` argument for now
      Value status_ptr =
          createMpiPtrConstant(body, op.getLoc(), status_ignore_val.get());
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {request, status_ptr}, type_i32);

      // prevent JITCallOp canonicalizers and MarkFuncMemoryEffectsPass from
      // optimizing away the buffer argument
      LLVM::InlineAsmOp::create(
          body, op.getLoc(), /*resultTypes=*/TypeRange(),
          /*operands=*/ValueRange{body.arg(buffer)}, /*asm_string=*/"",
          /*constraints=*/"r,~{memory}", /*has_side_effects=*/true,
          /*is_align_stack=*/false, LLVM::TailCallKind::None,
          /*convergent=*/false, /*asm_dialect=*/LLVM::AsmDialectAttr(),
          /*operand_attrs=*/ArrayAttr());
    });

    rewriter.replaceOp(op, jit.create({buffer}));

    return success();
  }
};

struct LowerCommMpiWaitallOpToJIT
    : public OpConversionPattern<comm::MpiWaitallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiWaitallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Waitall";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    // the C ABI expects a contiguous `MPI_Request[]`, so array elements must
    // have the width of `MPI_Request` in the target MPI implementation
    auto type_request =
        cast<RankedTensorType>(
            getTypeConverter()->convertType(op.getRequests().front().getType()))
            .getElementType();

    int32_t num_requests = op.getRequests().size();

    auto statuses_ignore_val = lookupSymbol("MPI_STATUSES_IGNORE");
    if (auto err = statuses_ignore_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name + "_" +
                             std::to_string(num_requests));
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    SmallVector<JITOperand> requests, buffers;
    for (Value request : adaptor.getRequests())
      requests.push_back(jit.in(request));
    for (Value buffer : adaptor.getBuffers())
      buffers.push_back(jit.inout(buffer));

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count = body.constant(type_i32, num_requests);
      Value array_of_requests = LLVM::AllocaOp::create(
          body, op.getLoc(), type_ptr, type_request, count);
      for (auto [i, request] : llvm::enumerate(requests)) {
        Value request_val =
            LLVM::LoadOp::create(body, type_request, body.arg(request));
        Value slot = LLVM::GEPOp::create(
            body, op.getLoc(), type_ptr, type_request, array_of_requests,
            ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(i)});
        LLVM::StoreOp::create(body, op.getLoc(), request_val, slot);
      }

      // we are ignoring `MPI_Status` argument for now
      Value status_ptr =
          createMpiPtrConstant(body, op.getLoc(), statuses_ignore_val.get());
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {count, array_of_requests, status_ptr},
                type_i32);

      // report each buffer as read and written, as in `MPI_Wait`
      for (JITOperand buffer : buffers)
        LLVM::InlineAsmOp::create(
            body, op.getLoc(), /*resultTypes=*/TypeRange(),
            /*operands=*/ValueRange{body.arg(buffer)}, /*asm_string=*/"",
            /*constraints=*/"r,~{memory}", /*has_side_effects=*/true,
            /*is_align_stack=*/false, LLVM::TailCallKind::None,
            /*convergent=*/false, /*asm_dialect=*/LLVM::AsmDialectAttr(),
            /*operand_attrs=*/ArrayAttr());
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiAllreduceOpToJIT
    : public OpConversionPattern<comm::MpiAllreduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiAllreduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Allreduce";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getResult().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError("dynamic buffer shape is not supported");

    // TODO can we pass `datatype` and `op` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/false);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    auto mpi_op_name =
        comm::stringifyMpiOpEnum(adaptor.getReduceOp().getValue());
    auto mpi_op_val = lookupSymbol(mpi_op_name.data());
    if (auto err = mpi_op_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand sendbuf = jit.in(adaptor.getSendbuf());
    JITOperand recvbuf = jit.out(type_buffer, 0);
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand mpi_op = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(mpi_op_val.get()))));
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value mpi_op_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(mpi_op));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(
          function_name,
          {sendbuf, recvbuf, count_val, datatype_ptr, mpi_op_ptr, comm_ptr},
          type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

// TODO make it in-place? only root should write to recvbuf
struct LowerCommMpiReduceOpToJIT
    : public OpConversionPattern<comm::MpiReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Reduce";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getResult().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError("dynamic buffer shape is not supported");

    // TODO can we pass `datatype` and `op` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/false);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    auto mpi_op_name =
        comm::stringifyMpiOpEnum(adaptor.getReduceOp().getValue());
    auto mpi_op_val = lookupSymbol(mpi_op_name.data());
    if (auto err = mpi_op_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand sendbuf = jit.in(adaptor.getSendbuf());
    // `MPI_Reduce` only writes `recvbuf` on `root`, so the other ranks keep
    // these zeros
    JITOperand recvbuf = jit.out(type_buffer, 0);
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand mpi_op = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(mpi_op_val.get()))));
    JITOperand root = jit.in(adaptor.getRoot());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value mpi_op_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(mpi_op));
      Value root_val = LLVM::LoadOp::create(body, type_i32, body.arg(root));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {sendbuf, recvbuf, count_val, datatype_ptr, mpi_op_ptr,
                 root_val, comm_ptr},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommMpiBcastOpToJIT : public OpConversionPattern<comm::MpiBcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "MPI_Bcast";
    auto type_i32 = rewriter.getI32Type();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());

    auto type_buffer = cast<RankedTensorType>(op.getResult().getType());
    if (!type_buffer.hasStaticShape())
      return op.emitOpError("dynamic buffer shape is not supported");

    // TODO can we pass `datatype` as attribute?
    auto datatype_name =
        convertMlirTypeToMpiDatatypeName(type_buffer.getElementType(),
                                         /*allow_cast=*/true);
    auto datatype_val = lookupSymbol(datatype_name);
    if (auto err = datatype_val.takeError())
      return op.emitOpError(toString(std::move(err)));

    // TODO revise if it is side effect free
    JITCallOpBuilder jit(rewriter, op.getLoc(),
                         "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.inout(adaptor.getInBuffer());
    JITOperand count = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(type_buffer.getNumElements())));
    JITOperand datatype = jit.in(stablehlo::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(
            reinterpret_cast<int64_t>(datatype_val.get()))));
    JITOperand root = jit.in(adaptor.getRoot());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value count_val = LLVM::LoadOp::create(body, type_i32, body.arg(count));
      Value datatype_ptr =
          LLVM::LoadOp::create(body, type_ptr, body.arg(datatype));
      Value root_val = LLVM::LoadOp::create(body, type_i32, body.arg(root));
      Value comm_ptr = LLVM::LoadOp::create(body, type_ptr, body.arg(comm));
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count_val, datatype_ptr, root_val, comm_ptr},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());

    return success();
  }
};

struct LowerCommNcclGetCommWorldOpToJIT
    : public OpConversionPattern<comm::NcclGetCommWorldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclGetCommWorldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto comm = lookupSymbol("Reactant_NCCL_COMM_WORLD");
    if (!comm)
      return op.emitOpError("requires a registered NCCL communicator: " +
                            toString(comm.takeError()));
    if (!comm.get())
      return op.emitOpError("registered NCCL communicator is null");

    auto resultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op.getComm().getType()));
    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
        op, resultType,
        DenseIntElementsAttr::get(resultType,
                                  reinterpret_cast<int64_t>(comm.get())));
    return success();
  }
};

// Copies the scalars `operands` from device to host memory, and returns their
// values, loaded with the given types.
// WARN This blocks the host until all the work queued on `stream` finishes, not
// only the copies.
// TODO use `@annotate_device_placement` and external stream synchronization to
// get rid of excessive synchronization (e.g. scalar and computer buffer sync).
static SmallVector<Value>
copyToHostAndSync(JITCallOpBodyBuilder &body, Location loc,
                  ArrayRef<std::pair<JITOperand, Type>> operands,
                  Value stream) {
  auto type_ptr = LLVM::LLVMPointerType::get(body.getContext());
  auto type_size_t = body.getIntegerType(sizeof(size_t) * 8);
  Value one = body.constant(body.getI32Type(), 1);

  SmallVector<Value> host_ptrs;
  for (auto [operand, type] : operands)
    host_ptrs.push_back(LLVM::AllocaOp::create(body, loc, type_ptr, type, one));

  for (auto [entry, host_ptr] : llvm::zip_equal(operands, host_ptrs)) {
    Type type = entry.second;
    size_t size = isa<LLVM::LLVMPointerType>(type)
                      ? sizeof(void *)
                      : type.getIntOrFloatBitWidth() / 8;
    // TODO error checking: currently, we ignore the int return code
    body.call("cuMemcpyAsync",
              {host_ptr, entry.first, body.constant(type_size_t, size), stream},
              body.getI32Type());
  }

  // the host scalars must be ready before they are loaded
  body.call("cuStreamSynchronize", {stream}, body.getI32Type());

  SmallVector<Value> values;
  for (auto [entry, host_ptr] : llvm::zip_equal(operands, host_ptrs))
    values.push_back(LLVM::LoadOp::create(body, loc, entry.second, host_ptr));
  return values;
}

struct LowerCommNcclCommUserRankOpToJIT
    : public OpConversionPattern<comm::NcclCommUserRankOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclCommUserRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "ncclCommUserRank";
    auto loc = op.getLoc();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
    auto type_i32 = rewriter.getI32Type();
    auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
    auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);

    JITCallOpBuilder jit(rewriter, loc, "enzymexla_jitwrap_" + function_name,
                         /*sideEffectFree=*/true);
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand rank = jit.out(RankedTensorType::get({}, type_i32), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
      Value host_rank_ptr = LLVM::AllocaOp::create(
          body, loc, type_ptr, type_i32, body.constant(type_i32, 1));
      Value host_comm =
          body.specializeOrFetch(
                  {{"comm", comm, type_ptr}},
                  [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
                    return copyToHostAndSync(body, loc, operands, stream);
                  })
              .front();

      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {host_comm, host_rank_ptr}, type_nccl_result);

      // TODO this is pretty silly - need to copy from host back to device,
      // even though the rank is something you would only ever want on the host.
      // NOTE: No synchronization needed: an async copy from pageable host
      // memory stages the source before returning, so `host_rank_ptr` may go
      // out of scope.
      body.call("cuMemcpyAsync",
                {rank, host_rank_ptr,
                 body.constant(type_size_t, sizeof(int32_t)), stream},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());
    return success();
  }
};

struct LowerCommNcclCommCountOpToJIT
    : public OpConversionPattern<comm::NcclCommCountOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclCommCountOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string function_name = "ncclCommCount";
    auto loc = op.getLoc();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
    auto type_i32 = rewriter.getI32Type();
    auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
    auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);

    JITCallOpBuilder jit(rewriter, loc, "enzymexla_jitwrap_" + function_name,
                         /*sideEffectFree=*/true);
    JITOperand comm = jit.in(adaptor.getComm());
    JITOperand count = jit.out(RankedTensorType::get({}, type_i32), -1);

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
      Value host_count_ptr = LLVM::AllocaOp::create(
          body, loc, type_ptr, type_i32, body.constant(type_i32, 1));
      Value host_comm =
          body.specializeOrFetch(
                  {{"comm", comm, type_ptr}},
                  [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
                    return copyToHostAndSync(body, loc, operands, stream);
                  })
              .front();

      // TODO error checking: currently, we ignore the int return code
      body.call(function_name, {host_comm, host_count_ptr}, type_nccl_result);

      // TODO this is pretty silly - need to copy from host back to device,
      // even though the count is only ever wanted on the host.
      // NOTE: No synchronization needed: an async copy from pageable host
      // memory stages the source before returning, so `host_count_ptr` may go
      // out of scope.
      body.call("cuMemcpyAsync",
                {count, host_count_ptr,
                 body.constant(type_size_t, sizeof(int32_t)), stream},
                type_i32);
    });

    rewriter.replaceOp(op, jit.create());
    return success();
  }
};

// Returns the NCCL datatype of the elements of `buffer`, or emits an error on
// `op` if NCCL cannot communicate it.
static FailureOr<ncclDataType_t> getNcclBufferDatatype(Operation *op,
                                                       Value buffer) {
  auto type_buffer = cast<ShapedType>(buffer.getType());
  if (!type_buffer.hasStaticShape()) {
    op->emitOpError("dynamic buffer shape is not supported");
    return failure();
  }

  auto datatype = convertMlirTypeToNcclDatatype(type_buffer.getElementType());
  if (!datatype) {
    op->emitOpError(llvm::toString(datatype.takeError()));
    return failure();
  }
  return *datatype;
}

struct LowerCommNcclSendOpToJIT : public OpConversionPattern<comm::NcclSendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclSendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<comm::NcclGroupOp>(op->getParentOp()))
      return rewriter.notifyMatchFailure(
          op, "lowered together with its enclosing comm.nccl.group");

    auto datatype = getNcclBufferDatatype(op, op.getSendbuff());
    if (failed(datatype))
      return failure();

    std::string function_name = "ncclSend";
    auto loc = op.getLoc();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
    auto type_i32 = rewriter.getI32Type();
    auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
    auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);
    auto type_nccl_datatype =
        rewriter.getIntegerType(sizeof(ncclDataType_t) * 8);
    auto type_buffer = cast<RankedTensorType>(op.getSendbuff().getType());

    JITCallOpBuilder jit(rewriter, loc, "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.in(adaptor.getSendbuff());
    JITOperand peer = jit.in(adaptor.getPeer());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
      Value count =
          body.constant(type_size_t, type_buffer.getNumElements(), "count");
      Value datatype_value =
          body.constant(type_nccl_datatype, *datatype, "datatype");
      SmallVector<Value> scalars = body.specializeOrFetch(
          {{"peer", peer, type_i32}, {"comm", comm, type_ptr}},
          [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
            return copyToHostAndSync(body, loc, operands, stream);
          });
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count, datatype_value, scalars[0], scalars[1], stream},
                type_nccl_result);
    });

    jit.create();
    rewriter.eraseOp(op);
    return success();
  }
};

struct LowerCommNcclRecvOpToJIT : public OpConversionPattern<comm::NcclRecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclRecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<comm::NcclGroupOp>(op->getParentOp()))
      return rewriter.notifyMatchFailure(
          op, "lowered together with its enclosing comm.nccl.group");

    auto datatype = getNcclBufferDatatype(op, op.getRecvbuff());
    if (failed(datatype))
      return failure();

    std::string function_name = "ncclRecv";
    auto loc = op.getLoc();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
    auto type_i32 = rewriter.getI32Type();
    auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
    auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);
    auto type_nccl_datatype =
        rewriter.getIntegerType(sizeof(ncclDataType_t) * 8);
    auto type_buffer = cast<RankedTensorType>(op.getRecvbuff().getType());

    JITCallOpBuilder jit(rewriter, loc, "enzymexla_jitwrap_" + function_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());
    JITOperand buffer = jit.out(type_buffer, 0);
    JITOperand peer = jit.in(adaptor.getPeer());
    JITOperand comm = jit.in(adaptor.getComm());

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
      Value count =
          body.constant(type_size_t, type_buffer.getNumElements(), "count");
      Value datatype_value =
          body.constant(type_nccl_datatype, *datatype, "datatype");
      SmallVector<Value> scalars = body.specializeOrFetch(
          {{"peer", peer, type_i32}, {"comm", comm, type_ptr}},
          [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
            return copyToHostAndSync(body, loc, operands, stream);
          });
      // TODO error checking: currently, we ignore the int return code
      body.call(function_name,
                {buffer, count, datatype_value, scalars[0], scalars[1], stream},
                type_nccl_result);
    });

    rewriter.replaceOp(op, jit.create());
    return success();
  }
};

struct LowerCommNcclGroupOpToJIT
    : public OpConversionPattern<comm::NcclGroupOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The wrapper hard-codes the sequence of member ops, so we encode it
    // in its name.
    std::string wrapper_name = "enzymexla_jitwrap_ncclGroup";
    for (Operation &member : op.getBody()->without_terminator()) {
      if (!isa<comm::NcclSendOp, comm::NcclRecvOp>(member))
        return rewriter.notifyMatchFailure(
            &member, "only comm.nccl.send and comm.nccl.recv can be lowered "
                     "inside comm.nccl.group");
      wrapper_name += isa<comm::NcclSendOp>(member) ? "_Send" : "_Recv";
    }

    auto loc = op.getLoc();
    auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
    auto type_i32 = rewriter.getI32Type();
    auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
    auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);
    auto type_nccl_datatype =
        rewriter.getIntegerType(sizeof(ncclDataType_t) * 8);

    JITCallOpBuilder jit(rewriter, loc, wrapper_name);
    jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());

    SmallVector<JITOperand> buffers;
    SmallVector<int64_t> counts;
    SmallVector<ncclDataType_t> datatypes;
    // peer and communicator of each member
    SmallVector<std::tuple<std::string, JITOperand, Type>> peersAndComms;
    DenseMap<Value, JITOperand> recvOperands;
    for (auto [i, member] :
         llvm::enumerate(op.getBody()->without_terminator())) {
      SmallVector<Value> remapped;
      if (failed(rewriter.getRemappedValues(member.getOperands(), remapped)))
        return rewriter.notifyMatchFailure(
            &member, "failed to remap operands of group member");

      auto recv = dyn_cast<comm::NcclRecvOp>(member);
      Value buffer = recv ? recv.getRecvbuff()
                          : cast<comm::NcclSendOp>(member).getSendbuff();
      auto datatype = getNcclBufferDatatype(op, buffer);
      if (failed(datatype))
        return failure();

      // the last operands of both ops are the peer and the communicator
      ValueRange peerAndComm = ArrayRef(remapped).take_back(2);
      auto type_buffer = cast<RankedTensorType>(buffer.getType());
      buffers.push_back(recv ? jit.out(type_buffer, 0) : jit.in(remapped[0]));
      counts.push_back(type_buffer.getNumElements());
      datatypes.push_back(*datatype);
      peersAndComms.push_back(
          {std::to_string(i) + ".peer", jit.in(peerAndComm[0]), type_i32});
      peersAndComms.push_back(
          {std::to_string(i) + ".comm", jit.in(peerAndComm[1]), type_ptr});
      if (recv)
        recvOperands[buffer] = buffers.back();
    }

    SmallVector<JITOperand> yielded;
    auto yield = cast<comm::NcclYieldOp>(op.getBody()->getTerminator());
    for (Value value : yield.getValues()) {
      auto it = recvOperands.find(value);
      if (it == recvOperands.end())
        return rewriter.notifyMatchFailure(
            op, "expected comm.nccl.group to yield only results of "
                "comm.nccl.recv ops in its body");
      yielded.push_back(it->second);
    }

    jit.body([&](JITCallOpBodyBuilder &body) {
      // TODO used by FuseJIT, to be removed
      body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
      Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
      // count and datatype of each member
      SmallVector<Value> constants;
      for (size_t i = 0; i < counts.size(); ++i) {
        std::string prefix = std::to_string(i);
        constants.push_back(
            body.constant(type_size_t, counts[i], prefix + ".count"));
        constants.push_back(body.constant(type_nccl_datatype, datatypes[i],
                                          prefix + ".datatype"));
      }
      // this happens before `ncclGroupStart` so the group only contains NCCL
      // calls
      SmallVector<Value> scalars = body.specializeOrFetch(
          peersAndComms, [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
            return copyToHostAndSync(body, loc, operands, stream);
          });

      // TODO error checking: currently, we ignore the int return codes
      body.call("ncclGroupStart", {}, type_nccl_result);
      for (auto [i, member] :
           llvm::enumerate(op.getBody()->without_terminator()))
        body.call(isa<comm::NcclSendOp>(member) ? "ncclSend" : "ncclRecv",
                  {buffers[i], constants[2 * i], constants[2 * i + 1],
                   scalars[2 * i], scalars[2 * i + 1], stream},
                  type_nccl_result);
      body.call("ncclGroupEnd", {}, type_nccl_result);
    });

    rewriter.replaceOp(op, jit.create(yielded));
    return success();
  }
};

// Lowers the NCCL collective given by `functionName`. The operands follow the
// order of the NCCL signatures:
//   (sendbuff, recvbuff, count, datatype, [reduceOp], [root], comm, stream)
// `reduceOp` and `root` must be set only if the NCCL function takes them.
// If `inPlace` is set, `sendbuff` is also the receive buffer.
static LogicalResult
lowerNcclCollective(Operation *op, Value sendbuff, bool inPlace,
                    std::optional<comm::NcclRedOpEnum> reduceOp, Value root,
                    Value comm, StringRef functionName,
                    ConversionPatternRewriter &rewriter) {
  auto loc = op->getLoc();
  auto type_ptr = LLVM::LLVMPointerType::get(op->getContext());
  auto type_i32 = rewriter.getI32Type();
  auto type_size_t = rewriter.getIntegerType(sizeof(size_t) * 8);
  auto type_nccl_result = rewriter.getIntegerType(sizeof(ncclResult_t) * 8);
  auto type_nccl_datatype = rewriter.getIntegerType(sizeof(ncclDataType_t) * 8);
  auto type_nccl_redop = rewriter.getIntegerType(sizeof(ncclRedOp_t) * 8);

  auto datatype = getNcclBufferDatatype(op, sendbuff);
  if (failed(datatype))
    return failure();
  auto type_buffer = cast<RankedTensorType>(sendbuff.getType());

  JITCallOpBuilder jit(rewriter, loc,
                       "enzymexla_jitwrap_" + functionName.str());
  jit.setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());

  JITOperand send = inPlace ? jit.inout(sendbuff) : jit.in(sendbuff);
  JITOperand recv = inPlace ? send : jit.out(type_buffer, 0);
  SmallVector<std::tuple<std::string, JITOperand, Type>> scalars;
  if (root)
    scalars.push_back({"root", jit.in(root), type_i32});
  scalars.push_back({"comm", jit.in(comm), type_ptr});

  jit.body([&](JITCallOpBodyBuilder &body) {
    // TODO used by FuseJIT, to be removed
    body.setWrapperAttr(kCommWrapperAttrName, rewriter.getUnitAttr());
    Value stream = enzymexla::GetStreamOp::create(body, loc, type_ptr);
    SmallVector<JITCallArg> args{send, recv};
    args.push_back(
        body.constant(type_size_t, type_buffer.getNumElements(), "count"));
    args.push_back(body.constant(type_nccl_datatype, *datatype, "datatype"));
    if (reduceOp)
      args.push_back(body.constant(
          type_nccl_redop, convertCommNcclRedOpEnumToNcclRedOp(*reduceOp),
          "redop"));
    llvm::append_range(
        args, body.specializeOrFetch(
                  scalars, [&](ArrayRef<std::pair<JITOperand, Type>> operands) {
                    return copyToHostAndSync(body, loc, operands, stream);
                  }));
    args.push_back(stream);
    // TODO error checking: currently, we ignore the int return code
    body.call(functionName, args, type_nccl_result);
  });

  SmallVector<Value> results = jit.create();
  // NcclBarrierOp has no results
  if (op->getNumResults() == 0)
    rewriter.eraseOp(op);
  // NcclAllReduce/Reduce/BroadcastOp do have results
  else
    rewriter.replaceOp(op, results);
  return success();
}

struct LowerCommNcclAllReduceOpToJIT
    : public OpConversionPattern<comm::NcclAllReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclAllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return lowerNcclCollective(op, adaptor.getSendbuf(), /*inPlace=*/true,
                               op.getReduceOp().getValue(), /*root=*/nullptr,
                               adaptor.getComm(), "ncclAllReduce", rewriter);
  }
};

struct LowerCommNcclReduceOpToJIT
    : public OpConversionPattern<comm::NcclReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // `ncclReduce` only writes the receive buffer on `root`, so the other ranks
    // keep the zeros it is initialized with
    return lowerNcclCollective(op, adaptor.getSendbuff(), /*inPlace=*/false,
                               op.getReduceOp().getValue(), adaptor.getRoot(),
                               adaptor.getComm(), "ncclReduce", rewriter);
  }
};

struct LowerCommNcclBroadcastOpToJIT
    : public OpConversionPattern<comm::NcclBroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclBroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return lowerNcclCollective(op, adaptor.getSendbuff(), /*inPlace=*/true,
                               std::nullopt, adaptor.getRoot(),
                               adaptor.getComm(), "ncclBroadcast", rewriter);
  }
};

// NCCL has no barrier, so this is built from an in-place allreduce on a
// single-element scratch buffer: no rank's allreduce can complete until every
// rank has joined.
struct LowerCommNcclBarrierOpToJIT
    : public OpConversionPattern<comm::NcclBarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::NcclBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type_tensor_i32 =
        RankedTensorType::get({}, IntegerType::get(op->getContext(), 32));
    auto scratch = stablehlo::ConstantOp::create(
        rewriter, op.getLoc(), type_tensor_i32,
        DenseIntElementsAttr::get(type_tensor_i32, ArrayRef<int32_t>{0}));

    return lowerNcclCollective(op, scratch, /*inPlace=*/true,
                               comm::NcclRedOpEnum::ncclSum, /*root=*/nullptr,
                               adaptor.getComm(), "ncclAllReduce", rewriter);
  }
};

struct LowerCommToJITPass
    : public mlir::comm::impl::LowerCommToJITPassBase<LowerCommToJITPass> {
  using Base::Base;

  void runOnOperation() override {
    auto *context = getOperation()->getContext();

    ConversionTarget target(*context);
    target.addLegalDialect<stablehlo::StablehloDialect>();
    target.addLegalDialect<mlir::enzymexla::EnzymeXLADialect>();
    target.addLegalDialect<mlir::LLVM::LLVMDialect>();
    target.addIllegalDialect<comm::CommDialect>();

    if (mpi_request_width != 32 && mpi_request_width != 64) {
      getOperation()->emitError("unsupported mpi_request_width: ")
          << mpi_request_width << " (expected 32 or 64)";
      return signalPassFailure();
    }

    comm::StablehloTypeConverter converter(mpi_request_width);

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return converter.isSignatureLegal(op.getFunctionType());
    });
    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp op) {
      return converter.isSignatureLegal(op.getCalleeType());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return converter.isLegal(op.getOperandTypes());
    });

    // lower comm.mpi ops to stablehlo.custom_call ops
    RewritePatternSet patterns(context);

    mlir::populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, converter);
    mlir::populateCallOpTypeConversionPattern(patterns, converter);
    mlir::populateReturnOpTypeConversionPattern(patterns, converter);

    patterns.add<LowerCommMpiConstantOpToJIT, LowerCommMpiCommRankOpToJIT,
                 LowerCommMpiCommSizeOpToJIT, LowerCommMpiCommSplitOpToJIT,
                 LowerCommMpiBarrierOpToJIT, LowerCommMpiSendOpToJIT,
                 LowerCommMpiIsendOpToJIT, LowerCommMpiRecvOpToJIT,
                 LowerCommMpiIrecvOpToJIT, LowerCommMpiWaitOpToJIT,
                 LowerCommMpiWaitallOpToJIT, LowerCommMpiAllreduceOpToJIT,
                 LowerCommMpiReduceOpToJIT, LowerCommMpiBcastOpToJIT>(converter,
                                                                      context);

    // TODO enable LowerCommNcclBarrierOpToJIT once tested
    patterns
        .add<LowerCommNcclGetCommWorldOpToJIT, LowerCommNcclGroupOpToJIT,
             LowerCommNcclCommUserRankOpToJIT, LowerCommNcclCommCountOpToJIT,
             LowerCommNcclSendOpToJIT, LowerCommNcclRecvOpToJIT,
             LowerCommNcclAllReduceOpToJIT, LowerCommNcclReduceOpToJIT,
             LowerCommNcclBroadcastOpToJIT, LowerCommNcclBarrierOpToJIT>(
            converter, context);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};
