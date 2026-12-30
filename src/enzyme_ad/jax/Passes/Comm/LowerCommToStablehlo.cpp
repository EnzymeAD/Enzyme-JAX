#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Transforms/DialectConversion.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Ops.h"
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h"
#include "src/enzyme_ad/jax/Passes/Comm/TypeConversion.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::comm {
#define GEN_PASS_DEF_LOWERCOMMTOSTABLEHLOPASS
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h.inc"
} // namespace mlir::comm

using namespace mlir;
using namespace mlir::enzyme;

struct LowerCommMpiConstantOpToStablehlo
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
      return rewriter.notifyMatchFailure(
          op, "MPI constant is not a valid attribute");
    }

    auto value = lookupSymbol(name.data());
    if (auto err = value.takeError())
      return rewriter.notifyMatchFailure(op, toString(std::move(err)));

    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
        op, restype,
        cast<ElementsAttr>(
            makeAttr(restype, reinterpret_cast<int64_t>(value.get()))));

    return success();
  }
};

struct LowerCommMpiCommRankOpToStablehlo
    : public OpConversionPattern<comm::MpiCommRankOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();

    SmallVector<Type> converted_res_types;
    if (failed(converter->convertTypes(op->getResultTypes(),
                                       converted_res_types))) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types, ValueRange{adaptor.getComm()},
        rewriter.getStringAttr("MpiCommRank"),
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiCommSizeOpToStablehlo
    : public OpConversionPattern<comm::MpiCommSizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();

    SmallVector<Type> converted_res_types;
    if (failed(converter->convertTypes(op->getResultTypes(),
                                       converted_res_types))) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types, ValueRange{adaptor.getComm()},
        rewriter.getStringAttr("MpiCommSize"),
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiCommSplitOpToStablehlo
    : public OpConversionPattern<comm::MpiCommSplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();

    SmallVector<Type> converted_res_types;
    if (failed(converter->convertTypes(op->getResultTypes(),
                                       converted_res_types))) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types,
        ValueRange{adaptor.getComm(), adaptor.getColor(), adaptor.getKey()},
        rewriter.getStringAttr("MpiCommSplit"),
        /*has_side_effect=*/rewriter.getBoolAttr(false),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiBarrierOpToStablehlo
    : public OpConversionPattern<comm::MpiBarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, TypeRange{}, ValueRange{adaptor.getComm()},
        rewriter.getStringAttr("MpiBarrier"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiSendOpToStablehlo
    : public OpConversionPattern<comm::MpiSendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiSendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, TypeRange{},
        ValueRange{adaptor.getBuffer(), adaptor.getDest(), adaptor.getTag(),
                   adaptor.getComm()},
        rewriter.getStringAttr("MpiSend"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiIsendOpToStablehlo
    : public OpConversionPattern<comm::MpiIsendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiIsendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    // the requested buffer is converted to the buffer and its request
    auto callOp = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), converted_res_types,
        ValueRange{adaptor.getBuffer(), adaptor.getDest(), adaptor.getTag(),
                   adaptor.getComm()},
        rewriter.getStringAttr("MpiIsend"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/
        rewriter.getArrayAttr({stablehlo::OutputOperandAliasAttr::get(
            op->getContext(), {0}, 0, {})}),
        /*result_tilings*/ nullptr);
    rewriter.replaceOpWithMultiple(op, {callOp.getResults()});

    return success();
  }
};

struct LowerCommMpiRecvOpToStablehlo
    : public OpConversionPattern<comm::MpiRecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiRecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types,
        ValueRange{adaptor.getSource(), adaptor.getTag(), adaptor.getComm()},
        rewriter.getStringAttr("MpiRecv"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiIrecvOpToStablehlo
    : public OpConversionPattern<comm::MpiIrecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiIrecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    // the requested buffer is converted to the buffer and its request
    auto callOp = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), converted_res_types,
        ValueRange{adaptor.getSource(), adaptor.getTag(), adaptor.getComm()},
        rewriter.getStringAttr("MpiIrecv"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);
    rewriter.replaceOpWithMultiple(op, {callOp.getResults()});

    return success();
  }
};

struct LowerCommMpiWaitOpToStablehlo
    : public OpConversionPattern<comm::MpiWaitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiWaitOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // the requested buffer is converted to the buffer and its request
    Value buffer = adaptor.getRequested()[0];
    Value request = adaptor.getRequested()[1];
    auto aliases = rewriter.getArrayAttr(
        {stablehlo::OutputOperandAliasAttr::get(op->getContext(), {}, 0, {})});

    auto callOp = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange{request.getType()},
        ValueRange{request}, rewriter.getStringAttr("MpiWait"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/aliases,
        /*result_tilings*/ nullptr);

    // tie the buffer to the completed request, so that its uses are not
    // scheduled before the wait
    auto barrier = stablehlo::OptimizationBarrierOp::create(
        rewriter, op.getLoc(), ValueRange{buffer, callOp.getResult(0)});
    rewriter.replaceOp(op, barrier.getResults().front());

    return success();
  }
};

struct LowerCommMpiWaitallOpToStablehlo
    : public OpConversionPattern<comm::MpiWaitallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiWaitallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // each requested buffer is converted to the buffer and its request
    SmallVector<Value> buffers, requests;
    for (ValueRange requested : adaptor.getRequesteds()) {
      buffers.push_back(requested[0]);
      requests.push_back(requested[1]);
    }
    int64_t num_requests = requests.size();

    // a single result is aliased with empty `output_tuple_indices`
    SmallVector<Attribute> aliases;
    for (int64_t i = 0; i < num_requests; ++i) {
      SmallVector<int64_t> outputTupleIndices;
      if (num_requests > 1)
        outputTupleIndices.push_back(i);
      aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
          op->getContext(), outputTupleIndices, i, {}));
    }

    auto callOp = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), TypeRange(ValueRange(requests)), requests,
        rewriter.getStringAttr("MpiWaitall"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/rewriter.getArrayAttr(aliases),
        /*result_tilings*/ nullptr);

    // tie the buffers to the completed requests, so that their uses are not
    // scheduled before the wait
    SmallVector<Value> barrierOperands(buffers);
    llvm::append_range(barrierOperands, callOp.getResults());
    auto barrier = stablehlo::OptimizationBarrierOp::create(
        rewriter, op.getLoc(), barrierOperands);
    rewriter.replaceOp(op, barrier.getResults().take_front(num_requests));

    return success();
  }
};

struct LowerCommMpiAllreduceOpToStablehlo
    : public OpConversionPattern<comm::MpiAllreduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiAllreduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    auto backend_config = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr(
            "op", rewriter.getStringAttr(
                      comm::stringifyMpiOpEnum(op.getReduceOp().getValue()))),
    });

    // TODO pass attributes: reduceOp
    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types,
        ValueRange{adaptor.getSendbuf(), adaptor.getComm()},
        rewriter.getStringAttr("MpiAllreduce"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/backend_config,
        /*api_version=*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiReduceOpToStablehlo
    : public OpConversionPattern<comm::MpiReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    auto backend_config = rewriter.getDictionaryAttr({
        rewriter.getNamedAttr(
            "op", rewriter.getStringAttr(
                      comm::stringifyMpiOpEnum(op.getReduceOp().getValue()))),
    });

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types,
        ValueRange{adaptor.getSendbuf(), adaptor.getRoot(), adaptor.getComm()},
        rewriter.getStringAttr("MpiReduce"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/backend_config,
        /*api_version=*/
        stablehlo::CustomCallApiVersionAttr::get(
            rewriter.getContext(),
            mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI),
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommMpiBcastOpToStablehlo
    : public OpConversionPattern<comm::MpiBcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> converted_res_types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                converted_res_types))) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<stablehlo::CustomCallOp>(
        op, converted_res_types,
        ValueRange{adaptor.getInBuffer(), adaptor.getRoot(), adaptor.getComm()},
        rewriter.getStringAttr("MpiBcast"),
        /*has_side_effect=*/rewriter.getBoolAttr(true),
        /*backend_config=*/nullptr,
        /*api_version=*/nullptr,
        /*called_computations=*/nullptr,
        /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr,
        /*output_operand_aliases=*/nullptr,
        /*result_tilings*/ nullptr);

    return success();
  }
};

struct LowerCommToStablehloPass
    : public mlir::comm::impl::LowerCommToStablehloPassBase<
          LowerCommToStablehloPass> {
  using Base::Base;

  void runOnOperation() override {
    auto *context = getOperation()->getContext();

    ConversionTarget target(*context);
    target.addLegalDialect<stablehlo::StablehloDialect>();
    target.addIllegalDialect<comm::CommDialect>();

    comm::StablehloTypeConverter converter;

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

    patterns.add<
        LowerCommMpiConstantOpToStablehlo, LowerCommMpiCommRankOpToStablehlo,
        LowerCommMpiCommSizeOpToStablehlo, LowerCommMpiCommSplitOpToStablehlo,
        LowerCommMpiBarrierOpToStablehlo, LowerCommMpiSendOpToStablehlo,
        LowerCommMpiIsendOpToStablehlo, LowerCommMpiRecvOpToStablehlo,
        LowerCommMpiIrecvOpToStablehlo, LowerCommMpiWaitOpToStablehlo,
        LowerCommMpiWaitallOpToStablehlo, LowerCommMpiAllreduceOpToStablehlo,
        LowerCommMpiReduceOpToStablehlo, LowerCommMpiBcastOpToStablehlo>(
        converter, context);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
