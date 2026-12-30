#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "src/enzyme_ad/jax/Dialect/Comm/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Comm/Ops.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h"
#include "src/enzyme_ad/jax/Passes/Comm/TypeConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::comm {
#define GEN_PASS_DEF_LEGALIZEMPITONCCLPASS
#include "src/enzyme_ad/jax/Passes/Comm/Passes.h.inc"
} // namespace mlir::comm

using namespace mlir;

struct LegalizeMpiConstantOpToNccl
    : public OpConversionPattern<comm::MpiConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto commAttr = dyn_cast<comm::MpiCommAttr>(op.getValueAttr());
    if (!commAttr || commAttr.getValue() != comm::MpiCommEnum::MPI_COMM_WORLD)
      return rewriter.notifyMatchFailure(
          op, "only MPI_COMM_WORLD can be lowered to an NCCL communicator");

    rewriter.replaceOpWithNewOp<comm::NcclGetCommWorldOp>(
        op, comm::NcclCommType::get(op.getContext()));
    return success();
  }
};

struct LegalizeMpiCommRankOpToNccl
    : public OpConversionPattern<comm::MpiCommRankOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclCommUserRankOp>(op, op.getType(),
                                                          adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiCommSizeOpToNccl
    : public OpConversionPattern<comm::MpiCommSizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclCommCountOp>(op, op.getType(),
                                                       adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiCommSplitOpToNccl
    : public OpConversionPattern<comm::MpiCommSplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiCommSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclCommSplitOp>(
        op, comm::NcclCommType::get(op.getContext()), adaptor.getComm(),
        adaptor.getColor(), adaptor.getKey());
    return success();
  }
};

struct LegalizeMpiBarrierOpToNccl
    : public OpConversionPattern<comm::MpiBarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclBarrierOp>(op, adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiSendOpToNccl : public OpConversionPattern<comm::MpiSendOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiSendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclSendOp>(
        op, adaptor.getBuffer(), adaptor.getDest(), adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiRecvOpToNccl : public OpConversionPattern<comm::MpiRecvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiRecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclRecvOp>(
        op, op.getType(), adaptor.getSource(), adaptor.getComm());
    return success();
  }
};

struct FoldMpiWaitOp : public OpRewritePattern<comm::MpiWaitOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(comm::MpiWaitOp op,
                                PatternRewriter &rewriter) const override {
    Value request = op.getRequest();
    if (!request.hasOneUse())
      return rewriter.notifyMatchFailure(
          op, "expected an MPI request used only by this mpi.wait");

    Operation *producer = request.getDefiningOp();
    if (!isa_and_nonnull<comm::MpiIsendOp, comm::MpiIrecvOp>(producer))
      return rewriter.notifyMatchFailure(
          op, "expected an MPI request produced by mpi.isend or mpi.irecv");
    if (producer->getBlock() != op->getBlock() ||
        !producer->isBeforeInBlock(op))
      return rewriter.notifyMatchFailure(
          op, "expected the MPI request producer to precede this mpi.wait "
              "in the same block");

    // Don't allow unrelated communication between the request producer and
    // mpi.wait.
    for (Operation *candidate = producer->getNextNode(); candidate != op;
         candidate = candidate->getNextNode()) {
      if (candidate->getName().getDialectNamespace() == "comm")
        return rewriter.notifyMatchFailure(
            op, "cannot fold a request producer interleaved with other "
                "communication operations");
    }

    if (auto isend = dyn_cast<comm::MpiIsendOp>(producer)) {
      rewriter.replaceOp(op, op.getBuffer());
      rewriter.setInsertionPoint(isend);
      rewriter.create<comm::MpiSendOp>(isend.getLoc(), isend.getBuffer(),
                                       isend.getDest(), isend.getTag(),
                                       isend.getComm());
      rewriter.replaceAllUsesWith(isend.getAliasedBuffer(), isend.getBuffer());
      rewriter.eraseOp(isend);
      return success();
    }

    auto irecv = cast<comm::MpiIrecvOp>(producer);
    rewriter.setInsertionPoint(irecv);
    auto recv = rewriter.create<comm::MpiRecvOp>(
        irecv.getLoc(), irecv.getBuffer().getType(), irecv.getSource(),
        irecv.getTag(), irecv.getComm());

    rewriter.replaceOp(op, op.getBuffer());
    rewriter.replaceAllUsesWith(irecv.getBuffer(), recv.getBuffer());
    rewriter.eraseOp(irecv);
    return success();
  }
};

template <typename OpTy>
static LogicalResult sortByTag(MutableArrayRef<OpTy> ops) {
  if (ops.size() < 2)
    return success();
  SmallVector<std::pair<int64_t, OpTy>> keyed;
  for (OpTy op : ops) {
    DenseIntElementsAttr attr;
    if (!matchPattern(op.getTag(), m_Constant(&attr)) || !attr.isSplat())
      return failure();
    keyed.push_back({attr.getSplatValue<APInt>().getSExtValue(), op});
  }
  llvm::stable_sort(
      keyed, [](const auto &a, const auto &b) { return a.first < b.first; });
  for (auto [i, entry] : llvm::enumerate(keyed))
    ops[i] = entry.second;
  return success();
}

struct FoldMpiWaitallOp : public OpRewritePattern<comm::MpiWaitallOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(comm::MpiWaitallOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Operation *> producers;
    Block *block = op->getBlock();

    for (Value request : op.getRequests()) {
      if (!request.hasOneUse())
        return rewriter.notifyMatchFailure(
            op, "expected every MPI request to be used only by this "
                "mpi.waitall");

      Operation *producer = request.getDefiningOp();
      if (!isa_and_nonnull<comm::MpiIsendOp, comm::MpiIrecvOp>(producer))
        return rewriter.notifyMatchFailure(
            op, "expected every MPI request to be produced by mpi.isend or "
                "mpi.irecv");
      if (producer->getBlock() != block || !producer->isBeforeInBlock(op))
        return rewriter.notifyMatchFailure(
            op, "expected every MPI request producer to precede this "
                "mpi.waitall in the same block");
      producers.push_back(producer);
    }
    if (producers.empty())
      return rewriter.notifyMatchFailure(
          op, "expected mpi.waitall to have at least one associated mpi.isend "
              "or mpi.irecv");

    SmallVector<Operation *> orderedProducers = producers;
    llvm::sort(orderedProducers, [](Operation *lhs, Operation *rhs) {
      return lhs->isBeforeInBlock(rhs);
    });
    orderedProducers.erase(
        std::unique(orderedProducers.begin(), orderedProducers.end()),
        orderedProducers.end());

    // Don't allow unrelated communication between the first request producer
    // and mpi.waitall.
    // Could relax this to only disallow partially overlapping request
    // scopes since these semantics are impossible to represent in nccl
    // (nested request scopes should be ok however)
    for (Operation *candidate = orderedProducers.front()->getNextNode();
         candidate != op; candidate = candidate->getNextNode()) {
      bool isProducer = false;
      for (Operation *producer : orderedProducers) {
        if (candidate == producer) {
          isProducer = true;
          break;
        }
      }
      if (!isProducer && candidate->getName().getDialectNamespace() == "comm")
        return rewriter.notifyMatchFailure(
            op, "cannot group request producers interleaved with other "
                "communication operations");
    }

    // Since NCCL ignores tags, the order in which isends and irecvs are issued
    // matters. So we choose a canonical order that all ranks can reach
    // independently: stable-sort by tag.
    SmallVector<comm::MpiIsendOp> isends;
    SmallVector<comm::MpiIrecvOp> irecvs;
    for (Operation *producer : orderedProducers) {
      if (auto isend = dyn_cast<comm::MpiIsendOp>(producer))
        isends.push_back(isend);
      else
        irecvs.push_back(cast<comm::MpiIrecvOp>(producer));
    }
    if (failed(sortByTag<comm::MpiIsendOp>(isends)) ||
        failed(sortByTag<comm::MpiIrecvOp>(irecvs)))
      return rewriter.notifyMatchFailure(
          op, "expected constant tags to order multiple sends or recvs "
              "within an nccl.group");

    // We move the all irecv's down to the loc of the waitall,
    // so received buffers must not be used before it.
    SmallVector<Type> resultTypes;
    for (comm::MpiIrecvOp irecv : irecvs) {
      for (Operation *user : irecv.getBuffer().getUsers()) {
        Operation *ancestor = block->findAncestorOpInBlock(*user);
        if (!ancestor || ancestor->isBeforeInBlock(op))
          return rewriter.notifyMatchFailure(
              op, "expected received buffers to be used only after "
                  "mpi.waitall");
      }
      resultTypes.push_back(irecv.getBuffer().getType());
    }

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    auto group = rewriter.create<comm::NcclGroupOp>(loc, resultTypes);
    Block *body = rewriter.createBlock(&group.getRegion());
    rewriter.setInsertionPointToStart(body);

    SmallVector<Value> yieldedValues;
    SmallVector<Value> receivedBuffers;
    for (comm::MpiIsendOp isend : isends)
      rewriter.create<comm::MpiSendOp>(isend.getLoc(), isend.getBuffer(),
                                       isend.getDest(), isend.getTag(),
                                       isend.getComm());
    for (comm::MpiIrecvOp irecv : irecvs) {
      auto recv = rewriter.create<comm::MpiRecvOp>(
          irecv.getLoc(), irecv.getBuffer().getType(), irecv.getSource(),
          irecv.getTag(), irecv.getComm());
      yieldedValues.push_back(recv.getResult());
      receivedBuffers.push_back(irecv.getBuffer());
    }
    rewriter.create<comm::NcclYieldOp>(loc, yieldedValues);

    rewriter.replaceOp(op, op.getBuffers());
    for (auto [buffer, result] :
         llvm::zip_equal(receivedBuffers, group.getResults()))
      rewriter.replaceAllUsesWith(buffer, result);
    // The sends are blocking now, so the aliased buffers are the original ones.
    for (comm::MpiIsendOp isend : isends)
      rewriter.replaceAllUsesWith(isend.getAliasedBuffer(), isend.getBuffer());
    for (Operation *producer : llvm::reverse(orderedProducers))
      rewriter.eraseOp(producer);
    return success();
  }
};

// Returns a null attribute if NCCL has no equivalent of `op`.
static comm::NcclRedOpAttr convertMpiOpToNcclRedOp(comm::MpiOpAttr op) {
  auto context = op.getContext();
  switch (op.getValue()) {
  case comm::MpiOpEnum::MPI_SUM:
    return comm::NcclRedOpAttr::get(context, comm::NcclRedOpEnum::ncclSum);
  case comm::MpiOpEnum::MPI_PROD:
    return comm::NcclRedOpAttr::get(context, comm::NcclRedOpEnum::ncclProd);
  case comm::MpiOpEnum::MPI_MIN:
    return comm::NcclRedOpAttr::get(context, comm::NcclRedOpEnum::ncclMin);
  case comm::MpiOpEnum::MPI_MAX:
    return comm::NcclRedOpAttr::get(context, comm::NcclRedOpEnum::ncclMax);
  default:
    return nullptr;
  }
}

struct LegalizeMpiAllreduceOpToNccl
    : public OpConversionPattern<comm::MpiAllreduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiAllreduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto reduceOp = convertMpiOpToNcclRedOp(op.getReduceOp());
    if (!reduceOp)
      return rewriter.notifyMatchFailure(
          op, "MPI reduction is not supported by NCCL");

    rewriter.replaceOpWithNewOp<comm::NcclAllReduceOp>(
        op, op.getType(), adaptor.getSendbuf(), reduceOp, adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiReduceOpToNccl
    : public OpConversionPattern<comm::MpiReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto reduceOp = convertMpiOpToNcclRedOp(op.getReduceOp());
    if (!reduceOp)
      return rewriter.notifyMatchFailure(
          op, "MPI reduction is not supported by NCCL");

    rewriter.replaceOpWithNewOp<comm::NcclReduceOp>(
        op, op.getType(), adaptor.getSendbuf(), reduceOp, adaptor.getRoot(),
        adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiBcastOpToNccl : public OpConversionPattern<comm::MpiBcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comm::MpiBcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<comm::NcclBroadcastOp>(
        op, op.getType(), adaptor.getInBuffer(), adaptor.getRoot(),
        adaptor.getComm());
    return success();
  }
};

struct LegalizeMpiToNcclPass
    : public comm::impl::LegalizeMpiToNcclPassBase<LegalizeMpiToNcclPass> {
  using Base::Base;

  void runOnOperation() override {
    auto *context = getOperation()->getContext();

    // Normalize nonblocking MPI ops:
    // A matching mpi.wait folds its associated mpi.isend/mpi.irecv into an
    // mpi.send/recv; a matching mpi.waitall does the same inside an
    // nccl.group placed at the mpi.waitall. This leaves mpi.send/recv's for the
    // conversion to nccl.send/recv below.
    RewritePatternSet waitPatterns(context);
    waitPatterns.add<FoldMpiWaitOp, FoldMpiWaitallOp>(context);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(waitPatterns)))) {
      signalPassFailure();
      return;
    }

    if (getOperation()
            ->walk([&](Operation *op) -> WalkResult {
              if (auto wait = dyn_cast<comm::MpiWaitOp>(op)) {
                wait.emitError("mpi.wait is not in a form supported by "
                               "MPI-to-NCCL legalization");
                return WalkResult::interrupt();
              }
              if (auto waitall = dyn_cast<comm::MpiWaitallOp>(op)) {
                waitall.emitError("mpi.waitall is not in a form supported by "
                                  "MPI-to-NCCL legalization");
                return WalkResult::interrupt();
              }
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }

    ConversionTarget target(*context);

    target.addLegalDialect<stablehlo::StablehloDialect,
                           enzymexla::EnzymeXLADialect>();

    target.addIllegalDialect<comm::CommDialect>();

    target.addLegalOp<
        comm::NcclGetCommWorldOp, comm::NcclGroupOp, comm::NcclYieldOp,
        comm::NcclBarrierOp, comm::NcclCommSplitOp, comm::NcclCommFinalizeOp,
        comm::NcclCommDestroyOp, comm::NcclCommAbortOp, comm::NcclCommCountOp,
        comm::NcclCommCuDeviceOp, comm::NcclCommUserRankOp,
        comm::NcclAllReduceOp, comm::NcclReduceOp, comm::NcclBroadcastOp,
        comm::NcclSendOp, comm::NcclRecvOp>();

    comm::MpiToNcclTypeConverter converter;

    // TODO: for @main, don't convert an MpiComm to NcclComm. We will need to
    // worry about this once we support communicators crossing the compile
    // boundary
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return converter.isSignatureLegal(op.getFunctionType());
    });
    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp op) {
      return converter.isSignatureLegal(op.getCalleeType());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return converter.isLegal(op.getOperandTypes());
    });

    RewritePatternSet patterns(context);

    mlir::populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, converter);
    mlir::populateCallOpTypeConversionPattern(patterns, converter);
    mlir::populateReturnOpTypeConversionPattern(patterns, converter);

    patterns.add<LegalizeMpiConstantOpToNccl, LegalizeMpiCommRankOpToNccl,
                 LegalizeMpiCommSizeOpToNccl, LegalizeMpiCommSplitOpToNccl,
                 LegalizeMpiBarrierOpToNccl, LegalizeMpiSendOpToNccl,
                 LegalizeMpiRecvOpToNccl, LegalizeMpiAllreduceOpToNccl,
                 LegalizeMpiReduceOpToNccl, LegalizeMpiBcastOpToNccl>(converter,
                                                                      context);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
