include "src/enzyme_ad/jax/Implementations/Common.td"

class CommDerivative<string opName_, dag patternToMatch, list<dag> resultOps,
                     dag forwardOps=(ForwardFromSummedReverse)>
    : MLIRDerivative<"comm", opName_, patternToMatch, resultOps, forwardOps>;

class CommInst<string m, string postopt="", string preopt="">
    : Inst<m, "comm", postopt, preopt>;

class CommInactiveOp<string m> : InactiveOp<"comm", m>;

def MpiConstant : CommInst<"MpiConstantOp">;
def MpiCommRank : CommInst<"MpiCommRankOp">;
def MpiCommSize : CommInst<"MpiCommSizeOp">;
def MpiCommSplit : CommInst<"MpiCommSplitOp">;
def MpiBarrier : CommInst<"MpiBarrierOp">;
def MpiSend : CommInst<"MpiSendOp">;
def MpiIsend : CommInst<"MpiIsendOp">;
def MpiRecv : CommInst<"MpiRecvOp">;
def MpiIrecv : CommInst<"MpiIrecvOp">;
def MpiWait : CommInst<"MpiWaitOp">;
def MpiWaitall : CommInst<"MpiWaitallOp">;
def MpiAllreduce : CommInst<"MpiAllreduceOp">;
def MpiBcast : CommInst<"MpiBcastOp">;

def : CommInactiveOp<"MpiConstantOp">;
def : CommInactiveOp<"MpiCommRankOp">;
def : CommInactiveOp<"MpiCommSizeOp">;
def : CommInactiveOp<"MpiCommSplitOp">;
def : CommInactiveOp<"MpiBarrierOp">;

// MPI_Allreduce gets mapped to MPI_Allreduce, but only `MPI_SUM` is linear
def MpiAllreduceSumOp : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  if (op.getReduceOpAttr().getValue() != comm::MpiOpEnum::MPI_SUM) {
    op.emitError() << "Unimplemented derivative for " << op->getName()
                   << " with reduction operator "
                   << comm::stringifyMpiOpEnum(
                          op.getReduceOpAttr().getValue());
    return failure();
  }
  op.getReduceOpAttr();
}]>;

// y_i = sum_j x_j on every rank i, so dx_i = sum_j dy_j
def : CommDerivative<"MpiAllreduceOp", (Op $sendbuf, $comm),
  [
    (MpiAllreduce (DiffeRet), (MpiAllreduceSumOp), $comm),
    (InactiveArg)
  ]>;

// TODO `mpi.bcast` requires MPI_Reduce op
// it is a `MPI_SUM` reduction of the shadow onto `root`
