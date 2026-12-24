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
def MpiReduce : CommInst<"MpiReduceOp">;
def MpiBcast : CommInst<"MpiBcastOp">;

def : CommInactiveOp<"MpiConstantOp">;
def : CommInactiveOp<"MpiCommRankOp">;
def : CommInactiveOp<"MpiCommSizeOp">;
def : CommInactiveOp<"MpiCommSplitOp">;
def : CommInactiveOp<"MpiBarrierOp">;

// Only `MPI_SUM` is linear, so fail on any other reduction operator.
defvar MpiCheckSum = [{
  if (op.getReduceOpAttr().getValue() != comm::MpiOpEnum::MPI_SUM) {
    op.emitError() << "Unimplemented derivative for " << op->getName()
                   << " with reduction operator "
                   << comm::stringifyMpiOpEnum(
                          op.getReduceOpAttr().getValue());
    return failure();
  }
}];

def MpiCheckedGetReduceOpAttr : GlobalExpr</*needsprimal*/0, /*needsshadow*/0,
  MpiCheckSum # [{
  op.getReduceOpAttr();
}]>;

def MpiCheckedGetType : GlobalExpr</*needsprimal*/0, /*needsshadow*/0,
  MpiCheckSum # [{
  op.getType();
}]>;

def MpiSum : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  comm::MpiOpAttr::get(op.getContext(), comm::MpiOpEnum::MPI_SUM);
}]>;

// y_i = sum_j x_j on every rank i, so dx_i = sum_j dy_j
def : CommDerivative<"MpiAllreduceOp", (Op $sendbuf, $comm),
  [
    (MpiAllreduce (DiffeRet), (MpiCheckedGetReduceOpAttr), $comm),
    (InactiveArg)
  ]>;

// y_root = sum_j x_j and y_i = 0 on every other rank i, so dx_j = dy_root
def : CommDerivative<"MpiReduceOp", (Op $sendbuf, $root, $comm),
  [
    (MpiBcast (MpiCheckedGetType), (DiffeRet), $root, $comm),
    (InactiveArg),
    (InactiveArg)
  ],
  (MpiReduce (TypeOf $sendbuf), (Shadow $sendbuf), (MpiCheckedGetReduceOpAttr), $root,
             $comm)>;

// y_i = x_root on every rank i, so dx_root = sum_i dy_i and dx_i = 0 on every other rank i
def : CommDerivative<"MpiBcastOp", (Op $inBuffer, $root, $comm),
  [
    (MpiReduce (TypeOf $inBuffer), (DiffeRet), (MpiSum), $root, $comm),
    (InactiveArg),
    (InactiveArg)
  ],
  (MpiBcast (TypeOf $inBuffer), (Shadow $inBuffer), $root, $comm)>;
