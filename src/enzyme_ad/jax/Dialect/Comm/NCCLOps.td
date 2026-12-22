#ifndef ENZYMEXLA_COMM_DIALECT_NCCL_OPS_TD
#define ENZYMEXLA_COMM_DIALECT_NCCL_OPS_TD

include "Dialect.td"

include "mlir/Interfaces/SideEffectInterfaces.td"

include "Utils.td"
include "Types.td"
include "Attrs.td"

def NcclGetCommWorldOp : Comm_Op<"nccl.get_comm_world", [Pure]> {
  let summary = "Produces the NCCL communicator for MPI_COMM_WORLD";
  let results = (outs NcclComm : $comm);
  let assemblyFormat = "attr-dict `:` type(results)";
}

def NcclGroupOp : Comm_Op<"nccl.group", [
    RecursiveMemoryEffects,
    SingleBlockImplicitTerminator<"NcclYieldOp">]> {
  let summary = "NCCL operations issued between `ncclGroupStart` and "
                "`ncclGroupEnd`";

  let results = (outs Variadic<AnyTensor> : $results);
  let regions = (region SizedRegion<1> : $region);

  let assemblyFormat = "(`->` type($results)^)? $region attr-dict";
  let hasVerifier = 1;
}

def NcclYieldOp : Comm_Op<"nccl.yield", [
    Pure, Terminator, HasParent<"NcclGroupOp">]> {
  let summary = "Returns values from the body of a `comm.nccl.group`";

  let arguments = (ins Variadic<AnyTensor> : $values);

  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];

  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def NcclBarrierOp : Comm_Op<"nccl.barrier", []> {
  let summary = "Semantically equivalent to MPI Barrier";
  let arguments = (ins NcclComm : $comm);
  let assemblyFormat = "$comm attr-dict `:` type(operands)";
}

def NcclCommSplitOp : Comm_Op<"nccl.comm_split", []> {
  let summary = "Equivalent to `ncclCommSplit`";

  let arguments = (ins
    NcclComm : $comm,
    TensorI32 : $color,
    TensorI32 : $key
  );

  let results = (outs NcclComm : $new_comm);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def NcclCommFinalizeOp : Comm_Op<"nccl.comm_finalize", []> {
  let summary = "Equivalent to `ncclCommFinalize`";
  let arguments = (ins NcclComm : $comm);
  let assemblyFormat = "$comm attr-dict `:` type(operands)";
}

def NcclCommDestroyOp : Comm_Op<"nccl.comm_destroy", []> {
  let summary = "Equivalent to `ncclCommDestroy`";
  let arguments = (ins NcclComm : $comm);
  let assemblyFormat = "$comm attr-dict `:` type(operands)";
}

def NcclCommAbortOp : Comm_Op<"nccl.comm_abort", []> {
  let summary = "Equivalent to `ncclCommAbort`";
  let arguments = (ins NcclComm : $comm);
  let assemblyFormat = "$comm attr-dict `:` type(operands)";
}

def NcclCommCountOp : Comm_Op<"nccl.comm_count", [Pure]> {
  let summary = "Equivalent to `ncclCommCount`";
  let arguments = (ins NcclComm : $comm);
  let results = (outs TensorI32 : $count);
  let assemblyFormat = "$comm attr-dict `:` type(results)";
}

def NcclCommCuDeviceOp : Comm_Op<"nccl.comm_cudevice", [Pure]> {
  let summary = "Equivalent to `ncclCommCuDevice`";
  let arguments = (ins NcclComm : $comm);
  let results = (outs TensorI32 : $cu_device);
  let assemblyFormat = "$comm attr-dict `:` type(results)";
}

def NcclCommUserRankOp : Comm_Op<"nccl.comm_user_rank", [Pure]> {
  let summary = "Equivalent to `ncclCommUserRank`";
  let arguments = (ins NcclComm : $comm);
  let results = (outs TensorI32 : $user_rank);
  let assemblyFormat = "$comm attr-dict `:` type(results)";
}

def NcclAllReduceOp : Comm_Op<"nccl.allreduce", []> {
  let summary = "Equivalent to `ncclAllReduce`";

  let arguments = (ins
    AnyTensor : $sendbuf,
    NcclRedOpAttr : $reduceOp,
    NcclComm : $comm
    // TODO $inplace unit attr for reusing sendbuf as recvbuf
  );

  let results = (outs AnyTensor : $recvbuf);
  let assemblyFormat = "$sendbuf `,` $reduceOp `,` $comm attr-dict `:` functional-type(operands, results)";
}

def NcclReduceOp : Comm_Op<"nccl.reduce", [AllTypesMatch<["sendbuff", "recvbuff"]>]> {
  let summary = "Equivalent to `ncclReduce`";
  let description = [{
    Reduces `sendbuff` across all ranks in `comm` with `reduceOp`, and stores the result on rank `root`.
    On every other rank, `recvbuff` is filled with zeros.
  }];

  let arguments = (ins
    AnyTensor : $sendbuff,
    NcclRedOpAttr : $reduceOp,
    TensorI32 : $root,
    NcclComm : $comm
  );

  let results = (outs AnyTensor : $recvbuff);
  let assemblyFormat = "$sendbuff `,` $reduceOp `,` $root `,` $comm attr-dict `:` type($sendbuff)";
}

def NcclBroadcastOp : Comm_Op<"nccl.broadcast", []> {
  let summary = "Equivalent to `ncclBroadcast`";

  let arguments = (ins
    AnyTensor : $sendbuff,
    TensorI32 : $root,
    NcclComm : $comm
    // TODO $inplace unit attr for reusing sendbuf as recvbuf
  );

  let results = (outs AnyTensor : $recvbuff);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def NcclSendOp : Comm_Op<"nccl.send", []> {
  let summary = "Equivalent to `ncclSend`";

  let arguments = (ins
    AnyTensor : $sendbuff,
    TensorI32 : $peer,
    NcclComm : $comm
  );

  let assemblyFormat = "operands attr-dict `:` type(operands)";
}

def NcclRecvOp : Comm_Op<"nccl.recv", []> {
  let summary = "Equivalent to `ncclRecv`";

  let arguments = (ins
    TensorI32 : $peer,
    NcclComm : $comm
  );
  let results = (outs AnyTensor : $recvbuff);

  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

#endif // ENZYMEXLA_COMM_DIALECT_NCCL_OPS_TD
