#ifndef ENZYMEXLA_COMM_DIALECT_MPI_OPS_TD
#define ENZYMEXLA_COMM_DIALECT_MPI_OPS_TD

include "Dialect.td"

include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

include "Utils.td"
include "Types.td"
include "Attrs.td"

def MpiConstantOp : Comm_Op<"mpi.constant", [ConstantLike, Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "Creates a value that represents a MPI constant";
  let arguments = (ins TypedAttrInterface : $value);
  let results = (outs AnyTypeOf<[MpiComm, MpiOp]> : $result);
  let assemblyFormat = "attr-dict $value";
  let hasFolder = 1;
}

def MpiCommRankOp : Comm_Op<"mpi.comm_rank", [Pure]> {
  let summary = "Equivalent to `MPI_Comm_rank`";
  let arguments = (ins MpiComm : $comm);
  let results = (outs TensorI32 : $rank);
  let assemblyFormat = "$comm attr-dict `:` type(results)";
}

def MpiCommSizeOp : Comm_Op<"mpi.comm_size", [Pure]> {
  let summary = "Equivalent to `MPI_Comm_size`";
  let arguments = (ins MpiComm : $comm);
  let results = (outs TensorI32 : $size);
  let assemblyFormat = "$comm attr-dict `:` type(results)";
}

def MpiCommSplitOp : Comm_Op<"mpi.comm_split", []> {
  let summary = "Equivalent to `MPI_Comm_split`";

  let arguments = (ins
    MpiComm : $comm,
    TensorI32 : $color,
    TensorI32 : $key
  );

  let results = (outs MpiComm : $newcomm);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def MpiBarrierOp : Comm_Op<"mpi.barrier", []> {
  let summary = "Equivalent to `MPI_Barrier`";
  let arguments = (ins MpiComm : $comm);
  let assemblyFormat = "$comm attr-dict `:` type(operands)";
}

def MpiSendOp : Comm_Op<"mpi.send", []> {
  let summary = "Equivalent to `MPI_Send`";

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    AnyTensor : $buffer,
    TensorI32 : $dest,
    TensorI32 : $tag,
    MpiComm : $comm
  );

  let assemblyFormat = "operands attr-dict `:` type(operands)";
}

def MpiIsendOp : Comm_Op<"mpi.isend", [
    TypesMatchWith<"result holds the type of the sent buffer", "buffer", "requested",
                   "::mlir::comm::MpiRequestedType::get($_self.getContext(), ::llvm::cast<::mlir::TensorType>($_self))">
  ]> {
  let summary = "Equivalent to `MPI_Isend`";
  let description = [{
    The sent buffer is held by the result until `comm.mpi.wait` or `comm.mpi.waitall` returns it, since modifying or
    freeing it is not valid before the request completes.
  }];

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    AnyTensor : $buffer,
    TensorI32 : $dest,
    TensorI32 : $tag,
    MpiComm : $comm
  );

  let results = (outs MpiRequested : $requested);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def MpiRecvOp : Comm_Op<"mpi.recv", []> {
  let summary = "Equivalent to `MPI_Recv`";

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    TensorI32 : $source,
    TensorI32 : $tag,
    MpiComm : $comm
  );

  let results = (outs AnyTensor : $buffer);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def MpiIrecvOp : Comm_Op<"mpi.irecv", []> {
  let summary = "Equivalent to `MPI_Irecv`";
  let description = [{
    The receive buffer is held by the result until `comm.mpi.wait` or `comm.mpi.waitall` returns it, since reading it
    is not valid before the request completes.
  }];

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    TensorI32 : $source,
    TensorI32 : $tag,
    MpiComm : $comm
  );
  let results = (outs MpiRequested : $requested);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def MpiWaitOp : Comm_Op<"mpi.wait", [
    TypesMatchWith<"result is the buffer held by the request", "requested", "buffer",
                   "::llvm::cast<::mlir::comm::MpiRequestedType>($_self).getBufferType()">
  ]> {
  let summary = "Equivalent to `MPI_Wait`";
  let description = [{
    Completes the request and returns the buffer it holds.
  }];
  let arguments = (ins MpiRequested : $requested);
  let results = (outs AnyTensor : $buffer);
  let assemblyFormat = "$requested attr-dict `:` qualified(type($requested))";
}

def MpiWaitallOp : Comm_Op<"mpi.waitall", [InferTypeOpAdaptor]> {
  let summary = "Equivalent to `MPI_Waitall`";
  let description = [{
    Completes the requests and returns the buffers they hold, in the same order.
  }];
  let arguments = (ins Variadic<MpiRequested> : $requesteds);
  let results = (outs Variadic<AnyTensor> : $buffers);
  let assemblyFormat = "$requesteds attr-dict `:` qualified(type($requesteds))";
  let hasVerifier = 1;
}

def MpiAllreduceOp : Comm_Op<"mpi.allreduce", [AllTypesMatch<["sendbuf", "recvbuf"]>]> {
  let summary = "Equivalent to `MPI_Allreduce`";

  let arguments = (ins
    AnyTensor : $sendbuf,
    MpiOpAttr : $reduceOp,
    MpiComm : $comm
  );

  let results = (outs AnyTensor : $recvbuf);
  let assemblyFormat = "$sendbuf `,` $reduceOp `,` $comm attr-dict `:` functional-type(operands, results)";
}

def MpiReduceOp : Comm_Op<"mpi.reduce", [AllTypesMatch<["sendbuf", "recvbuf"]>]> {
  let summary = "Equivalent to `MPI_Reduce`";
  let description = [{
    Reduces `sendbuf` across all ranks in `comm` with `reduceOp`, and stores the result on rank `root`.
    On every other rank, `recvbuf` is filled with zeros.
  }];

  let arguments = (ins
    AnyTensor : $sendbuf,
    MpiOpAttr : $reduceOp,
    TensorI32 : $root,
    MpiComm : $comm
  );

  let results = (outs AnyTensor : $recvbuf);
  let assemblyFormat = "$sendbuf `,` $reduceOp `,` $root `,` $comm attr-dict `:` type($sendbuf)";
}

def MpiBcastOp : Comm_Op<"mpi.bcast", [AllTypesMatch<["inBuffer", "outBuffer"]>]> {
  let summary = "Equivalent to `MPI_Bcast`";

  let arguments = (ins
    AnyTensor : $inBuffer,
    TensorI32 : $root,
    MpiComm : $comm
  );

  let results = (outs AnyTensor : $outBuffer);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

#endif // ENZYMEXLA_COMM_DIALECT_MPI_OPS_TD
