#ifndef ENZYMEXLA_COMM_DIALECT_MPI_OPS_TD
#define ENZYMEXLA_COMM_DIALECT_MPI_OPS_TD

include "Dialect.td"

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

def MpiIsendOp : Comm_Op<"mpi.isend", [AllTypesMatch<["buffer", "aliasedBuffer"]>]> {
  let summary = "Equivalent to `MPI_Isend`";

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    AnyTensor : $buffer,
    TensorI32 : $dest,
    TensorI32 : $tag,
    MpiComm : $comm
  );

  let results = (outs
    AnyTensor : $aliasedBuffer,
    MpiRequest : $request
  );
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

  // TODO add optional `count` operand for dynamic-shaped tensors?
  let arguments = (ins
    TensorI32 : $source,
    TensorI32 : $tag,
    MpiComm : $comm
  );
  let results = (outs
    AnyTensor : $buffer,
    MpiRequest : $request
  );
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def MpiWaitOp : Comm_Op<"mpi.wait", [AllTypesMatch<["buffer", "aliasedBuffer"]>]> {
  let summary = "Equivalent to `MPI_Wait` but aliases the input buffer to the output buffer";
  let description = [{
    It takes an input buffer and a request, and produces an output buffer that aliases the input buffer.
    This is required for guarding the use of the buffer after the wait, since using or freeing the buffer is not guaranteed to be valid before the wait operation.
  }];
  let arguments = (ins
    MpiRequest : $request,
    AnyTensor : $buffer
  );
  let results = (outs AnyTensor : $aliasedBuffer);
  let assemblyFormat = "$request `,` $buffer attr-dict `:` type($buffer)";
}

def MpiWaitallOp : Comm_Op<"mpi.waitall", [SameVariadicOperandSize, AllTypesMatch<["buffers", "aliasedBuffers"]>]> {
  let summary = "Equivalent to `MPI_Waitall` but aliases the input buffers to the output buffers";
  let description = [{
    It takes multiple input buffers and requests, and produces multiple output buffers that alias the input buffers.
    This is required for guarding the use of the buffers after the wait, since using or freeing the buffers is not guaranteed to be valid before the wait operation.
  }];
  let arguments = (ins
    Variadic<MpiRequest> : $requests,
    Variadic<AnyTensor> : $buffers
  );
  let results = (outs Variadic<AnyTensor> : $aliasedBuffers);
  let assemblyFormat = "`requests` `=` `(` $requests `)` `,` `buffers` `=` `(` $buffers `)` attr-dict `:` type($buffers)";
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

  let builders = [
    OpBuilder<(ins "Value":$sendbuf, "MpiOpAttr":$reduceOp, "Value":$comm), [{
      build($_builder, $_state, sendbuf.getType(), sendbuf, reduceOp, comm);
    }]>
  ];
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
