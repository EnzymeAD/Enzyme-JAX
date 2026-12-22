#ifndef ENZYMEXLA_COMM_DIALECT_TYPES_TD
#define ENZYMEXLA_COMM_DIALECT_TYPES_TD

include "Dialect.td"

include "mlir/IR/CommonTypeConstraints.td"

// MPI
def MpiComm : Comm_Type<"MpiComm", "mpi.comm"> {
  let summary = "MPI communicator handler";
}

// TODO remove once no user creates it: nonblocking ops now return `MpiRequested`
def MpiRequest : Comm_Type<"MpiRequest", "mpi.request"> {
  let summary = "MPI asynchronous request handler";
}

def MpiRequested : Comm_Type<"MpiRequested", "mpi.requested"> {
  let summary = "MPI asynchronous request handler paired with the buffer it operates on";
  let description = [{
    Holds the buffer of a nonblocking operation together with its `MPI_Request`. The buffer can only be retrieved by
    `comm.mpi.wait` or `comm.mpi.waitall`, so it cannot be used before the request completes.
  }];
  let parameters = (ins "::mlir::TensorType" : $bufferType);
  let assemblyFormat = "`<` $bufferType `>`";
}

def MpiDatatype : Comm_Type<"MpiDatatype", "mpi.datatype"> {
  let summary = "MPI datatype handler";
}

def MpiOp : Comm_Type<"MpiOp", "mpi.op"> {
  let summary = "MPI reduction operator handler";
}

// NCCL
def NcclComm : Comm_Type<"NcclComm", "nccl.comm"> {
  let summary = "NCCL communicator handler";
}

def NcclRedOp : Comm_Type<"NcclRedOp", "nccl.redop"> {
  let summary = "NCCL reduction operation handler";
}

#endif // ENZYMEXLA_COMM_DIALECT_TYPES_TD
