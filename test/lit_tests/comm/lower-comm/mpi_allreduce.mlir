// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Allreduce=0x2,MPI_SUM=0x3,MPI_DOUBLE=0x4" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl %s | FileCheck %s --check-prefix=NCCL

func.func @main(%buf : tensor<4xf64>, %comm : !comm.mpi.comm) -> tensor<4xf64> {
    %0 = comm.mpi.allreduce %buf, #comm.mpi.op<MPI_SUM>, %comm : (tensor<4xf64>, !comm.mpi.comm) -> tensor<4xf64>
    return %0 : tensor<4xf64>
}

// SHLO: func.func @main(%[[BUF:.*]]: tensor<4xf64>, %[[COMM:.*]]: tensor<i64>)  -> tensor<4xf64> {
// SHLO-NEXT: %[[v0:.*]] = stablehlo.custom_call @MpiAllreduce(%[[BUF]], %[[COMM]]) {api_version = 4 : i32, backend_config = {op = "MPI_SUM"}, has_side_effect = true} : (tensor<4xf64>, tensor<i64>) -> tensor<4xf64>

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Allreduce(
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg2 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg3 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[OP:.*]] = llvm.load %arg4 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg5 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Allreduce(%arg0, %arg1, %[[COUNT]], %[[DATATYPE]], %[[OP]], %[[COMM]])
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<4> : tensor<i64>
// JIT-DAG: %[[OP:.*]] = stablehlo.constant dense<3> : tensor<i64>
// JIT-DAG: %[[RECVBUF:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Allreduce (%arg0, %[[RECVBUF]], %[[COUNT]], %[[DATATYPE]], %[[OP]], %arg1) <{{.*}}operand_index = 1,{{.*}}> {enzymexla.require_jit_ordering}

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[BUF:.*]]: tensor<4xf64>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf64> {
// NCCL-NEXT: %[[RESULT:.*]] = comm.nccl.allreduce %[[BUF]], <ncclSum>, %[[COMM]] : (tensor<4xf64>, !comm.nccl.comm) -> tensor<4xf64>
// NCCL-NEXT: return %[[RESULT]] : tensor<4xf64>
// NCCL-NEXT: }
