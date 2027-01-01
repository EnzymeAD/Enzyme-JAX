// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Reduce=0x2,MPI_SUM=0x3,MPI_DOUBLE=0x4" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl %s | FileCheck %s --check-prefix=NCCL

func.func @main(%buf : tensor<4xf64>, %root : tensor<i32>, %comm : !comm.mpi.comm) -> tensor<4xf64> {
    %0 = comm.mpi.reduce %buf, #comm.mpi.op<MPI_SUM>, %root, %comm : tensor<4xf64>
    return %0 : tensor<4xf64>
}

// SHLO-LABEL: func.func @main
// SHLO-SAME: (%[[BUF:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> tensor<4xf64> {
// SHLO-NEXT: %[[v0:.*]] = stablehlo.custom_call @MpiReduce(%[[BUF]], %[[ROOT]], %[[COMM]]) {api_version = 4 : i32, backend_config = {op = "MPI_SUM"}, has_side_effect = true} : (tensor<4xf64>, tensor<i32>, tensor<i64>) -> tensor<4xf64>
// SHLO-NEXT: return %[[v0]] : tensor<4xf64>

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Reduce(
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg2 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg3 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[OP:.*]] = llvm.load %arg4 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[ROOT:.*]] = llvm.load %arg5 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg6 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Reduce(%arg0, %arg1, %[[COUNT]], %[[DATATYPE]], %[[OP]], %[[ROOT]], %[[COMM]])
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<4> : tensor<i64>
// JIT-DAG: %[[OP:.*]] = stablehlo.constant dense<3> : tensor<i64>
// JIT-DAG: %[[RECVBUF:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Reduce (%arg0, %[[RECVBUF]], %[[COUNT]], %[[DATATYPE]], %[[OP]], %arg1, %arg2) <{{.*}}operand_index = 1,{{.*}}> {enzymexla.require_jit_ordering}

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[BUF:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf64> {
// NCCL-NEXT: %[[RESULT:.*]] = comm.nccl.reduce %[[BUF]], <ncclSum>, %[[ROOT]], %[[COMM]] : tensor<4xf64>
// NCCL-NEXT: return %[[RESULT]] : tensor<4xf64>
// NCCL-NEXT: }
