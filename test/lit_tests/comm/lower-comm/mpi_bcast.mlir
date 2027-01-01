// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Bcast=0x1,MPI_DOUBLE=0x5" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl %s | FileCheck %s --check-prefix=NCCL

func.func @main(%inBuffer : tensor<4xf64>, %root : tensor<i32>, %comm : !comm.mpi.comm) -> tensor<4xf64> {
    %0 = comm.mpi.bcast %inBuffer, %root, %comm : (tensor<4xf64>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>)
    return %0 : tensor<4xf64>
}

// SHLO: func.func @main(%[[IN_BUFFER:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> tensor<4xf64> {
// SHLO-NEXT: %[[v0:.*]] = stablehlo.custom_call @MpiBcast(%[[IN_BUFFER]], %[[ROOT]], %[[COMM]]) {has_side_effect = true} : (tensor<4xf64>, tensor<i32>, tensor<i64>) -> tensor<4xf64>

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Bcast(
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg1 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg2 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[ROOT:.*]] = llvm.load %arg3 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg4 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Bcast(%arg0, %[[COUNT]], %[[DATATYPE]], %[[ROOT]], %[[COMM]])
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<5> : tensor<i64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Bcast (%arg0, %[[COUNT]], %[[DATATYPE]], %arg1, %arg2) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[IN_BUFFER:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf64> {
// NCCL-NEXT: %[[OUT_BUFFER:.*]] = comm.nccl.broadcast %[[IN_BUFFER]], %[[ROOT]], %[[COMM]] : (tensor<4xf64>, tensor<i32>, !comm.nccl.comm) -> tensor<4xf64>
// NCCL-NEXT: return %[[OUT_BUFFER]] : tensor<4xf64>
// NCCL-NEXT: }
