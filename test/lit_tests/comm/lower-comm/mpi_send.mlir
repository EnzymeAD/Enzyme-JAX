// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Send=0x1,MPI_DOUBLE=0x5" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl %s | FileCheck %s --check-prefix=NCCL

func.func @main(%buffer: tensor<4xf64>, %dst: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) {
    comm.mpi.send %buffer, %dst, %tag, %comm : tensor<4xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm
    return
}

// SHLO: func.func @main(%[[BUFFER:.*]]: tensor<4xf64>, %[[DST:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) {
// SHLO-NEXT: stablehlo.custom_call @MpiSend(%[[BUFFER]], %[[DST]], %[[TAG]], %[[COMM]]) {has_side_effect = true} : (tensor<4xf64>, tensor<i32>, tensor<i32>, tensor<i64>) -> ()

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Send(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg1 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg2 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[DST:.*]] = llvm.load %arg3 : !llvm.ptr -> i32
// JIT-DAG: %[[TAG:.*]] = llvm.load %arg4 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg5 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Send(%arg0, %[[COUNT]], %[[DATATYPE]], %[[DST]], %[[TAG]], %[[COMM]])
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<5> : tensor<i64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Send (%arg0, %[[COUNT]], %[[DATATYPE]], %arg1, %arg2, %arg3) {enzymexla.require_jit_ordering}

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[BUFFER:.*]]: tensor<4xf64>, %[[DST:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) {
// NCCL-NEXT: comm.nccl.send %[[BUFFER]], %[[DST]], %[[COMM]] : tensor<4xf64>, tensor<i32>, !comm.nccl.comm
// NCCL-NEXT: return
// NCCL-NEXT: }
