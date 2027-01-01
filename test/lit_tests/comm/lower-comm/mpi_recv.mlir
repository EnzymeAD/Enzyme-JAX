// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_DOUBLE=0x3,MPI_Recv=0x1,MPI_STATUS_IGNORE=0x2" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl %s | FileCheck %s --check-prefix=NCCL

func.func @main(%src: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf64> {
    %0 = comm.mpi.recv %src, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> tensor<4xf64>
    return %0 : tensor<4xf64>
}

// SHLO: func.func @main(%[[DST:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> tensor<4xf64> {
// SHLO-NEXT: stablehlo.custom_call @MpiRecv(%[[DST]], %[[TAG]], %[[COMM]]) {has_side_effect = true} : (tensor<i32>, tensor<i32>, tensor<i64>) -> tensor<4xf64>

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Recv(%arg0: !llvm.ptr {llvm.nofree, llvm.writeonly}
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg1 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg2 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[SRC:.*]] = llvm.load %arg3 : !llvm.ptr -> i32
// JIT-DAG: %[[TAG:.*]] = llvm.load %arg4 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg5 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[STATUS_INT:.*]] = llvm.mlir.constant(2 : i64) : i64
// JIT-DAG: %[[STATUS:.*]] = llvm.inttoptr %[[STATUS_INT]] : i64 to !llvm.ptr
// JIT: llvm.call @MPI_Recv(%arg0, %[[COUNT]], %[[DATATYPE]], %[[SRC]], %[[TAG]], %[[COMM]], %[[STATUS]])
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<3> : tensor<i64>
// JIT-DAG: %[[BUFFER:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Recv (%[[BUFFER]], %[[COUNT]], %[[DATATYPE]], %arg0, %arg1, %arg2) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[SRC:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf64> {
// NCCL-NEXT: %[[BUFFER:.*]] = comm.nccl.recv %[[SRC]], %[[COMM]] : (tensor<i32>, !comm.nccl.comm) -> tensor<4xf64>
// NCCL-NEXT: return %[[BUFFER]] : tensor<4xf64>
// NCCL-NEXT: }
