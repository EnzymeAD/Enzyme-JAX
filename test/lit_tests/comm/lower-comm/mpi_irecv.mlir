// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_DOUBLE=0x3,MPI_Irecv=0x1" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT

func.func @main(%src: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request) {
    %0:2 = comm.mpi.irecv %src, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request)
    return %0#0, %0#1 : tensor<4xf64>, !comm.mpi.request
}

// SHLO: func.func @main(%[[DST:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> (tensor<4xf64>, tensor<i64>) {
// SHLO-NEXT: stablehlo.custom_call @MpiIrecv(%[[DST]], %[[TAG]], %[[COMM]]) {has_side_effect = true} : (tensor<i32>, tensor<i32>, tensor<i64>) -> (tensor<4xf64>, tensor<i64>)

// MPI still writes the buffer after the call returns, so it is not `writeonly`
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Irecv(%arg0: !llvm.ptr {llvm.nofree},
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg1 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg2 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[SRC:.*]] = llvm.load %arg3 : !llvm.ptr -> i32
// JIT-DAG: %[[TAG:.*]] = llvm.load %arg4 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg5 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Irecv(%arg0, %[[COUNT]], %[[DATATYPE]], %[[SRC]], %[[TAG]], %[[COMM]], %arg6)
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<3> : tensor<i64>
// JIT-DAG: %[[BUFFER:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// JIT-DAG: %[[REQUEST:.*]] = stablehlo.constant dense<-1> : tensor<i64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Irecv (%[[BUFFER]], %[[COUNT]], %[[DATATYPE]], %arg0, %arg1, %arg2, %[[REQUEST]]) <{{.*}}operand_index = 0,{{.*}}operand_index = 6,{{.*}}> {enzymexla.require_jit_ordering}
