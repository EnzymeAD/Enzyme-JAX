// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_DOUBLE=0x2" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_DOUBLE=0x2" --lower-comm-to-jit="mpi_request_width=32" %s | FileCheck %s --check-prefix=JIT32

func.func @main(%buffer: tensor<4xf64>, %dst: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> !comm.mpi.request {
    %buffer_alias, %0 = comm.mpi.isend %buffer, %dst, %tag, %comm : (tensor<4xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request)
    return %0 : !comm.mpi.request
}

// SHLO: func.func @main(%[[BUFFER:.*]]: tensor<4xf64>, %[[DST:.*]]: tensor<i32>, %[[TAG:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> tensor<i64> {
// SHLO-NEXT: %[[v0:[^:]+]]:2 = stablehlo.custom_call @MpiIsend(%[[BUFFER]], %[[DST]], %[[TAG]], %[[COMM]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>]{{.*}} : (tensor<4xf64>, tensor<i32>, tensor<i32>, tensor<i64>) -> (tensor<4xf64>, tensor<i64>)
// SHLO-NEXT: return %[[v0]]#1 : tensor<i64>

// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Isend(
// JIT-DAG: %[[COUNT:.*]] = llvm.load %arg1 : !llvm.ptr -> i32
// JIT-DAG: %[[DATATYPE:.*]] = llvm.load %arg2 : !llvm.ptr -> !llvm.ptr
// JIT-DAG: %[[DST:.*]] = llvm.load %arg3 : !llvm.ptr -> i32
// JIT-DAG: %[[TAG:.*]] = llvm.load %arg4 : !llvm.ptr -> i32
// JIT-DAG: %[[COMM:.*]] = llvm.load %arg5 : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @MPI_Isend(%arg0, %[[COUNT]], %[[DATATYPE]], %[[DST]], %[[TAG]], %[[COMM]], %arg6)
// JIT-LABEL: func.func @main
// JIT-DAG: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-DAG: %[[DATATYPE:.*]] = stablehlo.constant dense<2> : tensor<i64>
// JIT-DAG: %[[REQUEST:.*]] = stablehlo.constant dense<-1> : tensor<i64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Isend (%arg0, %[[COUNT]], %[[DATATYPE]], %arg1, %arg2, %arg3, %[[REQUEST]]) <{{.*}}operand_index = 0,{{.*}}operand_index = 6,{{.*}}> {enzymexla.require_jit_ordering}

// Only the request type changes.
// JIT32-LABEL: func.func @main
// JIT32: %[[REQUEST:.*]] = stablehlo.constant dense<-1> : tensor<i32>
// JIT32: enzymexla.jit_call @enzymexla_jitwrap_MPI_Isend ({{.*}}, %[[REQUEST]]) {{.*}} -> (tensor<4xf64>, tensor<i32>)
