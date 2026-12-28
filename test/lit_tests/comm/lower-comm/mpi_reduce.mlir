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

// JIT-LABEL: llvm.func @MPI_Reduce
// JIT-SAME: (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> i32
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Reduce
// JIT-SAME: (%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}) attributes {enzymexla.comm} {
// JIT-NEXT:   %0 = llvm.load %arg2 : !llvm.ptr -> i32
// JIT-NEXT:   %1 = llvm.load %arg3 : !llvm.ptr -> !llvm.ptr
// JIT-NEXT:   %2 = llvm.load %arg4 : !llvm.ptr -> !llvm.ptr
// JIT-NEXT:   %3 = llvm.load %arg5 : !llvm.ptr -> i32
// JIT-NEXT:   %4 = llvm.load %arg6 : !llvm.ptr -> !llvm.ptr
// JIT-NEXT:   %5 = llvm.call @MPI_Reduce(%arg0, %arg1, %0, %1, %2, %3, %4) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> i32
// JIT-NEXT:   llvm.return
// JIT-NEXT: }
// JIT-LABEL: func.func @main
// JIT-SAME: (%[[BUF:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: tensor<i64>) -> tensor<4xf64> {
// JIT-NEXT: %[[RECVBUF:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// JIT-NEXT: %[[COUNT:.*]] = stablehlo.constant dense<4> : tensor<i32>
// JIT-NEXT: %[[DATATYPE:.*]] = stablehlo.constant dense<4> : tensor<i64>
// JIT-NEXT: %[[OP:.*]] = stablehlo.constant dense<3> : tensor<i64>
// JIT-NEXT: %[[v0:.*]] = enzymexla.jit_call @enzymexla_jitwrap_MPI_Reduce (%[[BUF]], %[[RECVBUF]], %[[COUNT]], %[[DATATYPE]], %[[OP]], %[[ROOT]], %[[COMM]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<4xf64>, tensor<4xf64>, tensor<i32>, tensor<i64>, tensor<i64>, tensor<i32>, tensor<i64>) -> tensor<4xf64>
// JIT-NEXT: return %[[v0]] : tensor<4xf64>

// NCCL-LABEL: func.func @main
// NCCL-SAME: (%[[BUF:.*]]: tensor<4xf64>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf64> {
// NCCL-NEXT: %[[RESULT:.*]] = comm.nccl.reduce %[[BUF]], <ncclSum>, %[[ROOT]], %[[COMM]] : tensor<4xf64>
// NCCL-NEXT: return %[[RESULT]] : tensor<4xf64>
// NCCL-NEXT: }
