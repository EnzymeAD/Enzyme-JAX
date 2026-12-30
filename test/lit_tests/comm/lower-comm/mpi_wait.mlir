// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_STATUS_IGNORE=0x0" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT

func.func @main(%req : !comm.mpi.request, %buf : tensor<4xf32>) -> tensor<4xf32> {
    %0 = comm.mpi.wait %req, %buf : tensor<4xf32>
    return %0 : tensor<4xf32>
}

// SHLO-LABEL: func.func @main
// SHLO-SAME:                 (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// SHLO-NEXT: %[[DONE:.*]] = stablehlo.custom_call @MpiWait(%[[REQ]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]{{.*}} : (tensor<i64>) -> tensor<i64>
// SHLO-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]] : tensor<4xf32>, tensor<i64>
// SHLO-NEXT: return %[[BARRIER]]#0 : tensor<4xf32>

// JIT-LABEL: llvm.func @MPI_Wait
// JIT-SAME:                     (!llvm.ptr, !llvm.ptr) -> i32
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Wait
// JIT-SAME:                                       (%arg0: !llvm.ptr {llvm.nofree}, %arg1: !llvm.ptr {llvm.nofree}) attributes {enzymexla.comm} {
// JIT:   %2 = llvm.call @MPI_Wait(%arg0, %1) : (!llvm.ptr, !llvm.ptr) -> i32
// JIT:   llvm.inline_asm has_side_effects "", "r,~{memory}" %arg1 : (!llvm.ptr) -> ()
// JIT-LABEL: func.func @main
// JIT-SAME:                 (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// JIT-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[REQ]], %[[BUF]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>, tensor<4xf32>) -> (tensor<i64>, tensor<4xf32>)
// JIT-NEXT: return %[[DONE]]#1 : tensor<4xf32>
