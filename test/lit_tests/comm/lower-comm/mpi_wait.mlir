// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_STATUS_IGNORE=0x0" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_STATUS_IGNORE=0x0,MPI_Wait=0x1" --lower-comm-to-jit --lower-jit="jit=false" --lower-call-ordered %s | FileCheck %s --check-prefix=LOWERED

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
// JIT-LABEL: llvm.func @enzymexla_jitwrap_MPI_Wait
// JIT-SAME:                                       (%arg0: !llvm.ptr) attributes {enzymexla.comm} {
// JIT:   %2 = llvm.call @MPI_Wait(%arg0, %1) : (!llvm.ptr, !llvm.ptr) -> i32
// JIT-NEXT: llvm.return

// The wait only takes the request. The buffer is tied to the token the wait
// returns, so that its uses are not scheduled before the wait.
// JIT-LABEL: func.func @main
// JIT-SAME:                 (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// JIT-NEXT: %[[RESULT:.*]] = enzymexla.call_ordered -> tensor<4xf32> {
// JIT-NEXT: ^bb0(%[[TOKEN:.*]]: !stablehlo.token):
// JIT-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[REQ]], %[[TOKEN]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> : (tensor<i64>, !stablehlo.token) -> (tensor<i64>, !stablehlo.token)
// JIT-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]]#1 : tensor<4xf32>, !stablehlo.token
// JIT-NEXT: enzymexla.call_ordered_yield %[[BARRIER]]#1, %[[BARRIER]]#0 : tensor<4xf32>
// JIT-NEXT: }
// JIT-NEXT: return %[[RESULT]] : tensor<4xf32>

// LOWERED-LABEL: func.func @main
// LOWERED-SAME: (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// LOWERED-NEXT: %[[TOKEN:.*]] = stablehlo.after_all : !stablehlo.token
// LOWERED-NEXT: %[[DONE:.*]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[REQ]], %[[TOKEN]])
// LOWERED-SAME: : (tensor<i64>, !stablehlo.token) -> (tensor<i64>, !stablehlo.token)
// LOWERED-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]]#1 : tensor<4xf32>, !stablehlo.token
// LOWERED-NEXT: return %[[BARRIER]]#0 : tensor<4xf32>
