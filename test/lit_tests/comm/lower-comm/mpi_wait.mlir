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
// JIT-LABEL: llvm.func @enzymexla_jitwrap_MPI_Wait
// JIT-SAME:                                       (%arg0: !llvm.ptr) attributes {enzymexla.comm} {
// JIT-NEXT:   %0 = llvm.mlir.constant(0 : i64) : i64
// JIT-NEXT:   %1 = llvm.inttoptr %0 : i64 to !llvm.ptr
// JIT-NEXT:   %2 = llvm.call @MPI_Wait(%arg0, %1) : (!llvm.ptr, !llvm.ptr) -> i32
// JIT-NEXT:   llvm.return
// JIT-NEXT: }
// JIT-LABEL: func.func @main
// JIT-SAME:                 (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// JIT-NEXT: %[[DONE:.*]] = enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[REQ]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>) -> tensor<i64>
// JIT-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]] : tensor<4xf32>, tensor<i64>
// JIT-NEXT: return %[[BARRIER]]#0 : tensor<4xf32>

func.func @legacy(%req : !comm.mpi.request) {
    comm.mpi.wait %req : !comm.mpi.request
    return
}

// SHLO-LABEL: func.func @legacy
// SHLO-SAME:                   (%[[REQ:.*]]: tensor<i64>) {
// SHLO-NEXT: stablehlo.custom_call @MpiWait(%[[REQ]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]{{.*}} : (tensor<i64>) -> tensor<i64>
// SHLO-NEXT: return

// JIT-LABEL: func.func @legacy
// JIT-SAME:                   (%[[REQ:.*]]: tensor<i64>) {
// JIT-NEXT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[REQ]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>) -> tensor<i64>
// JIT-NEXT: return
