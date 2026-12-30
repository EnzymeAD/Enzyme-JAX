// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s -split-input-file | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_STATUSES_IGNORE=0x0" --lower-comm-to-jit %s -split-input-file | FileCheck %s --check-prefix=JIT
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_STATUSES_IGNORE=0x0" --lower-comm-to-jit="mpi_request_width=32" %s -split-input-file | FileCheck %s --check-prefix=JIT32

func.func @single(%req : !comm.mpi.request, %buf : tensor<4xf32>) -> tensor<4xf32> {
    %0 = comm.mpi.waitall requests = (%req), buffers = (%buf) : tensor<4xf32>
    return %0 : tensor<4xf32>
}

// SHLO-LABEL: func.func @single
// SHLO-SAME:                   (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// SHLO-NEXT: %[[DONE:.*]] = stablehlo.custom_call @MpiWaitall(%[[REQ]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]{{.*}} : (tensor<i64>) -> tensor<i64>
// SHLO-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]] : tensor<4xf32>, tensor<i64>
// SHLO-NEXT: return %[[BARRIER]]#0 : tensor<4xf32>

// JIT-LABEL: llvm.func @MPI_Waitall
// JIT-SAME:                        (i32, !llvm.ptr, !llvm.ptr) -> i32
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Waitall_1
// JIT-SAME:                                                 (%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree}) attributes {enzymexla.comm} {
// JIT:          llvm.call @MPI_Waitall
// JIT:          llvm.inline_asm has_side_effects "", "r,~{memory}" %arg1 : (!llvm.ptr) -> ()
// JIT-LABEL: func.func @single
// JIT-SAME:                   (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// JIT-NEXT: %[[DONE:.*]] = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_1 (%[[REQ]], %[[BUF]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>, tensor<4xf32>) -> tensor<4xf32>
// JIT-NEXT: return %[[DONE]] : tensor<4xf32>

// -----

func.func @multiple(%req1 : !comm.mpi.request, %req2 : !comm.mpi.request, %buf1 : tensor<4xf32>, %buf2 : tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
    %0:2 = comm.mpi.waitall requests = (%req1, %req2), buffers = (%buf1, %buf2) : tensor<4xf32>, tensor<8xi32>
    return %0#0, %0#1 : tensor<4xf32>, tensor<8xi32>
}

// SHLO-LABEL: func.func @multiple
// SHLO-SAME:                     (%[[REQ1:.*]]: tensor<i64>, %[[REQ2:.*]]: tensor<i64>, %[[BUF1:.*]]: tensor<4xf32>, %[[BUF2:.*]]: tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
// SHLO-NEXT: %[[DONE:.*]]:2 = stablehlo.custom_call @MpiWaitall(%[[REQ1]], %[[REQ2]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]{{.*}} : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
// SHLO-NEXT: %[[BARRIER:.*]]:4 = stablehlo.optimization_barrier %[[BUF1]], %[[BUF2]], %[[DONE]]#0, %[[DONE]]#1 : tensor<4xf32>, tensor<8xi32>, tensor<i64>, tensor<i64>
// SHLO-NEXT: return %[[BARRIER]]#0, %[[BARRIER]]#1 : tensor<4xf32>, tensor<8xi32>

// JIT-LABEL: llvm.func @MPI_Waitall
// JIT-SAME:                        (i32, !llvm.ptr, !llvm.ptr) -> i32
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Waitall_2
// JIT-SAME:                                            (%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree}) attributes {enzymexla.comm} {
// JIT:       llvm.call @MPI_Waitall
// JIT:       llvm.inline_asm has_side_effects "", "r,~{memory}" %arg2 : (!llvm.ptr) -> ()
// JIT:       llvm.inline_asm has_side_effects "", "r,~{memory}" %arg3 : (!llvm.ptr) -> ()
// JIT-NEXT:   llvm.return
// JIT-NEXT: }
// JIT-LABEL: func.func @multiple
// JIT-SAME:                     (%[[REQ1:.*]]: tensor<i64>, %[[REQ2:.*]]: tensor<i64>, %[[BUF1:.*]]: tensor<4xf32>, %[[BUF2:.*]]: tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
// JIT-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_2 (%[[REQ1]], %[[REQ2]], %[[BUF1]], %[[BUF2]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 3, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>, tensor<i64>, tensor<4xf32>, tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>)
// JIT-NEXT: return %[[DONE]]#0, %[[DONE]]#1 : tensor<4xf32>, tensor<8xi32>

// JIT32-LABEL: llvm.func private @enzymexla_jitwrap_MPI_Waitall_2
// JIT32:         %1 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
// JIT32-NEXT:    %2 = llvm.load %arg0 : !llvm.ptr -> i32
// JIT32-LABEL: func.func @multiple
// JIT32-SAME:                     (%[[REQ1:.*]]: tensor<i32>, %[[REQ2:.*]]: tensor<i32>, %[[BUF1:.*]]: tensor<4xf32>, %[[BUF2:.*]]: tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
// JIT32-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_2 (%[[REQ1]], %[[REQ2]], %[[BUF1]], %[[BUF2]]) {{.*}} : (tensor<i32>, tensor<i32>, tensor<4xf32>, tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>)
// JIT32-NEXT: return %[[DONE]]#0, %[[DONE]]#1 : tensor<4xf32>, tensor<8xi32>
