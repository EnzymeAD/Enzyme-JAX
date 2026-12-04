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
// JIT-LABEL: llvm.func @enzymexla_jitwrap_MPI_Waitall_1
// JIT-SAME:                                                 (%arg0: !llvm.ptr) attributes {enzymexla.comm} {
// JIT-LABEL: func.func @single
// JIT-SAME:                   (%[[REQ:.*]]: tensor<i64>, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
// JIT-NEXT: %[[DONE:.*]] = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_1 (%[[REQ]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>) -> tensor<i64>
// JIT-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUF]], %[[DONE]] : tensor<4xf32>, tensor<i64>
// JIT-NEXT: return %[[BARRIER]]#0 : tensor<4xf32>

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
// JIT-LABEL: llvm.func @enzymexla_jitwrap_MPI_Waitall_2
// JIT-SAME:                                            (%arg0: !llvm.ptr, %arg1: !llvm.ptr) attributes {enzymexla.comm} {
// JIT-NEXT:   %0 = llvm.mlir.constant(2 : i32) : i32
// JIT-NEXT:   %1 = llvm.alloca %0 x i64 : (i32) -> !llvm.ptr
// JIT-NEXT:   %2 = llvm.load %arg0 : !llvm.ptr -> i64
// JIT-NEXT:   %3 = llvm.getelementptr %1[0] : (!llvm.ptr) -> !llvm.ptr, i64
// JIT-NEXT:   llvm.store %2, %3 : i64, !llvm.ptr
// JIT-NEXT:   %4 = llvm.load %arg1 : !llvm.ptr -> i64
// JIT-NEXT:   %5 = llvm.getelementptr %1[1] : (!llvm.ptr) -> !llvm.ptr, i64
// JIT-NEXT:   llvm.store %4, %5 : i64, !llvm.ptr
// JIT-NEXT:   %6 = llvm.mlir.constant(0 : i64) : i64
// JIT-NEXT:   %7 = llvm.inttoptr %6 : i64 to !llvm.ptr
// JIT-NEXT:   %8 = llvm.call @MPI_Waitall(%0, %1, %7) : (i32, !llvm.ptr, !llvm.ptr) -> i32
// JIT-NEXT:   llvm.return
// JIT-NEXT: }
// JIT-LABEL: func.func @multiple
// JIT-SAME:                     (%[[REQ1:.*]]: tensor<i64>, %[[REQ2:.*]]: tensor<i64>, %[[BUF1:.*]]: tensor<4xf32>, %[[BUF2:.*]]: tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
// JIT-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_2 (%[[REQ1]], %[[REQ2]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
// JIT-NEXT: %[[BARRIER:.*]]:4 = stablehlo.optimization_barrier %[[BUF1]], %[[BUF2]], %[[DONE]]#0, %[[DONE]]#1 : tensor<4xf32>, tensor<8xi32>, tensor<i64>, tensor<i64>
// JIT-NEXT: return %[[BARRIER]]#0, %[[BARRIER]]#1 : tensor<4xf32>, tensor<8xi32>

// JIT32-LABEL: llvm.func @enzymexla_jitwrap_MPI_Waitall_2
// JIT32:         %1 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
// JIT32-NEXT:    %2 = llvm.load %arg0 : !llvm.ptr -> i32
// JIT32-LABEL: func.func @multiple
// JIT32-SAME:                     (%[[REQ1:.*]]: tensor<i32>, %[[REQ2:.*]]: tensor<i32>, %[[BUF1:.*]]: tensor<4xf32>, %[[BUF2:.*]]: tensor<8xi32>) -> (tensor<4xf32>, tensor<8xi32>) {
// JIT32-NEXT: %[[DONE:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_2 (%[[REQ1]], %[[REQ2]]) {{.*}} : (tensor<i32>, tensor<i32>) -> (tensor<i32>, tensor<i32>)
// JIT32-NEXT: %[[BARRIER:.*]]:4 = stablehlo.optimization_barrier %[[BUF1]], %[[BUF2]], %[[DONE]]#0, %[[DONE]]#1 : tensor<4xf32>, tensor<8xi32>, tensor<i32>, tensor<i32>
// JIT32-NEXT: return %[[BARRIER]]#0, %[[BARRIER]]#1 : tensor<4xf32>, tensor<8xi32>

// -----

func.func @legacy(%req1 : !comm.mpi.request, %req2 : !comm.mpi.request) {
    comm.mpi.waitall %req1, %req2 : !comm.mpi.request, !comm.mpi.request
    return
}

// SHLO-LABEL: func.func @legacy
// SHLO-SAME:                   (%[[REQ1:.*]]: tensor<i64>, %[[REQ2:.*]]: tensor<i64>) {
// SHLO-NEXT: stablehlo.custom_call @MpiWaitall(%[[REQ1]], %[[REQ2]]) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]{{.*}} : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
// SHLO-NEXT: return

// JIT-LABEL: func.func @legacy
// JIT-SAME:                   (%[[REQ1:.*]]: tensor<i64>, %[[REQ2:.*]]: tensor<i64>) {
// JIT-NEXT: enzymexla.jit_call @enzymexla_jitwrap_MPI_Waitall_2 (%[[REQ1]], %[[REQ2]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
// JIT-NEXT: return
