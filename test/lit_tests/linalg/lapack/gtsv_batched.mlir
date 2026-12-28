// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cuda" %s | FileCheck %s --check-prefix=CUDA

func.func @main(%dl: tensor<4x3x64xf64>, %d: tensor<4x3x64xf64>, %du: tensor<4x3x64xf64>, %b: tensor<4x3x64x1xf64>) -> (tensor<4x3x64x1xf64>, tensor<4x3xi32>) {
  %0:2 = enzymexla.lapack.gtsv %dl, %d, %du, %b : (tensor<4x3x64xf64>, tensor<4x3x64xf64>, tensor<4x3x64xf64>, tensor<4x3x64x1xf64>) -> (tensor<4x3x64x1xf64>, tensor<4x3xi32>)
  return %0#0, %0#1 : tensor<4x3x64x1xf64>, tensor<4x3xi32>
}

// CPU: llvm.func @enzymexla_lapack_dgtsv_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CPU-NEXT: llvm.func private @enzymexla_lapack_dgtsv_wrapper(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree}, %arg5: !llvm.ptr {llvm.nofree}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: %[[SUBDIAGONAL:.+]] = llvm.getelementptr %arg2[1] : (!llvm.ptr) -> !llvm.ptr, f64
// CPU-NEXT: llvm.call @enzymexla_lapack_dgtsv_(%arg0, %arg1, %[[SUBDIAGONAL]], %arg3, %arg4, %arg5, %arg6, %arg7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_lapack_dgtsv_wrapper_batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree}, %arg5: !llvm.ptr {llvm.nofree}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR2:.+]] = llvm.getelementptr inbounds %arg2[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i8>
// CPU-NEXT: %[[PTR3:.+]] = llvm.getelementptr inbounds %arg3[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i8>
// CPU-NEXT: %[[PTR4:.+]] = llvm.getelementptr inbounds %arg4[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i8>
// CPU-NEXT: %[[PTR5:.+]] = llvm.getelementptr inbounds %arg5[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i8>
// CPU-NEXT: %[[PTR7:.+]] = llvm.getelementptr inbounds %arg7[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CPU-NEXT: llvm.call @enzymexla_lapack_dgtsv_wrapper(%arg0, %arg1, %[[PTR2]], %[[PTR3]], %[[PTR4]], %[[PTR5]], %arg6, %[[PTR7]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64xf64>, %arg1: tensor<4x3x64xf64>, %arg2: tensor<4x3x64xf64>, %arg3: tensor<4x3x64x1xf64>) -> (tensor<4x3x64x1xf64>, tensor<4x3xi32>) {
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[NRHS:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<4x3xi64>
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_lapack_dgtsv_wrapper_batched (%[[N]], %[[NRHS]], %arg0, %arg1, %arg2, %arg3, %[[N]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 7, operand_tuple_indices = []>], xla_side_effect_free>
// CPU-NEXT: %[[INFO32:.+]] = stablehlo.convert %[[CALL]]#4 : (tensor<4x3xi64>) -> tensor<4x3xi32>
// CPU-NEXT: return %[[CALL]]#3, %[[INFO32]] : tensor<4x3x64x1xf64>, tensor<4x3xi32>




// CUDA: func.func @main(%[[ARG0:[^:]+]]: tensor<4x3x64xf64>, %[[ARG1:[^:]+]]: tensor<4x3x64xf64>, %[[ARG2:[^:]+]]: tensor<4x3x64xf64>, %[[ARG3:[^:]+]]: tensor<4x3x64x1xf64>) -> (tensor<4x3x64x1xf64>, tensor<4x3xi32>) {
// CUDA-NEXT: %[[CONSTANT_0:.*]] = stablehlo.constant dense<true> : tensor<i1>
// CUDA-NEXT: %[[CUSTOM_CALL_0:.*]] = stablehlo.custom_call @cusparse_gtsv2_ffi(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) {api_version = 4 : i32, operand_layouts = [dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 3, operand_tuple_indices = []>], result_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>]} : (tensor<4x3x64xf64>, tensor<4x3x64xf64>, tensor<4x3x64xf64>, tensor<4x3x64x1xf64>) -> tensor<4x3x64x1xf64>
// CUDA-NEXT: %[[REAL_0:.*]] = stablehlo.real %[[CUSTOM_CALL_0]] : tensor<4x3x64x1xf64>
// CUDA-NEXT: %[[IS_FINITE_0:.*]] = stablehlo.is_finite %[[REAL_0]] : (tensor<4x3x64x1xf64>) -> tensor<4x3x64x1xi1>
// CUDA-NEXT: %[[IMAG_0:.*]] = stablehlo.imag %[[CUSTOM_CALL_0]] : tensor<4x3x64x1xf64>
// CUDA-NEXT: %[[IS_FINITE_1:.*]] = stablehlo.is_finite %[[IMAG_0]] : (tensor<4x3x64x1xf64>) -> tensor<4x3x64x1xi1>
// CUDA-NEXT: %[[AND_0:.*]] = stablehlo.and %[[IS_FINITE_0]], %[[IS_FINITE_1]] : tensor<4x3x64x1xi1>
// CUDA-NEXT: %[[REDUCE_0:.*]] = stablehlo.reduce(%[[AND_0]] init: %[[CONSTANT_0]]) applies stablehlo.and across dimensions = [2, 3] : (tensor<4x3x64x1xi1>, tensor<i1>) -> tensor<4x3xi1>
// CUDA-NEXT: %[[NOT_0:.*]] = stablehlo.not %[[REDUCE_0]] : tensor<4x3xi1>
// CUDA-NEXT: %[[CONVERT_0:.*]] = stablehlo.convert %[[NOT_0]] : (tensor<4x3xi1>) -> tensor<4x3xi32>
// CUDA-NEXT: return %[[CUSTOM_CALL_0]], %[[CONVERT_0]] : tensor<4x3x64x1xf64>, tensor<4x3xi32>
// CUDA-NEXT: }
