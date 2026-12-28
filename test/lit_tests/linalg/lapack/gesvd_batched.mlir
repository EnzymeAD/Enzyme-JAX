// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CUDA

func.func @main(%arg0: tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>) {
  %0:4 = enzymexla.lapack.gesvd %arg0 : (tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>
}

// CPU: llvm.func @enzymexla_lapack_sgesvd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapack_sgesvd_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg10: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg11: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU: %[[LWORK:.+]] = llvm.alloca %{{.+}} x i64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.store %{{.+}}, %[[LWORK]] : i64, !llvm.ptr
// CPU-NEXT: %[[QUERY:.+]] = llvm.alloca %{{.+}} x f32 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_sgesvd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %[[QUERY]], %[[LWORK]], %arg11, %{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
// CPU-NEXT: %[[OPTIMAL:.+]] = llvm.load %[[QUERY]] : !llvm.ptr -> f32
// CPU-NEXT: %[[SIZE:.+]] = llvm.fptosi %[[OPTIMAL]] : f32 to i64
// CPU-NEXT: llvm.store %[[SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU: %[[WORK:.+]] = llvm.alloca %{{.+}} x f32 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_sgesvd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %[[WORK]], %[[LWORK]], %arg11, %{{.+}}, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgesvd__batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg10: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg11: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR4:.+]] = llvm.getelementptr inbounds %arg4[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16384 x i8>
// CPU-NEXT: %[[PTR6:.+]] = llvm.getelementptr inbounds %arg6[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i8>
// CPU-NEXT: %[[PTR7:.+]] = llvm.getelementptr inbounds %arg7[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16384 x i8>
// CPU-NEXT: %[[PTR9:.+]] = llvm.getelementptr inbounds %arg9[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16384 x i8>
// CPU-NEXT: %[[PTR11:.+]] = llvm.getelementptr inbounds %arg11[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CPU-NEXT: llvm.call @enzymexla_wrapper_lapack_sgesvd_(%arg0, %arg1, %arg2, %arg3, %[[PTR4]], %arg5, %[[PTR6]], %[[PTR7]], %arg8, %[[PTR9]], %arg10, %[[PTR11]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>) {
// CPU-DAG: %[[JOB:.+]] = stablehlo.constant dense<83> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[S:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x3x64xf32>
// CPU-DAG: %[[U:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x3x64x64xf32>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_wrapper_lapack_sgesvd__batched (%[[JOB]], %[[JOB]], %[[M]], %[[M]], %arg0, %[[M]], %[[S]], %[[U]], %[[M]], %[[U]], %[[M]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 6, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 7, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 9, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 11, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#2, %[[CALL]]#1, %[[CALL]]#3, %[[CALL]]#4 : tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>

// CUDA: func.func @main(%arg0: tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>) {
// CUDA-NEXT:   %0:5 = stablehlo.custom_call @cusolver_gesvd_ffi(%arg0) {api_version = 4 : i32, backend_config = {compute_uv = true, full_matrices = false, transposed = false}, operand_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>], result_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[1, 0]> : tensor<2xindex>]} : (tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi32>)
// CUDA-NEXT:   %1 = stablehlo.convert %0#4 : (tensor<4x3xi32>) -> tensor<4x3xi64>
// CUDA-NEXT:   return %0#2, %0#1, %0#3, %1 : tensor<4x3x64x64xf32>, tensor<4x3x64xf32>, tensor<4x3x64x64xf32>, tensor<4x3xi64>
// CUDA-NEXT: }
