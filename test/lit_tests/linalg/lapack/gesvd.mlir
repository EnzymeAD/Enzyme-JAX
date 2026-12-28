// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CUDA

module {
  func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>) {
    %0:4 = enzymexla.lapack.gesvd %arg0 : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>
  }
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
// CPU: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>) {
// CPU-DAG: %[[JOB:.+]] = stablehlo.constant dense<83> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[S:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<64xf32>
// CPU-DAG: %[[U:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<64x64xf32>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_wrapper_lapack_sgesvd_ (%[[JOB]], %[[JOB]], %[[M]], %[[M]], %arg0, %[[M]], %[[S]], %[[U]], %[[M]], %[[U]], %[[M]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 6, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 7, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 9, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 11, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#2, %[[CALL]]#1, %[[CALL]]#3, %[[CALL]]#4 : tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>

// CUDA: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>) {
// CUDA-NEXT:   %0:5 = stablehlo.custom_call @cusolver_gesvd_ffi(%arg0) {api_version = 4 : i32, backend_config = {compute_uv = true, full_matrices = false, transposed = false}, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<i32>)
// CUDA-NEXT:   %1 = stablehlo.convert %0#4 : (tensor<i32>) -> tensor<i64>
// CUDA-NEXT:   return %0#2, %0#1, %0#3, %1 : tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>, tensor<i64>
// CUDA-NEXT: }

module {
  func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xf64>, tensor<64x64xf64>, tensor<i64>) {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_dgesvd_
    %0:4 = enzymexla.lapack.gesvd %arg0 : (tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xf64>, tensor<64x64xf64>, tensor<i64>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xf64>, tensor<64xf64>, tensor<64x64xf64>, tensor<i64>
  }
}

module {
  func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xf32>, tensor<64x64xcomplex<f32>>, tensor<i64>) {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_cgesvd_
    %0:4 = enzymexla.lapack.gesvd %arg0 : (tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xf32>, tensor<64x64xcomplex<f32>>, tensor<i64>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xcomplex<f32>>, tensor<64xf32>, tensor<64x64xcomplex<f32>>, tensor<i64>
  }
}

module {
  // complex ones have rwork as extra argument
  // CPU: llvm.func @enzymexla_lapack_zgesvd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_zgesvd_
  func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>) {
    %0:4 = enzymexla.lapack.gesvd %arg0 : (tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xcomplex<f64>>, tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>
  }
}
