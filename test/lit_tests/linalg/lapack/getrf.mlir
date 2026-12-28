// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

module {
  func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgetrf_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CPU-NEXT: llvm.func private @enzymexla_lapack_sgetrf_wrapper(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: llvm.call @enzymexla_lapack_sgetrf_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
// CPU-DAG: %[[C1:[^ :]+]] = stablehlo.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]> : tensor<64xi64>
// CPU-DAG: %[[C2:[^ :]+]] = stablehlo.constant dense<1> : tensor<i32>
// CPU-DAG: %[[C3:[^ :]+]] = stablehlo.constant dense<64> : tensor<i32>
// CPU-DAG: %[[C4:[^ :]+]] = stablehlo.constant dense<1> : tensor<64xi64>
// CPU-DAG: %[[C5:[^ :]+]] = stablehlo.constant dense<0> : tensor<i32>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[PIVOT:.+]] = stablehlo.constant dense<-1> : tensor<64xi64>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_lapack_sgetrf_wrapper (%[[M]], %[[M]], %arg0, %[[M]], %[[PIVOT]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 5, operand_tuple_indices = []>], xla_side_effect_free>
// CPU-NEXT: %[[V7:[^ :]+]] = stablehlo.subtract %[[CALL]]#1, %[[C4]] : tensor<64xi64>
// CPU-NEXT: %[[V8:[^ :]+]]:2 = stablehlo.while(%[[V9:[^ :]+]] = %[[C5]], %[[V10:[^ :]+]] = %[[C1]]) : tensor<i32>, tensor<64xi64>
// CPU-NEXT: cond {
// CPU-NEXT: %[[V11:[^ :]+]] = stablehlo.compare LT, %[[V9]], %[[C3]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CPU-NEXT: stablehlo.return %[[V11]] : tensor<i1>
// CPU-NEXT: } do {
// CPU-NEXT: %[[V12:[^ :]+]] = stablehlo.add %[[V9]], %[[C2]] {enzymexla.bounds = {{\[\[}}1 : i32, 64 : i32]]} : tensor<i32>
// CPU-NEXT: %[[V13:[^ :]+]] = stablehlo.dynamic_slice %[[V7]], %[[V9]], sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
// CPU-NEXT: %[[V14:[^ :]+]] = stablehlo.dynamic_slice %[[V10]], %[[V9]], sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
// CPU-NEXT: %[[V15:[^ :]+]] = stablehlo.reshape %[[V13]] : (tensor<1xi64>) -> tensor<i64>
// CPU-NEXT: %[[V16:[^ :]+]] = stablehlo.dynamic_slice %[[V10]], %[[V15]], sizes = [1] : (tensor<64xi64>, tensor<i64>) -> tensor<1xi64>
// CPU-NEXT: %[[V17:[^ :]+]] = stablehlo.dynamic_update_slice %[[V10]], %[[V16]], %[[V9]] : (tensor<64xi64>, tensor<1xi64>, tensor<i32>) -> tensor<64xi64>
// CPU-NEXT: %[[V18:[^ :]+]] = stablehlo.dynamic_update_slice %[[V17]], %[[V14]], %[[V15]] : (tensor<64xi64>, tensor<1xi64>, tensor<i64>) -> tensor<64xi64>
// CPU-NEXT: stablehlo.return %[[V12]], %[[V18]] : tensor<i32>, tensor<64xi64>
// CPU-NEXT: }
// CPU-NEXT: %[[V19:[^ :]+]] = stablehlo.add %[[V8]]#1, %[[C4]] : tensor<64xi64>
// CPU-NEXT: %[[V20:[^ :]+]] = stablehlo.convert %[[CALL]]#1 : (tensor<64xi64>) -> tensor<64xi32>
// CPU-NEXT: %[[V21:[^ :]+]] = stablehlo.convert %[[V19]] : (tensor<64xi64>) -> tensor<64xi32>
// CPU-NEXT: %[[V22:[^ :]+]] = stablehlo.convert %[[CALL]]#2 : (tensor<i64>) -> tensor<i32>
// CPU-NEXT: return %[[CALL]]#0, %[[V20]], %[[V21]], %[[V22]] : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>

// CUDA: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
// CUDA-NEXT:     %c = stablehlo.constant dense<1> : tensor<64xi32>
// CUDA-NEXT:     %0:3 = stablehlo.custom_call @cusolver_getrf_ffi(%arg0) {api_version = 4 : i32, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>]} : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<i32>)
// CUDA-NEXT:     %1 = stablehlo.subtract %0#1, %c : tensor<64xi32>
// CUDA-NEXT:     %2 = stablehlo.custom_call @cu_lu_pivots_to_permutation(%1) {api_version = 4 : i32, operand_layouts = [dense<0> : tensor<1xindex>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<64xi32>) -> tensor<64xi32>
// CUDA-NEXT:     %3 = stablehlo.add %2, %c : tensor<64xi32>
// CUDA-NEXT:     return %0#0, %0#1, %3, %0#2 : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>
// CUDA-NEXT:   }

// TPU: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
// TPU-NEXT:     %[[IDX:.+]] = stablehlo.constant dense<[0, 1, {{.*}}63]> : tensor<64xui32>
// TPU-NEXT:     %[[GIDX:.+]] = stablehlo.constant dense<{{.*}}> : tensor<64x2xi32>
// TPU-NEXT:     %[[ONE:.+]] = stablehlo.constant dense<1> : tensor<ui32>
// TPU-NEXT:     %[[SENT_SCALAR:.+]] = stablehlo.constant dense<4294967295> : tensor<ui32>
// TPU-NEXT:     %[[SENT_VEC:.+]] = stablehlo.constant dense<4294967295> : tensor<64xui32>
// TPU-NEXT:     %[[FZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<64xf32>
// TPU-NEXT:     %[[PIV_ONE:.+]] = stablehlo.constant dense<1> : tensor<64xi32>
// TPU-NEXT:     %[[LU:.+]]:3 = stablehlo.custom_call @LuDecomposition(%arg0) : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>)
// TPU-NEXT:     %[[PIV:.+]] = stablehlo.add %[[PIV_ONE]], %[[LU]]#1 : tensor<64xi32>
// TPU-NEXT:     %[[PERM:.+]] = stablehlo.add %[[PIV_ONE]], %[[LU]]#2 : tensor<64xi32>
// TPU-NEXT:     %[[DIAG:.+]] = "stablehlo.gather"(%[[LU]]#0, %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1>}> {{.*}}: (tensor<64x64xf32>, tensor<64x2xi32>) -> tensor<64xf32>
// TPU-NEXT:     %[[ISZERO:.+]] = stablehlo.compare EQ, %[[DIAG]], %[[FZERO]], FLOAT : (tensor<64xf32>, tensor<64xf32>) -> tensor<64xi1>
// TPU-NEXT:     %[[CAND:.+]] = stablehlo.select %[[ISZERO]], %[[IDX]], %[[SENT_VEC]] : tensor<64xi1>, tensor<64xui32>
// TPU-NEXT:     %[[MIN:.+]] = stablehlo.reduce(%[[CAND]] init: %[[SENT_SCALAR]]) applies stablehlo.minimum across dimensions = [0] : (tensor<64xui32>, tensor<ui32>) -> tensor<ui32>
// TPU-NEXT:     %[[ONEBASED:.+]] = stablehlo.add %[[MIN]], %[[ONE]] : tensor<ui32>
// TPU-NEXT:     %[[INFO:.+]] = stablehlo.convert %[[ONEBASED]] : (tensor<ui32>) -> tensor<i32>
// TPU-NEXT:     return %[[LU]]#0, %[[PIV]], %[[PERM]], %[[INFO]] : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>
// TPU-NEXT:   }

module {
  // CPU: func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<i32>) {
  // CPU: enzymexla.jit_call @enzymexla_lapack_dgetrf_wrapper
  func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xf64>, tensor<64xi32>, tensor<i32>
  }
}

module {
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>) {
  // CPU: enzymexla.jit_call @enzymexla_lapack_zgetrf_wrapper
  func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>
  }
}

module {
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>) {
  // CPU: enzymexla.jit_call @enzymexla_lapack_cgetrf_wrapper
  func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>
  }
}
