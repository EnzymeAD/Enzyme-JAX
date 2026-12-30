// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

module {
  func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>
  }
}

// CPU:  func.func private @enzymexla_lapack_sgetrf_[[WRAPPER_ID:[0-9]+]](%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi64>, tensor<i64>) {
// CPU-NEXT:    %c = stablehlo.constant dense<64> : tensor<i64>
// CPU-NEXT:    %c_0 = stablehlo.constant dense<-1> : tensor<64xi64>
// CPU-NEXT:    %c_1 = stablehlo.constant dense<-1> : tensor<i64>
// CPU-NEXT:    %0:3 = enzymexla.jit_call @enzymexla_lapack_sgetrf_wrapper (%c, %c, %arg0, %c, %c_0, %c_1) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 5, operand_tuple_indices = []>], xla_side_effect_free> : (tensor<i64>, tensor<i64>, tensor<64x64xf32>, tensor<i64>, tensor<64xi64>, tensor<i64>) -> (tensor<64x64xf32>, tensor<64xi64>, tensor<i64>)
// CPU-NEXT:    return %0#0, %0#1, %0#2 : tensor<64x64xf32>, tensor<64xi64>, tensor<i64>
// CPU-NEXT:  }
// CPU-NEXT:  llvm.func private @enzymexla_lapack_sgetrf_wrapper(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT:    llvm.call @enzymexla_lapack_sgetrf_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT:    llvm.return
// CPU-NEXT:  }
// CPU-NEXT:  llvm.func @enzymexla_lapack_sgetrf_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CPU-NEXT:  func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>) {
// CPU-NEXT:    %c = stablehlo.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]> : tensor<64xi64>
// CPU-NEXT:    %c_0 = stablehlo.constant dense<1> : tensor<i32>
// CPU-NEXT:    %c_1 = stablehlo.constant dense<64> : tensor<i32>
// CPU-NEXT:    %c_2 = stablehlo.constant dense<1> : tensor<64xi64>
// CPU-NEXT:    %c_3 = stablehlo.constant dense<0> : tensor<i32>
// CPU-NEXT:    %0:3 = call @enzymexla_lapack_sgetrf_[[WRAPPER_ID]](%arg0) : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi64>, tensor<i64>)
// CPU-NEXT:    %1 = stablehlo.subtract %0#1, %c_2 : tensor<64xi64>
// CPU-NEXT:    %2:2 = stablehlo.while(%iterArg = %c_3, %iterArg_4 = %c) : tensor<i32>, tensor<64xi64>
// CPU-NEXT:    cond {
// CPU-NEXT:      %7 = stablehlo.compare LT, %iterArg, %c_1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CPU-NEXT:      stablehlo.return %7 : tensor<i1>
// CPU-NEXT:    } do {
// CPU-NEXT:      %7 = stablehlo.add %iterArg, %c_0 {enzymexla.bounds = {{\[\[}}1 : i32, 64 : i32]]} : tensor<i32>
// CPU-NEXT:      %8 = stablehlo.dynamic_slice %1, %iterArg, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
// CPU-NEXT:      %9 = stablehlo.dynamic_slice %iterArg_4, %iterArg, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
// CPU-NEXT:      %10 = stablehlo.reshape %8 : (tensor<1xi64>) -> tensor<i64>
// CPU-NEXT:      %11 = stablehlo.dynamic_slice %iterArg_4, %10, sizes = [1] : (tensor<64xi64>, tensor<i64>) -> tensor<1xi64>
// CPU-NEXT:      %12 = stablehlo.dynamic_update_slice %iterArg_4, %11, %iterArg : (tensor<64xi64>, tensor<1xi64>, tensor<i32>) -> tensor<64xi64>
// CPU-NEXT:      %13 = stablehlo.dynamic_update_slice %12, %9, %10 : (tensor<64xi64>, tensor<1xi64>, tensor<i64>) -> tensor<64xi64>
// CPU-NEXT:      stablehlo.return %7, %13 : tensor<i32>, tensor<64xi64>
// CPU-NEXT:    }
// CPU-NEXT:    %3 = stablehlo.add %2#1, %c_2 : tensor<64xi64>
// CPU-NEXT:    %4 = stablehlo.convert %0#1 : (tensor<64xi64>) -> tensor<64xi32>
// CPU-NEXT:    %5 = stablehlo.convert %3 : (tensor<64xi64>) -> tensor<64xi32>
// CPU-NEXT:    %6 = stablehlo.convert %0#2 : (tensor<i64>) -> tensor<i32>
// CPU-NEXT:    return %0#0, %4, %5, %6 : tensor<64x64xf32>, tensor<64xi32>, tensor<64xi32>, tensor<i32>
// CPU-NEXT:  }
// CPU-NEXT:}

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
  // CPU: enzymexla.jit_call @enzymexla_lapack_dgetrf_
  // CPU: func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<i32>) {
  func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xf64>, tensor<64xi32>, tensor<i32>
  }
}

module {
  // CPU: enzymexla.jit_call @enzymexla_lapack_zgetrf_
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>) {
  func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xcomplex<f64>>, tensor<64xi32>, tensor<i32>
  }
}

module {
  // CPU: enzymexla.jit_call @enzymexla_lapack_cgetrf_
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>) {
  func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>) {
    %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<64xi32>, tensor<i32>)
    return %0#0, %0#1, %0#3 : tensor<64x64xcomplex<f32>>, tensor<64xi32>, tensor<i32>
  }
}
