// RUN: enzymexlamlir-opt --lower-enzymexla-blas="backend=cpu" --enzyme-hlo-opt %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --lower-enzymexla-blas="backend=cuda" --enzyme-hlo-opt %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --lower-enzymexla-blas="backend=tpu" --enzyme-hlo-opt %s | FileCheck %s --check-prefix=TPU

module {
    func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
        %alpha = stablehlo.constant dense<2.0> : tensor<f32>
        %beta = stablehlo.constant dense<3.0> : tensor<f32>
        %0 = enzymexla.blas.symm %arg0, %arg1, %arg2, %alpha, %beta <{side = #enzymexla.side<left>, uplo = #enzymexla.uplo<U>}> : (tensor<64x64xf32>, tensor<64x32xf32>, tensor<64x32xf32>, tensor<f32>, tensor<f32>) -> tensor<64x32xf32>
        return %0 : tensor<64x32xf32>
    }
}

// CPU: llvm.func @enzymexla_blas_ssymm_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU-NEXT: llvm.func private @enzymexla_blas_ssymm_wrapper(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-NEXT: %[[CHARLEN:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-NEXT: llvm.call @enzymexla_blas_ssymm_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %[[CHARLEN]], %[[CHARLEN]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
// CPU-DAG: %[[C1:[^ :]+]] = stablehlo.constant dense<2.000000e+00> : tensor<f32>
// CPU-DAG: %[[C2:[^ :]+]] = stablehlo.constant dense<3.000000e+00> : tensor<f32>
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<ui8>
// CPU-DAG: %[[UPLO:.+]] = stablehlo.constant dense<76> : tensor<ui8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_blas_ssymm_wrapper (%[[SIDE]], %[[UPLO]], %[[M]], %[[N]], %[[C1]], %arg0, %[[N]], %arg1, %[[M]], %[[C2]], %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU-NEXT: return %[[CALL]] : tensor<64x32xf32>

// CUDA:  func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
// CUDA-NEXT:    %cst = stablehlo.constant dense<> : tensor<0xf32>
// CUDA-NEXT:    %0 = stablehlo.custom_call @enzymejax_cublas_symm_ffi(%arg0, %arg1, %arg2, %cst, %cst) {api_version = 4 : i32, backend_config = {alpha_imag = 0.000000e+00 : f64, alpha_real = 2.000000e+00 : f64, beta_imag = 0.000000e+00 : f64, beta_real = 3.000000e+00 : f64, side = false, uplo = true, use_alpha_attribute = true, use_beta_attribute = true}, operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 2, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : (tensor<64x64xf32>, tensor<64x32xf32>, tensor<64x32xf32>, tensor<0xf32>, tensor<0xf32>) -> tensor<64x32xf32>
// CUDA-NEXT:    return %0 : tensor<64x32xf32>
// CUDA-NEXT:  }

// TPU:  func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
// TPU-NEXT:    %cst = stablehlo.constant dense<3.000000e+00> : tensor<64x32xf32>
// TPU-NEXT:    %cst_0 = stablehlo.constant dense<2.000000e+00> : tensor<64x32xf32>
// TPU-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<64x64xi32>
// TPU-NEXT:    %1 = stablehlo.iota dim = 1 : tensor<64x64xi32>
// TPU-NEXT:    %2 = stablehlo.compare  LT, %0, %1 : (tensor<64x64xi32>, tensor<64x64xi32>) -> tensor<64x64xi1>
// TPU-NEXT:    %3 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
// TPU-NEXT:    %4 = stablehlo.select %2, %arg0, %3 : tensor<64x64xi1>, tensor<64x64xf32>
// TPU-NEXT:    %5 = stablehlo.dot_general %4, %arg1, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x32xf32>) -> tensor<64x32xf32>
// TPU-NEXT:    %6 = stablehlo.multiply %cst_0, %5 : tensor<64x32xf32>
// TPU-NEXT:    %7 = stablehlo.multiply %cst, %arg2 : tensor<64x32xf32>
// TPU-NEXT:    %8 = stablehlo.add %6, %7 : tensor<64x32xf32>
// TPU-NEXT:    return %8 : tensor<64x32xf32>
// TPU-NEXT:  }

module {
    func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>) -> tensor<64x32xf32> {
        %alpha = stablehlo.constant dense<2.0> : tensor<f32>
        %beta = stablehlo.constant dense<3.0> : tensor<f32>
        %c = arith.constant dense<0.0> : tensor<64x32xf32>
        %0 = enzymexla.blas.symm %arg0, %arg1, %c, %alpha, %beta <{side = #enzymexla.side<left>, uplo = #enzymexla.uplo<U>}> : (tensor<64x64xf32>, tensor<64x32xf32>, tensor<64x32xf32>, tensor<f32>, tensor<f32>) -> tensor<64x32xf32>
        return %0 : tensor<64x32xf32>
    }
}

// CUDA: func.func @main1(%arg0: tensor<64x64xf32>, %arg1: tensor<64x32xf32>) -> tensor<64x32xf32> {
// CUDA-NEXT:     %cst = stablehlo.constant dense<> : tensor<0xf32>
// CUDA-NEXT:     %0 = stablehlo.custom_call @enzymejax_cublas_symm_no_c_ffi(%arg0, %arg1, %cst) {api_version = 4 : i32, backend_config = {alpha_imag = 0.000000e+00 : f64, alpha_real = 2.000000e+00 : f64, side = false, uplo = true, use_alpha_attribute = true}, operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : (tensor<64x64xf32>, tensor<64x32xf32>, tensor<0xf32>) -> tensor<64x32xf32>
// CUDA-NEXT:     return %0 : tensor<64x32xf32>
// CUDA-NEXT: }
