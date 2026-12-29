// RUN: enzymexlamlir-opt %s --lower-julia-callback | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt %s --lower-julia-callback="backend=cuda" | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --lower-julia-callback="backend=rocm" | FileCheck %s --check-prefix=ROCM
// RUN: not enzymexlamlir-opt %s --lower-julia-callback="backend=tpu" 2>&1 | FileCheck %s --check-prefix=TPU

func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<i1>) -> tensor<4xf32> {
  %0 = stablehlo.custom_call @reactant_julia_callback(%arg0) {api_version = 4 : i32, backend_config = {callback_ptr = 1234 : i64}} : (tensor<4xf32>) -> tensor<4xf32>
  %1 = "stablehlo.if"(%arg1) ({
    %2 = stablehlo.custom_call @reactant_julia_callback(%0) {api_version = 4 : i32, backend_config = {callback_data = 4321 : i64, callback_ptr = 5678 : i64}} : (tensor<4xf32>) -> tensor<4xf32>
    stablehlo.return %2 : tensor<4xf32>
  }, {
    %3 = stablehlo.custom_call @other_callback(%0) {api_version = 4 : i32, backend_config = {callback_ptr = 9 : i64}} : (tensor<4xf32>) -> tensor<4xf32>
    stablehlo.return %3 : tensor<4xf32>
  }) : (tensor<i1>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// CPU: stablehlo.custom_call @reactant_julia_host_callback(%arg0) {api_version = 4 : i32, backend_config = {callback_ptr = 1234 : i64}}
// CPU: stablehlo.custom_call @reactant_julia_host_data_callback(%0) {api_version = 4 : i32, backend_config = {callback_data = 4321 : i64, callback_ptr = 5678 : i64}}
// CPU: stablehlo.custom_call @other_callback(%0)

// CUDA: stablehlo.custom_call @reactant_julia_cuda_callback(%arg0) {api_version = 4 : i32, backend_config = {callback_ptr = 1234 : i64}}
// CUDA: stablehlo.custom_call @reactant_julia_cuda_data_callback(%0) {api_version = 4 : i32, backend_config = {callback_data = 4321 : i64, callback_ptr = 5678 : i64}}
// CUDA: stablehlo.custom_call @other_callback(%0)

// ROCM: stablehlo.custom_call @reactant_julia_rocm_callback(%arg0) {api_version = 4 : i32, backend_config = {callback_ptr = 1234 : i64}}
// ROCM: stablehlo.custom_call @reactant_julia_rocm_data_callback(%0) {api_version = 4 : i32, backend_config = {callback_data = 4321 : i64, callback_ptr = 5678 : i64}}
// ROCM: stablehlo.custom_call @other_callback(%0)

// TPU: julia callbacks are not supported on backend 'tpu'
