// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=rocm blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU


func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>
}

// CUDA: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// CUDA: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// CUDA: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @cusolver_geqrf_ffi(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// CUDA: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>

// ROCM: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// ROCM: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// ROCM: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @hipsolver_geqrf_ffi(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// ROCM: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>

// TPU: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// TPU: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// TPU: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @Qr(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// TPU: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>
