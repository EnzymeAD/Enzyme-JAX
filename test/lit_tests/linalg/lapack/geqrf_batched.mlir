// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=rocm blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU


func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>
}

// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgeqrf__batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg2[{{.*}} !llvm.array<8192 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapacke_sgeqrf_(

// CPU-LABEL: func.func @main(
// CPU: %[[CALL:.*]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgeqrf__batched ({{.*}}, %arg0, {{.*}}operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>]{{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>)
// CPU: %[[INFO:.*]] = stablehlo.convert %[[CALL]]#2 : tensor<4x3xi64>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[INFO]]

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
