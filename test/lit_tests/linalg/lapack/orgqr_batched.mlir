// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cuda" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=tpu" %s | FileCheck %s --check-prefix=TPU

func.func @orgqr(%arg0: tensor<4x3x64x32xf32>, %arg1: tensor<4x3x32xf32>) -> tensor<4x3x64x32xf32> {
  %0 = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>) -> tensor<4x3x64x32xf32>
  return %0 : tensor<4x3x64x32xf32>
}

// CPU-LABEL: func.func @orgqr(
// CPU: %[[Q:.*]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sorgqr__batched ({{.*}}, %arg0, {{.*}}, %arg1) {{.*}} -> tensor<4x3x64x32xf32>
// CPU: return %[[Q]] :

// CUDA-LABEL: func.func @orgqr(
// CUDA: stablehlo.custom_call @cusolver_orgqr_ffi(%arg0, %arg1) {{.*}} : (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>) -> tensor<4x3x64x32xf32>

// TPU-LABEL: func.func @orgqr(
// TPU: stablehlo.custom_call @ProductOfElementaryHouseholderReflectors(%arg0, %arg1) : (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>) -> tensor<4x3x64x32xf32>
