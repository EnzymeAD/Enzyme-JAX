// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @getri_single(%arg0: tensor<3x3xf32>, %arg1: tensor<3xi32>) -> tensor<3x3xf32> {
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<3x3xf32>, tensor<3xi32>) -> tensor<3x3xf32>
  return %0 : tensor<3x3xf32>
}

func.func @main_single(%arg0: tensor<4x3x3xf32>, %arg1: tensor<4x3xi32>) -> tensor<4x3x3xf32> {
  %0 = enzyme.batch @getri_single(%arg0, %arg1) <{batch_shape = array<i64: 4>}> : (tensor<4x3x3xf32>, tensor<4x3xi32>) -> tensor<4x3x3xf32>
  return %0 : tensor<4x3x3xf32>
}

// CHECK-LABEL: func.func private @batched_getri_single(
// CHECK: enzymexla.lapack.getri %arg0, %arg1 : (tensor<4x3x3xf32>, tensor<4x3xi32>) -> tensor<4x3x3xf32>

func.func private @getri_two_batch_dims(%arg0: tensor<4x4xf64>, %arg1: tensor<4xi64>) -> tensor<4x4xf64> {
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<4x4xf64>, tensor<4xi64>) -> tensor<4x4xf64>
  return %0 : tensor<4x4xf64>
}

func.func @main_two_batch_dims(%arg0: tensor<2x3x4x4xf64>, %arg1: tensor<2x3x4xi64>) -> tensor<2x3x4x4xf64> {
  %0 = enzyme.batch @getri_two_batch_dims(%arg0, %arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x4xf64>, tensor<2x3x4xi64>) -> tensor<2x3x4x4xf64>
  return %0 : tensor<2x3x4x4xf64>
}

// CHECK-LABEL: func.func private @batched_getri_two_batch_dims(
// CHECK: enzymexla.lapack.getri %arg0, %arg1 : (tensor<2x3x4x4xf64>, tensor<2x3x4xi64>) -> tensor<2x3x4x4xf64>

func.func private @getri_already_batched(%arg0: tensor<3x4x4xcomplex<f64>>, %arg1: tensor<3x4xi32>) -> tensor<3x4x4xcomplex<f64>> {
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<3x4x4xcomplex<f64>>, tensor<3x4xi32>) -> tensor<3x4x4xcomplex<f64>>
  return %0 : tensor<3x4x4xcomplex<f64>>
}

func.func @main_already_batched(%arg0: tensor<5x3x4x4xcomplex<f64>>, %arg1: tensor<5x3x4xi32>) -> tensor<5x3x4x4xcomplex<f64>> {
  %0 = enzyme.batch @getri_already_batched(%arg0, %arg1) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xi32>) -> tensor<5x3x4x4xcomplex<f64>>
  return %0 : tensor<5x3x4x4xcomplex<f64>>
}

// CHECK-LABEL: func.func private @batched_getri_already_batched(
// CHECK: enzymexla.lapack.getri %arg0, %arg1 : (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xi32>) -> tensor<5x3x4x4xcomplex<f64>>
