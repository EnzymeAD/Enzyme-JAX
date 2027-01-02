// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @geev(%arg0: tensor<3x4x4xf64>) -> (tensor<3x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>) {
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<3x4x4xf64>) -> (tensor<3x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<3x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>
}

func.func @main(%arg0: tensor<5x3x4x4xf64>) -> (tensor<5x3x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>) {
  %0:4 = enzyme.batch @geev(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<5x3x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_geev(
// CHECK: enzymexla.lapack.geev %arg0 : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)
