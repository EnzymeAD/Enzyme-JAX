// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @svd_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  %0:4 = enzymexla.linalg.svd %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

func.func @main_tall(%arg0: tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>) {
  %0:4 = enzyme.batch @svd_tall(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_svd_tall(
// CHECK: enzymexla.linalg.svd %arg0 : (tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>)

func.func private @svd_wide(%arg0: tensor<4x6xf64>) -> (tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>) {
  %0:4 = enzymexla.linalg.svd %arg0 : (tensor<4x6xf64>) -> (tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>
}

func.func @main_wide(%arg0: tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>) {
  %0:4 = enzyme.batch @svd_wide(%arg0) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_svd_wide(
// CHECK: enzymexla.linalg.svd %arg0 : (tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>)

func.func private @svd_already_batched(%arg0: tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>) {
  %0:4 = enzymexla.linalg.svd %arg0 : (tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>
}

func.func @main_already_batched(%arg0: tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>) {
  %0:4 = enzyme.batch @svd_already_batched(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_svd_already_batched(
// CHECK: enzymexla.linalg.svd %arg0 : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)

func.func private @svd_full(%arg0: tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:4 = enzymexla.linalg.svd %arg0 <{full = true}> : (tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_full(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:4 = enzyme.batch @svd_full(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_svd_full(
// CHECK: enzymexla.linalg.svd %arg0 <full = true> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)

func.func private @svd_jacobi(%arg0: tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:4 = enzymexla.linalg.svd %arg0 <{algorithm = #enzymexla.svd_algorithm<Jacobi>}> : (tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_jacobi(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:4 = enzyme.batch @svd_jacobi(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_svd_jacobi(
// CHECK: enzymexla.linalg.svd %arg0 <algorithm = Jacobi> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
