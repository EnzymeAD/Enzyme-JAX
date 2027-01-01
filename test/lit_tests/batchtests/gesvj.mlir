// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @gesvj_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  %0:4 = enzymexla.lapack.gesvj %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

func.func @main_tall(%arg0: tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>) {
  %0:4 = enzyme.batch @gesvj_tall(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_gesvj_tall(
// CHECK: enzymexla.lapack.gesvj %arg0 : (tensor<4x6x4xf32>) -> (tensor<4x6x4xf32>, tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>)

func.func private @gesvj_wide(%arg0: tensor<4x6xf64>) -> (tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>) {
  %0:4 = enzymexla.lapack.gesvj %arg0 : (tensor<4x6xf64>) -> (tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x4xf64>, tensor<4xf64>, tensor<4x6xf64>, tensor<i64>
}

func.func @main_wide(%arg0: tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>) {
  %0:4 = enzyme.batch @gesvj_wide(%arg0) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_gesvj_wide(
// CHECK: enzymexla.lapack.gesvj %arg0 : (tensor<2x3x4x6xf64>) -> (tensor<2x3x4x4xf64>, tensor<2x3x4xf64>, tensor<2x3x4x6xf64>, tensor<2x3xi64>)

func.func private @gesvj_already_batched(%arg0: tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>) {
  %0:4 = enzymexla.lapack.gesvj %arg0 : (tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<3x4x4xcomplex<f64>>, tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>
}

func.func @main_already_batched(%arg0: tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>) {
  %0:4 = enzyme.batch @gesvj_already_batched(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_gesvj_already_batched(
// CHECK: enzymexla.lapack.gesvj %arg0 : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4x4xcomplex<f64>>, tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)

func.func private @gesvj_full(%arg0: tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:4 = enzymexla.lapack.gesvj %arg0 <{full = true}> : (tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_full(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:4 = enzyme.batch @gesvj_full(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_gesvj_full(
// CHECK: enzymexla.lapack.gesvj %arg0 <full = true> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)

func.func private @gesvj_novecs(%arg0: tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:4 = enzymexla.lapack.gesvj %arg0 <{compute_uv = false}> : (tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_novecs(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:4 = enzyme.batch @gesvj_novecs(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_gesvj_novecs(
// CHECK: enzymexla.lapack.gesvj %arg0 <compute_uv = false> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
