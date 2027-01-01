// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @eigh_real_single(%arg0: tensor<3x3xf32>) -> (tensor<3xf32>, tensor<3x3xf32>, tensor<i32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x3xf32>) -> (tensor<3xf32>, tensor<3x3xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<3xf32>, tensor<3x3xf32>, tensor<i32>
}

func.func @main_eigh_real_single(%arg0: tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>) {
  %0:3 = enzyme.batch @eigh_real_single(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_real_single(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = L> : (tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>)

func.func private @eigh_real_two_batch_dims(%arg0: tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i64>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xf64>, tensor<i64>
}

func.func @main_eigh_real_two_batch_dims(%arg0: tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>) {
  %0:3 = enzyme.batch @eigh_real_two_batch_dims(%arg0) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_eigh_real_two_batch_dims(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = U> : (tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>)

func.func private @eigh_real_already_batched(%arg0: tensor<3x4x4xf64>) -> (tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x4x4xf64>) -> (tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>)
  return %0#0, %0#1, %0#2 : tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>
}

func.func @main_eigh_real_already_batched(%arg0: tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>) {
  %0:3 = enzyme.batch @eigh_real_already_batched(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_real_already_batched(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = L> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>)

func.func private @eigh_real_no_eigenvectors(%arg0: tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>, compute_eigenvectors = false}> : (tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_eigh_real_no_eigenvectors(%arg0: tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:3 = enzyme.batch @eigh_real_no_eigenvectors(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_real_no_eigenvectors(
// CHECK: enzymexla.linalg.eigh %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)

func.func private @eigh_complex_single(%arg0: tensor<3x3xcomplex<f32>>) -> (tensor<3xf32>, tensor<3x3xcomplex<f32>>, tensor<i32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x3xcomplex<f32>>) -> (tensor<3xf32>, tensor<3x3xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<3xf32>, tensor<3x3xcomplex<f32>>, tensor<i32>
}

func.func @main_eigh_complex_single(%arg0: tensor<4x3x3xcomplex<f32>>) -> (tensor<4x3xf32>, tensor<4x3x3xcomplex<f32>>, tensor<4xi32>) {
  %0:3 = enzyme.batch @eigh_complex_single(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x3x3xcomplex<f32>>) -> (tensor<4x3xf32>, tensor<4x3x3xcomplex<f32>>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3xf32>, tensor<4x3x3xcomplex<f32>>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_complex_single(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = L> : (tensor<4x3x3xcomplex<f32>>) -> (tensor<4x3xf32>, tensor<4x3x3xcomplex<f32>>, tensor<4xi32>)

func.func private @eigh_complex_two_batch_dims(%arg0: tensor<4x4xcomplex<f64>>) -> (tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i64>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x4xcomplex<f64>>) -> (tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i64>
}

func.func @main_eigh_complex_two_batch_dims(%arg0: tensor<2x3x4x4xcomplex<f64>>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xcomplex<f64>>, tensor<2x3xi64>) {
  %0:3 = enzyme.batch @eigh_complex_two_batch_dims(%arg0) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x4xcomplex<f64>>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xcomplex<f64>>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<2x3x4xf64>, tensor<2x3x4x4xcomplex<f64>>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_eigh_complex_two_batch_dims(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = U> : (tensor<2x3x4x4xcomplex<f64>>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xcomplex<f64>>, tensor<2x3xi64>)

func.func private @eigh_complex_already_batched(%arg0: tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x4x4xcomplex<f64>>) -> (tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>)
  return %0#0, %0#1, %0#2 : tensor<3x4xf64>, tensor<3x4x4xcomplex<f64>>, tensor<3xi32>
}

func.func @main_eigh_complex_already_batched(%arg0: tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>) {
  %0:3 = enzyme.batch @eigh_complex_already_batched(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_complex_already_batched(
// CHECK: enzymexla.linalg.eigh %arg0 <uplo = L> : (tensor<5x3x4x4xcomplex<f64>>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xcomplex<f64>>, tensor<5x3xi32>)

func.func private @eigh_complex_no_eigenvectors(%arg0: tensor<4x4xcomplex<f64>>) -> (tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i32>) {
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>, compute_eigenvectors = false}> : (tensor<4x4xcomplex<f64>>) -> (tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xcomplex<f64>>, tensor<i32>
}

func.func @main_eigh_complex_no_eigenvectors(%arg0: tensor<4x4x4xcomplex<f64>>) -> (tensor<4x4xf64>, tensor<4x4x4xcomplex<f64>>, tensor<4xi32>) {
  %0:3 = enzyme.batch @eigh_complex_no_eigenvectors(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x4x4xcomplex<f64>>) -> (tensor<4x4xf64>, tensor<4x4x4xcomplex<f64>>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf64>, tensor<4x4x4xcomplex<f64>>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_eigh_complex_no_eigenvectors(
// CHECK: enzymexla.linalg.eigh %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<4x4x4xcomplex<f64>>) -> (tensor<4x4xf64>, tensor<4x4x4xcomplex<f64>>, tensor<4xi32>)
