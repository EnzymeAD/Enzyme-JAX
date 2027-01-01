// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @syevd_single(%arg0: tensor<3x3xf32>) -> (tensor<3xf32>, tensor<3x3xf32>, tensor<i32>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x3xf32>) -> (tensor<3xf32>, tensor<3x3xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<3xf32>, tensor<3x3xf32>, tensor<i32>
}

func.func @main_single(%arg0: tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>) {
  %0:3 = enzyme.batch @syevd_single(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_syevd_single(
// CHECK: enzymexla.lapack.syevd %arg0 <uplo = L> : (tensor<4x3x3xf32>) -> (tensor<4x3xf32>, tensor<4x3x3xf32>, tensor<4xi32>)

func.func private @syevd_two_batch_dims(%arg0: tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i64>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xf64>, tensor<i64>
}

func.func @main_two_batch_dims(%arg0: tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>) {
  %0:3 = enzyme.batch @syevd_two_batch_dims(%arg0) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_syevd_two_batch_dims(
// CHECK: enzymexla.lapack.syevd %arg0 <uplo = U> : (tensor<2x3x4x4xf64>) -> (tensor<2x3x4xf64>, tensor<2x3x4x4xf64>, tensor<2x3xi64>)

func.func private @syevd_already_batched(%arg0: tensor<3x4x4xf64>) -> (tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x4x4xf64>) -> (tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>)
  return %0#0, %0#1, %0#2 : tensor<3x4xf64>, tensor<3x4x4xf64>, tensor<3xi32>
}

func.func @main_already_batched(%arg0: tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>) {
  %0:3 = enzyme.batch @syevd_already_batched(%arg0) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>
}

// CHECK-LABEL: func.func private @batched_syevd_already_batched(
// CHECK: enzymexla.lapack.syevd %arg0 <uplo = L> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi32>)

func.func private @syevd_no_eigenvectors(%arg0: tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>, compute_eigenvectors = false}> : (tensor<4x4xf64>) -> (tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
}

func.func @main_no_eigenvectors(%arg0: tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
  %0:3 = enzyme.batch @syevd_no_eigenvectors(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_syevd_no_eigenvectors(
// CHECK: enzymexla.lapack.syevd %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<4x4x4xf64>) -> (tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
