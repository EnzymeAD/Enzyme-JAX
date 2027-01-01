// RUN: enzymexlamlir-opt --lower-enzymexla-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @real(
func.func @real(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.syevd %arg0 <uplo = L> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @complex(
func.func @complex(%arg0: tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>) {
  // CHECK: enzymexla.lapack.heevd %arg0 <uplo = U> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @real_batched(
func.func @real_batched(%arg0: tensor<4x3x8x8xf32>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xf32>, tensor<4x3xi32>) {
  // CHECK: enzymexla.lapack.syevd %arg0 <uplo = U> : (tensor<4x3x8x8xf32>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xf32>, tensor<4x3xi32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x3x8x8xf32>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xf32>, tensor<4x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3x8xf32>, tensor<4x3x8x8xf32>, tensor<4x3xi32>
}

// CHECK-LABEL: func.func @complex_batched(
func.func @complex_batched(%arg0: tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>) {
  // CHECK: enzymexla.lapack.heevd %arg0 <uplo = L> : (tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xf32>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3x8xf32>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>
}

// CHECK-LABEL: func.func @no_eigenvectors(
func.func @no_eigenvectors(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.syevd %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>, compute_eigenvectors = false}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xf32>, tensor<i32>
}

// unused eigenvectors are not computed
// CHECK-LABEL: func.func @unused_eigenvectors(
func.func @unused_eigenvectors(%arg0: tensor<8x8xf32>) -> tensor<8xf32> {
  // CHECK: enzymexla.lapack.syevd %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}

// CHECK-LABEL: func.func @unused_eigenvectors_complex(
func.func @unused_eigenvectors_complex(%arg0: tensor<8x8xcomplex<f32>>) -> tensor<8xf32> {
  // CHECK: enzymexla.lapack.heevd %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}
