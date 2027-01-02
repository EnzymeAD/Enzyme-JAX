// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @real(
func.func @real(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>) {
  // CHECK: enzymexla.linalg.eigh %arg0 <uplo = U> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @complex_batched(
func.func @complex_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.linalg.eigh %arg0 <uplo = L> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @no_eigenvectors(
func.func @no_eigenvectors(%arg0: tensor<8x8xf32>) -> tensor<8xf32> {
  // CHECK: enzymexla.linalg.eigh %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<L>, compute_eigenvectors = false}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}

// -----

func.func @not_square(%arg0: tensor<4x8xf32>) {
  // expected-error @+1 {{requires the input to be a (batch of) square matrices}}
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x8xf32>) -> (tensor<4xf32>, tensor<4x8xf32>, tensor<i32>)
  return
}

// -----

func.func @mismatched_eigenvectors(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{failed to verify that all of {input, eigenvectors} have same type}}
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x4xf32>, tensor<i32>)
  return
}

// -----

func.func @eigenvalues_shape(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvalues to have the real element type and the leading ndim-1 dimensions of the input}}
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<4xf32>, tensor<8x8xf32>, tensor<i32>)
  return
}

// -----

func.func @eigenvalues_precision(%arg0: tensor<8x8xcomplex<f32>>) {
  // expected-error @+1 {{requires the eigenvalues to have the real element type and the leading ndim-1 dimensions of the input}}
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf64>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @mismatched_info(%arg0: tensor<4x8x8xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of the input}}
  %0:3 = enzymexla.linalg.eigh %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8x8xf32>, tensor<i32>)
  return
}
