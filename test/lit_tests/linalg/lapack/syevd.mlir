// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON

// CHECK-LABEL: func.func @upper(
func.func @upper(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.syevd %arg0 <uplo = U{{.*}}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @lower_batched(
func.func @lower_batched(%arg0: tensor<2x8x8xf32>) -> (tensor<2x8xf32>, tensor<2x8x8xf32>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.syevd %arg0 <uplo = L{{.*}}> : (tensor<2x8x8xf32>) -> (tensor<2x8xf32>, tensor<2x8x8xf32>, tensor<2xi32>)
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x8x8xf32>) -> (tensor<2x8xf32>, tensor<2x8x8xf32>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x8xf32>, tensor<2x8x8xf32>, tensor<2xi32>
}

// -----

func.func @not_square(%arg0: tensor<4x8xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{requires the input to be a (batch of) square matrices}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x8xf32>) -> (tensor<4xf32>, tensor<4x8xf32>, tensor<i32>)
  return %0#0 : tensor<4xf32>
}

// -----

func.func @complex_syevd(%arg0: tensor<8x8xcomplex<f32>>) -> tensor<8xf32> {
  // expected-error @+1 {{operand #0 must be ranked tensor of}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}

// -----

func.func @mismatched_eigenvectors(%arg0: tensor<8x8xf32>) -> tensor<8x4xf32> {
  // expected-error @+1 {{failed to verify that all of {input, eigenvectors} have same type}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x4xf32>, tensor<i32>)
  return %0#1 : tensor<8x4xf32>
}

// -----

func.func @mismatched_info(%arg0: tensor<4x8x8xf32>) -> tensor<i32> {
  // expected-error @+1 {{requires `info` to have the batch dimensions of the input}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8x8xf32>, tensor<i32>)
  return %0#2 : tensor<i32>
}

// -----

func.func @syevd_eigenvalues_precision(%arg0: tensor<8x8xf32>) -> tensor<8xf64> {
  // expected-error @+1 {{failed to verify that all of {input, eigenvalues} have same element type}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf64>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<8xf64>
}

// -----

func.func @syevd_eigenvalues_shape(%arg0: tensor<8x8xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{requires the eigenvalues to have the leading ndim-1 dimensions of the input}}
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<4xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<4xf32>
}

// -----

func.func @unused_eigenvectors(%arg0: tensor<4x4xf32>) -> tensor<4xf32> {
  %w, %v, %info = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %w : tensor<4xf32>
}

// CANON-LABEL: func.func @unused_eigenvectors(
// CANON: enzymexla.lapack.syevd %arg0 <compute_eigenvectors = false, uplo = L> :

func.func @used_eigenvectors(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %w, %v, %info = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %v : tensor<4x4xf32>
}

// CANON-LABEL: func.func @used_eigenvectors(
// CANON: enzymexla.lapack.syevd %arg0 <uplo = L> :
