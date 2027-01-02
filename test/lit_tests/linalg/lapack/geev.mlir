// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON

// CHECK-LABEL: func.func @real(
func.func @real(%arg0: tensor<8x8xf32>) -> tensor<8xcomplex<f32>> {
  // CHECK: enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0 : tensor<8xcomplex<f32>>
}

// CHECK-LABEL: func.func @complex_batched(
func.func @complex_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>> {
  // CHECK: enzymexla.lapack.geev %arg0 <compute_left_eigenvectors = false> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  %0:4 = enzymexla.lapack.geev %arg0 <{compute_left_eigenvectors = false}> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0 : tensor<2x8xcomplex<f32>>
}

// -----

func.func @not_square(%arg0: tensor<4x8xf32>) {
  // expected-error @+1 {{requires the input to be a (batch of) square matrices}}
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<4x8xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @mismatched_eigenvectors(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{failed to verify that all of {left_eigenvectors, right_eigenvectors} have same type}}
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x4xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @eigenvalues_precision(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvalues to have the complex element type and the leading ndim-1 dimensions of the input}}
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f64>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @eigenvectors_shape(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvectors to have the complex element type and the shape of the input}}
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @mismatched_info(%arg0: tensor<4x8x8xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of the input}}
  %0:4 = enzymexla.lapack.geev %arg0 : (tensor<4x8x8xf32>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @symmetric(%arg0: tensor<4x4xf32> {enzymexla.symmetric_matrix = #enzymexla.guaranteed<GUARANTEED>}) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>) {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w, %vl, %vr, %info : tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>
}

// CANON-LABEL: func.func @symmetric(
// CANON: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.syevd %arg0 <uplo = F> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
// CANON-DAG: %[[V:.+]] = stablehlo.convert %[[EIG]]#1 : (tensor<4x4xf32>) -> tensor<4x4xcomplex<f32>>
// CANON-DAG: %[[W:.+]] = stablehlo.convert %[[EIG]]#0 : (tensor<4xf32>) -> tensor<4xcomplex<f32>>
// CANON: return %[[W]], %[[V]], %[[V]], %[[EIG]]#2 :

func.func @no_eigenvectors(%arg0: tensor<4x4xf32> {enzymexla.symmetric_matrix = #enzymexla.guaranteed<GUARANTEED>}) -> tensor<4xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 <{compute_left_eigenvectors = false, compute_right_eigenvectors = false}> : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w : tensor<4xcomplex<f32>>
}

// CANON-LABEL: func.func @no_eigenvectors(
// CANON: enzymexla.lapack.syevd %arg0 <{{.*}}compute_eigenvectors = false{{.*}}> :

func.func @general_real(%arg0: tensor<4x4xf32>) -> tensor<4xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w : tensor<4xcomplex<f32>>
}

// CANON-LABEL: func.func @general_real(
// CANON: enzymexla.lapack.geev

func.func @complex_symmetric(%arg0: tensor<4x4xcomplex<f32>> {enzymexla.symmetric_matrix = #enzymexla.guaranteed<GUARANTEED>}) -> tensor<4xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xcomplex<f32>>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w : tensor<4xcomplex<f32>>
}

// A = A^T does not make a complex matrix Hermitian
// CANON-LABEL: func.func @complex_symmetric(
// CANON: enzymexla.lapack.geev

func.func @unused_left_eigenvectors(%arg0: tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>) {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w, %vr : tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>
}

// CANON-LABEL: func.func @unused_left_eigenvectors(
// CANON: enzymexla.lapack.geev %arg0 <compute_left_eigenvectors = false> :

func.func @unused_right_eigenvectors(%arg0: tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>) {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w, %vl : tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>
}

// CANON-LABEL: func.func @unused_right_eigenvectors(
// CANON: enzymexla.lapack.geev %arg0 <compute_right_eigenvectors = false> :

func.func @unused_eigenvectors(%arg0: tensor<4x4xf32>) -> tensor<4xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w : tensor<4xcomplex<f32>>
}

// CANON-LABEL: func.func @unused_eigenvectors(
// CANON: enzymexla.lapack.geev %arg0 <compute_left_eigenvectors = false, compute_right_eigenvectors = false> :
