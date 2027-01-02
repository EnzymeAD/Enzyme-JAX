// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON

// CHECK-LABEL: func.func @real(
func.func @real(%arg0: tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>) {
  // CHECK: enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#2, %0#3 : tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @complex_batched(
func.func @complex_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.linalg.eig %arg0 : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#2, %0#3 : tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @symmetric(
func.func @symmetric(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>) {
  // CHECK: enzymexla.linalg.eig %arg0 <hermitian> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#2, %0#3 : tensor<8xf32>, tensor<8x8xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @hermitian_batched(
func.func @hermitian_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.linalg.eig %arg0 <hermitian> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#2, %0#3 : tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @uplo(
func.func @uplo(%arg0: tensor<8x8xf32>) -> tensor<8xf32> {
  // CHECK: enzymexla.linalg.eig %arg0 <hermitian, uplo = U> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian, uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}

// -----

func.func @uplo_without_hermitian(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires `hermitian` to be set if `uplo` is}}
  %0:4 = enzymexla.linalg.eig %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @not_square(%arg0: tensor<4x8xf32>) {
  // expected-error @+1 {{requires the input to be a (batch of) square matrices}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<4x8xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @real_eigenvalues(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvalues to have type 'tensor<8xcomplex<f32>>'}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @eigenvalues_shape(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvalues to have type 'tensor<8xcomplex<f32>>'}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<4xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @real_eigenvectors(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvectors to have type 'tensor<8x8xcomplex<f32>>'}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  return
}

// -----

func.func @eigenvectors_precision(%arg0: tensor<8x8xcomplex<f32>>) {
  // expected-error @+1 {{requires the eigenvectors to have type 'tensor<8x8xcomplex<f32>>'}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f64>>, tensor<8x8xcomplex<f64>>, tensor<i32>)
  return
}

// -----

func.func @hermitian_complex_eigenvalues(%arg0: tensor<8x8xcomplex<f32>>) {
  // expected-error @+1 {{requires the eigenvalues to have type 'tensor<8xf32>'}}
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @symmetric_complex_eigenvectors(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{requires the eigenvectors to have type 'tensor<8x8xf32>'}}
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @mismatched_eigenvectors(%arg0: tensor<8x8xf32>) {
  // expected-error @+1 {{failed to verify that all of {left_eigenvectors, right_eigenvectors} have same type}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @mismatched_info(%arg0: tensor<4x8x8xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of the input}}
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<4x8x8xf32>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @guaranteed_symmetric(%arg0: tensor<4x4xf32> {enzymexla.symmetric_matrix = #enzymexla.guaranteed<GUARANTEED>}) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>) {
  %w, %vl, %vr, %info = enzymexla.linalg.eig %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w, %vr, %info : tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>
}

// CANON-LABEL: func.func @guaranteed_symmetric(
// CANON: %[[EIG:[^ :]+]]:4 = enzymexla.linalg.eig %arg0 <hermitian> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>)
// CANON: %[[W:.+]] = stablehlo.convert %[[EIG]]#0 : (tensor<4xf32>) -> tensor<4xcomplex<f32>>
// CANON: %[[V:.+]] = stablehlo.convert %[[EIG]]#2 : (tensor<4x4xf32>) -> tensor<4x4xcomplex<f32>>
// CANON: return %[[W]], %[[V]], %[[EIG]]#3 :

func.func @general(%arg0: tensor<4x4xf32>) -> tensor<4xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.linalg.eig %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return %w : tensor<4xcomplex<f32>>
}

// CANON-LABEL: func.func @general(
// CANON: enzymexla.linalg.eig %arg0 : (tensor<4x4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<4x4xcomplex<f32>>, tensor<i32>)
