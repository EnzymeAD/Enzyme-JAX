// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON


// CHECK-LABEL: func.func @tall(
func.func @tall(%arg0: tensor<8x4xf32>, %arg1: tensor<4xf32>) -> tensor<8x4xf32> {
  // CHECK: enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  %0 = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// CHECK-LABEL: func.func @fewer_reflectors_batched(
func.func @fewer_reflectors_batched(%arg0: tensor<2x8x4xcomplex<f32>>, %arg1: tensor<2x3xcomplex<f32>>) -> tensor<2x8x4xcomplex<f32>> {
  // CHECK: enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x8x4xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x8x4xcomplex<f32>>
  %0 = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x8x4xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x8x4xcomplex<f32>>
  return %0 : tensor<2x8x4xcomplex<f32>>
}

// -----


func.func @invalid_tau_rank(%a: tensor<2x8x4xf32>, %b: tensor<4xf32>) {
  // expected-error @+1 {{requires `tau` to have shape [..., k] and the element type of `input`}}
  %0 = enzymexla.lapack.orgqr %a, %b : (tensor<2x8x4xf32>, tensor<4xf32>) -> tensor<2x8x4xf32>
  return
}

// -----

func.func @invalid_reflectors(%a: tensor<8x4xf32>, %b: tensor<5xf32>) {
  // expected-error @+1 {{requires at most as many reflectors as columns}}
  %0 = enzymexla.lapack.orgqr %a, %b : (tensor<8x4xf32>, tensor<5xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @invalid_output(%a: tensor<8x4xf32>, %b: tensor<4xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0 = enzymexla.lapack.orgqr %a, %b : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x8xf32>
  return
}

// -----

func.func @invalid_wide(%a: tensor<4x8xf32>, %b: tensor<4xf32>) {
  // expected-error @+1 {{requires at least as many rows as columns}}
  %0 = enzymexla.lapack.orgqr %a, %b : (tensor<4x8xf32>, tensor<4xf32>) -> tensor<4x8xf32>
  return
}

// -----

// canonicalization

// CANON-LABEL: func.func @fold_empty(
func.func @fold_empty(%A: tensor<8x0xf32>, %tau: tensor<0xf32>) -> tensor<8x0xf32> {
  // CANON-NEXT: return %arg0 : tensor<8x0xf32>
  %0 = enzymexla.lapack.orgqr %A, %tau : (tensor<8x0xf32>, tensor<0xf32>) -> tensor<8x0xf32>
  return %0 : tensor<8x0xf32>
}

// CANON-LABEL: func.func @fold_empty_batch(
func.func @fold_empty_batch(%A: tensor<0x8x4xf32>, %tau: tensor<0x4xf32>) -> tensor<0x8x4xf32> {
  // CANON-NEXT: return %arg0 : tensor<0x8x4xf32>
  %0 = enzymexla.lapack.orgqr %A, %tau : (tensor<0x8x4xf32>, tensor<0x4xf32>) -> tensor<0x8x4xf32>
  return %0 : tensor<0x8x4xf32>
}
