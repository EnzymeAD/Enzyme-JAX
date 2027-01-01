// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON


// CHECK-LABEL: func.func @single(
func.func @single(%arg0: tensor<4x4xf32>, %arg1: tensor<4xi32>) -> tensor<4x4xf32> {
  // CHECK: enzymexla.lapack.getri %arg0, %arg1 : (tensor<4x4xf32>, tensor<4xi32>) -> tensor<4x4xf32>
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<4x4xf32>, tensor<4xi32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @batched(
func.func @batched(%arg0: tensor<2x4x4xcomplex<f32>>, %arg1: tensor<2x4xi32>) -> tensor<2x4x4xcomplex<f32>> {
  // CHECK: enzymexla.lapack.getri %arg0, %arg1 : (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>) -> tensor<2x4x4xcomplex<f32>>
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>) -> tensor<2x4x4xcomplex<f32>>
  return %0 : tensor<2x4x4xcomplex<f32>>
}

// -----


func.func @invalid_rectangular(%a: tensor<8x4xf32>, %b: tensor<4xi32>) {
  // expected-error @+1 {{requires `input` to be a square matrix}}
  %0 = enzymexla.lapack.getri %a, %b : (tensor<8x4xf32>, tensor<4xi32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @invalid_ipiv(%a: tensor<4x4xf32>, %b: tensor<3xi32>) {
  // expected-error @+1 {{requires `ipiv` to have shape [..., n]}}
  %0 = enzymexla.lapack.getri %a, %b : (tensor<4x4xf32>, tensor<3xi32>) -> tensor<4x4xf32>
  return
}

// -----

func.func @invalid_output(%a: tensor<4x4xf32>, %b: tensor<4xi32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0 = enzymexla.lapack.getri %a, %b : (tensor<4x4xf32>, tensor<4xi32>) -> tensor<4x4xf64>
  return
}

// -----

// canonicalization

// CANON-LABEL: func.func @fold_empty(
func.func @fold_empty(%A: tensor<0x0xf32>, %ipiv: tensor<0xi32>) -> tensor<0x0xf32> {
  // CANON-NEXT: return %arg0 : tensor<0x0xf32>
  %0 = enzymexla.lapack.getri %A, %ipiv : (tensor<0x0xf32>, tensor<0xi32>) -> tensor<0x0xf32>
  return %0 : tensor<0x0xf32>
}

// CANON-LABEL: func.func @fold_empty_batch(
func.func @fold_empty_batch(%A: tensor<0x4x4xf32>, %ipiv: tensor<0x4xi32>) -> tensor<0x4x4xf32> {
  // CANON-NEXT: return %arg0 : tensor<0x4x4xf32>
  %0 = enzymexla.lapack.getri %A, %ipiv : (tensor<0x4x4xf32>, tensor<0x4xi32>) -> tensor<0x4x4xf32>
  return %0 : tensor<0x4x4xf32>
}
