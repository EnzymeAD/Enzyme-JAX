// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON


// CHECK-LABEL: func.func @left(
func.func @left(%arg0: tensor<8x4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<8x3xf32>) -> tensor<8x3xf32> {
  // CHECK: enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <side = left{{.*}}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  return %0 : tensor<8x3xf32>
}

// CHECK-LABEL: func.func @right_adjoint_batched(
func.func @right_adjoint_batched(%arg0: tensor<2x8x4xcomplex<f32>>, %arg1: tensor<2x4xcomplex<f32>>, %arg2: tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>> {
  // CHECK: enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <side = right, transpose = adjoint{{.*}}> : (tensor<2x8x4xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>>
  %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>, transpose = #enzymexla.transpose<adjoint>}> : (tensor<2x8x4xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>>
  return %0 : tensor<2x3x8xcomplex<f32>>
}

// -----


func.func @invalid_tau(%a: tensor<8x4xf32>, %b: tensor<3xf32>, %c: tensor<8x3xf32>) {
  // expected-error @+1 {{requires `tau` to have the type of `A` without the row dimension}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>}> : (tensor<8x4xf32>, tensor<3xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  return
}

// -----

func.func @invalid_wide(%a: tensor<4x8xf32>, %b: tensor<8xf32>, %c: tensor<4x3xf32>) {
  // expected-error @+1 {{requires `A` to have at least as many rows as columns}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>}> : (tensor<4x8xf32>, tensor<8xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>
  return
}

// -----

func.func @invalid_right(%a: tensor<8x4xf32>, %b: tensor<4xf32>, %c: tensor<8x3xf32>) {
  // expected-error @+1 {{requires the columns of `C` to match the rows of `A`}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<right>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  return
}

// -----

func.func @invalid_complex_transpose(%a: tensor<8x4xcomplex<f32>>, %b: tensor<4xcomplex<f32>>, %c: tensor<8x3xcomplex<f32>>) {
  // expected-error @+1 {{requires `adjoint` instead of `transpose` for complex element types}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<transpose>}> : (tensor<8x4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<8x3xcomplex<f32>>) -> tensor<8x3xcomplex<f32>>
  return
}

// -----

func.func @invalid_c_batch(%a: tensor<2x8x4xf32>, %b: tensor<2x4xf32>, %c: tensor<3x8x3xf32>) {
  // expected-error @+1 {{requires `C` to have the element type and batch dimensions of `A`}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>}> : (tensor<2x8x4xf32>, tensor<2x4xf32>, tensor<3x8x3xf32>) -> tensor<3x8x3xf32>
  return
}

// -----

func.func @invalid_output(%a: tensor<8x4xf32>, %b: tensor<4xf32>, %c: tensor<8x3xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `C`}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<8x3xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @invalid_left(%a: tensor<8x4xf32>, %b: tensor<4xf32>, %c: tensor<3x8xf32>) {
  // expected-error @+1 {{requires the rows of `C` to match the rows of `A`}}
  %0 = enzymexla.lapack.ormqr %a, %b, %c <{side = #enzymexla.side<left>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<3x8xf32>) -> tensor<3x8xf32>
  return
}

// -----

// canonicalization

// CANON-LABEL: func.func @canonicalization_adjoint_real(
func.func @canonicalization_adjoint_real(%A: tensor<8x4xf32>, %tau: tensor<4xf32>, %C: tensor<8x3xf32>) -> tensor<8x3xf32> {
  // CANON: enzymexla.lapack.ormqr {{.*}}transpose = transpose
  %0 = enzymexla.lapack.ormqr %A, %tau, %C <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<adjoint>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  return %0 : tensor<8x3xf32>
}

// CANON-LABEL: func.func @canonicalization_adjoint_complex(
func.func @canonicalization_adjoint_complex(%A: tensor<8x4xcomplex<f32>>, %tau: tensor<4xcomplex<f32>>, %C: tensor<8x3xcomplex<f32>>) -> tensor<8x3xcomplex<f32>> {
  // CANON: enzymexla.lapack.ormqr {{.*}}transpose = adjoint
  %0 = enzymexla.lapack.ormqr %A, %tau, %C <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<adjoint>}> : (tensor<8x4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<8x3xcomplex<f32>>) -> tensor<8x3xcomplex<f32>>
  return %0 : tensor<8x3xcomplex<f32>>
}

// CANON-LABEL: func.func @fold_no_reflectors(
func.func @fold_no_reflectors(%A: tensor<8x0xf32>, %tau: tensor<0xf32>, %C: tensor<8x3xf32>) -> tensor<8x3xf32> {
  // CANON-NEXT: return %arg2 : tensor<8x3xf32>
  %0 = enzymexla.lapack.ormqr %A, %tau, %C <{side = #enzymexla.side<left>}> : (tensor<8x0xf32>, tensor<0xf32>, tensor<8x3xf32>) -> tensor<8x3xf32>
  return %0 : tensor<8x3xf32>
}

// CANON-LABEL: func.func @fold_empty_c(
func.func @fold_empty_c(%A: tensor<8x4xf32>, %tau: tensor<4xf32>, %C: tensor<0x8xf32>) -> tensor<0x8xf32> {
  // CANON-NEXT: return %arg2 : tensor<0x8xf32>
  %0 = enzymexla.lapack.ormqr %A, %tau, %C <{side = #enzymexla.side<right>}> : (tensor<8x4xf32>, tensor<4xf32>, tensor<0x8xf32>) -> tensor<0x8xf32>
  return %0 : tensor<0x8xf32>
}
