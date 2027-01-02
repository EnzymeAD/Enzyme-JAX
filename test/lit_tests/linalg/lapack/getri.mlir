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

// the inverse of an orthogonal matrix is its transpose
// CANON-LABEL: func.func @syevd(
// CANON: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.syevd
// CANON-NOT: enzymexla.lapack.getrf
// CANON-NOT: enzymexla.lapack.getri
// CANON: %[[T:.+]] = stablehlo.transpose %[[EIG]]#1, dims = [1, 0]
// CANON: return %[[T]] :
func.func @syevd(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %w, %v, %info = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %lu, %ipiv, %perm, %lu_info = enzymexla.lapack.getrf %v : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  %inv = enzymexla.lapack.getri %lu, %ipiv : (tensor<4x4xf32>, tensor<4xi32>) -> tensor<4x4xf32>
  return %inv : tensor<4x4xf32>
}

// the inverse of a unitary matrix is its adjoint
// CANON-LABEL: func.func @heevd_batched(
// CANON: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.heevd
// CANON-NOT: enzymexla.lapack.getrf
// CANON-NOT: enzymexla.lapack.getri
// CANON: %[[CONJ:.+]] = chlo.conj %[[EIG]]#1
// CANON: %[[T:.+]] = stablehlo.transpose %[[CONJ]], dims = [0, 2, 1]
// CANON: return %[[T]] :
func.func @heevd_batched(%arg0: tensor<2x4x4xcomplex<f32>>) -> tensor<2x4x4xcomplex<f32>> {
  %w, %v, %info = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4xf32>, tensor<2x4x4xcomplex<f32>>, tensor<2xi32>)
  %lu, %ipiv, %perm, %lu_info = enzymexla.lapack.getrf %v : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2xi32>)
  %inv = enzymexla.lapack.getri %lu, %ipiv : (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>) -> tensor<2x4x4xcomplex<f32>>
  return %inv : tensor<2x4x4xcomplex<f32>>
}

// CANON-LABEL: func.func @converted_to_complex(
// CANON-NOT: enzymexla.lapack.getrf
// CANON-NOT: enzymexla.lapack.getri
// CANON: return
func.func @converted_to_complex(%arg0: tensor<4x4xf32>) -> tensor<4x4xcomplex<f32>> {
  %w, %v, %info = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %c = stablehlo.convert %v : (tensor<4x4xf32>) -> tensor<4x4xcomplex<f32>>
  %lu, %ipiv, %perm, %lu_info = enzymexla.lapack.getrf %c : (tensor<4x4xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  %inv = enzymexla.lapack.getri %lu, %ipiv : (tensor<4x4xcomplex<f32>>, tensor<4xi32>) -> tensor<4x4xcomplex<f32>>
  return %inv : tensor<4x4xcomplex<f32>>
}

// these eigenvalues have the shape of a matrix
// CANON-LABEL: func.func @eigenvalues(
// CANON: enzymexla.lapack.getrf
// CANON: enzymexla.lapack.getri
func.func @eigenvalues(%arg0: tensor<4x4x4xf32>) -> tensor<4x4xf32> {
  %v, %vectors, %info = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4x4xf32>, tensor<4xi32>)
  %lu, %ipiv, %perm, %lu_info = enzymexla.lapack.getrf %v : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  %inv = enzymexla.lapack.getri %lu, %ipiv : (tensor<4x4xf32>, tensor<4xi32>) -> tensor<4x4xf32>
  return %inv : tensor<4x4xf32>
}
