// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @upper(
func.func @upper(%arg0: tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>) {
  // CHECK: enzymexla.lapack.heevd %arg0 <uplo = U{{.*}}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @lower_batched(
func.func @lower_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.heevd %arg0 <uplo = L{{.*}}> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x8xf32>, tensor<2x8x8xcomplex<f32>>, tensor<2xi32>
}

// -----

func.func @real_heevd(%arg0: tensor<8x8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{operand #0 must be ranked tensor of complex type}}
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<8xf32>
}

// -----

func.func @complex_eigenvalues(%arg0: tensor<8x8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error @+1 {{result #0 must be ranked tensor of}}
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0 : tensor<8xcomplex<f32>>
}

// -----

func.func @mismatched_eigenvalues_precision(%arg0: tensor<8x8xcomplex<f32>>) -> tensor<8xf64> {
  // expected-error @+1 {{requires the eigenvalues to have the real element type and the leading ndim-1 dimensions of the input}}
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf64>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0 : tensor<8xf64>
}
