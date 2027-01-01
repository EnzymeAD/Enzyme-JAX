// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s


// CHECK-LABEL: func.func @upper(
func.func @upper(%arg0: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.potrf %arg0 <uplo = U{{.*}}> : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>)
  %0:2 = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1 : tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @lower_batched(
func.func @lower_batched(%arg0: tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.potrf %arg0 <uplo = L{{.*}}> : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2xi32>)
  %0:2 = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1 : tensor<2x4x4xcomplex<f32>>, tensor<2xi32>
}

// -----


func.func @invalid_rectangular(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `input` to be a square matrix}}
  %0:2 = enzymexla.lapack.potrf %a <{uplo = #enzymexla.uplo<U>}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_uplo(%a: tensor<4x4xf32>) {
  // expected-error @+1 {{requires `uplo` to be `U` or `L`}}
  %0:2 = enzymexla.lapack.potrf %a <{uplo = #enzymexla.uplo<F>}> : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_output(%a: tensor<4x4xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0:2 = enzymexla.lapack.potrf %a <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4x4xf64>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x4x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:2 = enzymexla.lapack.potrf %a <{uplo = #enzymexla.uplo<L>}> : (tensor<2x4x4xf32>) -> (tensor<2x4x4xf32>, tensor<i32>)
  return
}
