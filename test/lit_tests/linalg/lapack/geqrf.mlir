// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s


// CHECK-LABEL: func.func @tall(
func.func @tall(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.geqrf %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<i32>)
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x4xf32>, tensor<4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @wide_batched(
func.func @wide_batched(%arg0: tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x8xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.geqrf %arg0 : (tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x8xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2xi32>)
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x8xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x4x8xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2xi32>
}

// -----


func.func @invalid_tau(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `tau` to have shape [..., min(m, n)] and the element type of `input`}}
  %0:3 = enzymexla.lapack.geqrf %a : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_output(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0:3 = enzymexla.lapack.geqrf %a : (tensor<8x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x8x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:3 = enzymexla.lapack.geqrf %a : (tensor<2x8x4xf32>) -> (tensor<2x8x4xf32>, tensor<2x4xf32>, tensor<i32>)
  return
}
