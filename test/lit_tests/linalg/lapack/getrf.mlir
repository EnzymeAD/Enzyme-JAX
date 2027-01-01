// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s


// CHECK-LABEL: func.func @tall(
func.func @tall(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.getrf %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>)
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x4xf32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>
}

// CHECK-LABEL: func.func @batched(
func.func @batched(%arg0: tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.getrf %arg0 : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2xi32>)
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<2x4x4xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<2x4x4xcomplex<f32>>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<2xi32>
}

// CHECK-LABEL: func.func @dynamic(
func.func @dynamic(%arg0: tensor<?x4xf32>) -> (tensor<?x4xf32>, tensor<?xi32>, tensor<?xi32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.getrf %arg0 : (tensor<?x4xf32>) -> (tensor<?x4xf32>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<?x4xf32>) -> (tensor<?x4xf32>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<?x4xf32>, tensor<?xi32>, tensor<?xi32>, tensor<i32>
}

// -----


func.func @invalid_vector(%a: tensor<4xf32>) {
  // expected-error @+1 {{operand #0 must be (batched) matrix}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  return
}

// -----

func.func @invalid_integer(%a: tensor<4x4xi32>) {
  // expected-error @+1 {{operand #0 must be (batched) matrix}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<4x4xi32>) -> (tensor<4x4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  return
}

// -----

func.func @invalid_pivots(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `pivots` to have shape [..., min(m, n)]}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8xi32>, tensor<8xi32>, tensor<i32>)
  return
}

// -----

func.func @invalid_permutation(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `permutation` to have shape [..., m]}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x4x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<2x4x4xf32>) -> (tensor<2x4x4xf32>, tensor<2x4xi32>, tensor<2x4xi32>, tensor<i32>)
  return
}

// -----

func.func @invalid_output(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0:4 = enzymexla.lapack.getrf %a : (tensor<8x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>)
  return
}
