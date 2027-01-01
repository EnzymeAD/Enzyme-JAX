// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s


// CHECK-LABEL: func.func @default_blocksize(
func.func @default_blocksize(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.geqrt %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:3 = enzymexla.lapack.geqrt %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @blocksize(
func.func @blocksize(%arg0: tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x4xcomplex<f32>>, tensor<2x2x4xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.geqrt %arg0 <blocksize = 2{{.*}}> : (tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x4xcomplex<f32>>, tensor<2x2x4xcomplex<f32>>, tensor<2xi32>)
  %0:3 = enzymexla.lapack.geqrt %arg0 <{blocksize = 2 : i64}> : (tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x4xcomplex<f32>>, tensor<2x2x4xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x8x4xcomplex<f32>>, tensor<2x2x4xcomplex<f32>>, tensor<2xi32>
}

// -----


func.func @invalid_blocksize(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `blocksize` to be in [1, min(m, n)]}}
  %0:3 = enzymexla.lapack.geqrt %a <{blocksize = 5 : i64}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<5x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_t(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `T` to have shape [..., blocksize, min(m, n)] and the element type of `input`}}
  %0:3 = enzymexla.lapack.geqrt %a <{blocksize = 2 : i64}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_output(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `output` to have the type of `input`}}
  %0:3 = enzymexla.lapack.geqrt %a : (tensor<8x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x8x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:3 = enzymexla.lapack.geqrt %a : (tensor<2x8x4xf32>) -> (tensor<2x8x4xf32>, tensor<2x4x4xf32>, tensor<i32>)
  return
}
