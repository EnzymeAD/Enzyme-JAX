// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s


// CHECK-LABEL: func.func @single(
func.func @single(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>, %arg3: tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<i32>) {
  // CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<i32>)
  %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<i32>)
  return %0#0, %0#1 : tensor<4x2xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @batched(
func.func @batched(%arg0: tensor<3x4xf64>, %arg1: tensor<3x4xf64>, %arg2: tensor<3x4xf64>, %arg3: tensor<3x4x1xf64>) -> (tensor<3x4x1xf64>, tensor<3xi64>) {
  // CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4x1xf64>) -> (tensor<3x4x1xf64>, tensor<3xi64>)
  %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4x1xf64>) -> (tensor<3x4x1xf64>, tensor<3xi64>)
  return %0#0, %0#1 : tensor<3x4x1xf64>, tensor<3xi64>
}

// -----

func.func @mismatched_diagonals(%arg0: tensor<64xf32>, %arg1: tensor<63xf32>, %arg2: tensor<64xf32>, %arg3: tensor<64x32xf32>) -> tensor<64x32xf32> {
    // expected-error @+1 {{requires all diagonals to have the same type}}
    %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3: (tensor<64xf32>, tensor<63xf32>, tensor<64xf32>, tensor<64x32xf32>) -> (tensor<64x32xf32>, tensor<i32>)
    return %0#0 : tensor<64x32xf32>
}

// -----

func.func @mismatched_rhs(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>, %arg2: tensor<64x64xf32>, %arg3: tensor<64x64xf32>) -> tensor<64x64xf32> {
    // expected-error @+1 {{requires the leading ndim-1 dimensions of `B` to equal the dimensions of the diagonals}}
    %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3: (tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xi32>)
    return %0#0 : tensor<64x64xf32>
}

// -----

func.func @mismatched_info(%arg0: tensor<4x64xf32>, %arg1: tensor<4x64xf32>, %arg2: tensor<4x64xf32>, %arg3: tensor<4x64x2xf32>) -> tensor<4x64x2xf32> {
    // expected-error @+1 {{requires `info` to have the batch dimensions of `B`}}
    %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3: (tensor<4x64xf32>, tensor<4x64xf32>, tensor<4x64xf32>, tensor<4x64x2xf32>) -> (tensor<4x64x2xf32>, tensor<i32>)
    return %0#0 : tensor<4x64x2xf32>
}

// -----

func.func @mismatched_element_type(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4x2xf64>) {
  // expected-error @+1 {{requires the diagonals and `B` to have the same element type}}
  %0:2 = enzymexla.linalg.tridiagonal_solve %a, %b, %c, %d : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4x2xf64>) -> (tensor<4x2xf64>, tensor<i32>)
  return
}

// -----

func.func @mismatched_result(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4x2xf32>) {
  // expected-error @+1 {{requires the result to have the same type as `B`}}
  %0:2 = enzymexla.linalg.tridiagonal_solve %a, %b, %c, %d : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4x2xf32>) -> (tensor<4x3xf32>, tensor<i32>)
  return
}
