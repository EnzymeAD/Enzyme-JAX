// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s

// all results lifted out of a constant-trip while loop
func.func @while_tridiagonal_solve(%arg0: tensor<4x5xf64>, %arg1: tensor<4x5xf64>, %arg2: tensor<4x5xf64>, %arg3: tensor<4x5x2xf64>) -> (tensor<4x5x2xf64>, tensor<4xi32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %init0 = stablehlo.constant dense<0.0> : tensor<4x5x2xf64>
  %init1 = stablehlo.constant dense<0> : tensor<4xi32>
  %r:3 = stablehlo.while(%i = %c0, %acc0 = %init0, %acc1 = %init1) : tensor<i64>, tensor<4x5x2xf64>, tensor<4xi32>
  cond {
    %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    %s0 = stablehlo.dynamic_slice %arg0, %i, %c0, sizes = [1, 5] : (tensor<4x5xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
    %x0 = stablehlo.reshape %s0 : (tensor<1x5xf64>) -> tensor<5xf64>
    %s1 = stablehlo.dynamic_slice %arg1, %i, %c0, sizes = [1, 5] : (tensor<4x5xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
    %x1 = stablehlo.reshape %s1 : (tensor<1x5xf64>) -> tensor<5xf64>
    %s2 = stablehlo.dynamic_slice %arg2, %i, %c0, sizes = [1, 5] : (tensor<4x5xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
    %x2 = stablehlo.reshape %s2 : (tensor<1x5xf64>) -> tensor<5xf64>
    %s3 = stablehlo.dynamic_slice %arg3, %i, %c0, %c0, sizes = [1, 5, 2] : (tensor<4x5x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x5x2xf64>
    %x3 = stablehlo.reshape %s3 : (tensor<1x5x2xf64>) -> tensor<5x2xf64>
    %y:2 = enzymexla.linalg.tridiagonal_solve %x0, %x1, %x2, %x3 : (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5x2xf64>) -> (tensor<5x2xf64>, tensor<i32>)
    %u0 = stablehlo.reshape %y#0 : (tensor<5x2xf64>) -> tensor<1x5x2xf64>
    %new0 = stablehlo.dynamic_update_slice %acc0, %u0, %i, %c0, %c0 : (tensor<4x5x2xf64>, tensor<1x5x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x5x2xf64>
    %u1 = stablehlo.reshape %y#1 : (tensor<i32>) -> tensor<1xi32>
    %new1 = stablehlo.dynamic_update_slice %acc1, %u1, %i : (tensor<4xi32>, tensor<1xi32>, tensor<i64>) -> tensor<4xi32>
    stablehlo.return %next, %new0, %new1 : tensor<i64>, tensor<4x5x2xf64>, tensor<4xi32>
  }
  return %r#1, %r#2 : tensor<4x5x2xf64>, tensor<4xi32>
}

// CHECK-LABEL: func.func @while_tridiagonal_solve(
// CHECK-NOT: stablehlo.while
// CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<4x5xf64>, tensor<4x5xf64>, tensor<4x5xf64>, tensor<4x5x2xf64>) -> (tensor<4x5x2xf64>, tensor<4xi32>)
// CHECK-NOT: stablehlo.while
// CHECK-NOT: enzymexla.linalg.tridiagonal_solve
