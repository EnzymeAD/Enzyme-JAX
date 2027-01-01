// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s

// all results lifted out of a constant-trip while loop
func.func @while_gemqrt(%arg0: tensor<4x3x2xf64>, %arg1: tensor<4x2x2xf64>, %arg2: tensor<4x3x2xf64>) -> tensor<4x3x2xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %init0 = stablehlo.constant dense<0.0> : tensor<4x3x2xf64>
  %r:2 = stablehlo.while(%i = %c0, %acc0 = %init0) : tensor<i64>, tensor<4x3x2xf64>
  cond {
    %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    %s0 = stablehlo.dynamic_slice %arg0, %i, %c0, %c0, sizes = [1, 3, 2] : (tensor<4x3x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x3x2xf64>
    %x0 = stablehlo.reshape %s0 : (tensor<1x3x2xf64>) -> tensor<3x2xf64>
    %s1 = stablehlo.dynamic_slice %arg1, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
    %x1 = stablehlo.reshape %s1 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %s2 = stablehlo.dynamic_slice %arg2, %i, %c0, %c0, sizes = [1, 3, 2] : (tensor<4x3x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x3x2xf64>
    %x2 = stablehlo.reshape %s2 : (tensor<1x3x2xf64>) -> tensor<3x2xf64>
    %y = enzymexla.lapack.gemqrt %x0, %x1, %x2 <{side = #enzymexla.side<left>}> : (tensor<3x2xf64>, tensor<2x2xf64>, tensor<3x2xf64>) -> tensor<3x2xf64>
    %u0 = stablehlo.reshape %y : (tensor<3x2xf64>) -> tensor<1x3x2xf64>
    %new0 = stablehlo.dynamic_update_slice %acc0, %u0, %i, %c0, %c0 : (tensor<4x3x2xf64>, tensor<1x3x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x3x2xf64>
    stablehlo.return %next, %new0 : tensor<i64>, tensor<4x3x2xf64>
  }
  return %r#1 : tensor<4x3x2xf64>
}

// CHECK-LABEL: func.func @while_gemqrt(
// CHECK-NOT: stablehlo.while
// CHECK: enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<4x3x2xf64>, tensor<4x2x2xf64>, tensor<4x3x2xf64>) -> tensor<4x3x2xf64>
// CHECK-NOT: stablehlo.while
// CHECK-NOT: enzymexla.lapack.gemqrt
