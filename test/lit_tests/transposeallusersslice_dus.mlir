// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_all_users_slice<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The update is carried back into the operand's layout by the inverse of the
// permutation.
// CHECK-LABEL: func.func @main
// CHECK: %[[U:.+]] = stablehlo.transpose %arg1, dims = [2, 0, 1] : (tensor<1x2x1xf32>) -> tensor<1x1x2xf32>
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]], %c, %c, %c : (tensor<2x3x4xf32>, tensor<1x1x2xf32>,
// CHECK: stablehlo.transpose %[[D]], dims = [1, 2, 0]
func.func @main(%x: tensor<2x3x4xf32>, %u: tensor<1x2x1xf32>) -> tensor<3x4x2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %t = stablehlo.transpose %x, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %d = stablehlo.dynamic_update_slice %t, %u, %c0, %c0, %c0 : (tensor<3x4x2xf32>, tensor<1x2x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x2xf32>
  %r = stablehlo.transpose %d, dims = [0, 1, 2] : (tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
  return %r : tensor<3x4x2xf32>
}

// -----

// Distinct runtime starts follow the same permutation as the update: the
// transposed dimensions [2, 0, 1] start at (i, j, k), so the operand's
// dimensions start at (j, k, i).
// CHECK-LABEL: func.func @starts
// CHECK: %[[U:.+]] = stablehlo.transpose %arg1, dims = [1, 2, 0] : (tensor<2x1x3xf32>) -> tensor<1x3x2xf32>
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]], %arg3, %arg4, %arg2 :
// CHECK: stablehlo.transpose %[[D]], dims = [2, 0, 1]
func.func @starts(%x: tensor<2x3x4xf32>, %u: tensor<2x1x3xf32>, %i: tensor<i32>, %j: tensor<i32>, %k: tensor<i32>) -> tensor<2x3x4xf32> {
  %t = stablehlo.transpose %x, dims = [2, 0, 1] : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>
  %d = stablehlo.dynamic_update_slice %t, %u, %i, %j, %k : (tensor<4x2x3xf32>, tensor<2x1x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x3xf32>
  %r = stablehlo.transpose %d, dims = [1, 2, 0] : (tensor<4x2x3xf32>) -> tensor<2x3x4xf32>
  return %r : tensor<2x3x4xf32>
}

// -----

// A transposition that is its own inverse.
// CHECK-LABEL: func.func @swap
// CHECK: %[[U:.+]] = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<2x1xf32>) -> tensor<1x2xf32>
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]], %arg3, %arg2 :
// CHECK: stablehlo.transpose %[[D]], dims = [1, 0]
func.func @swap(%x: tensor<3x4xf32>, %u: tensor<2x1xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<3x4xf32> {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %d = stablehlo.dynamic_update_slice %t, %u, %i, %j : (tensor<4x3xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x3xf32>
  %r = stablehlo.transpose %d, dims = [1, 0] : (tensor<4x3xf32>) -> tensor<3x4xf32>
  return %r : tensor<3x4xf32>
}

// -----

// A slice of the transpose is carried back the same way.
// CHECK-LABEL: func.func @slice
// CHECK: %[[S:.+]] = stablehlo.slice %arg0 [1:3, 0:2, 0:5]
// CHECK: stablehlo.transpose %[[S]], dims = [2, 0, 1]
func.func @slice(%x: tensor<4x3x5xf32>) -> tensor<2x5x2xf32> {
  %t = stablehlo.transpose %x, dims = [2, 0, 1] : (tensor<4x3x5xf32>) -> tensor<5x4x3xf32>
  %s = stablehlo.slice %t [0:5, 1:3, 0:2] : (tensor<5x4x3xf32>) -> tensor<5x2x2xf32>
  %r = stablehlo.transpose %s, dims = [1, 0, 2] : (tensor<5x2x2xf32>) -> tensor<2x5x2xf32>
  return %r : tensor<2x5x2xf32>
}
