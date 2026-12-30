// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dus_dus_concat<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The outer update overwrites the head of the inner one, so what survives of
// the inner update is its tail.
func.func @main(%x: tensor<4xf32>, %u1: tensor<2xf32>, %u2: tensor<3xf32>) -> tensor<4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c1 : (tensor<4xf32>, tensor<3xf32>, tensor<i64>) -> tensor<4xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c0 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  return %d1 : tensor<4xf32>
}

// CHECK: %[[TAIL:.+]] = stablehlo.slice %arg2 [1:3] : (tensor<3xf32>) -> tensor<2xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg1, %[[TAIL]], dim = 0 : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CAT]], %c : (tensor<4xf32>, tensor<4xf32>, tensor<i64>) -> tensor<4xf32>

// -----

// Case 6 on the second dimension of a rank 2 tensor: the other dimensions
// match, so the tail is taken along dimension 1 only.
func.func @dim1(%x: tensor<2x6xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x4xf32>) -> tensor<2x6xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c0, %c2 : (tensor<2x6xf32>, tensor<2x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x6xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c0, %c1 : (tensor<2x6xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<2x6xf32>
  return %d1 : tensor<2x6xf32>
}

// CHECK-LABEL: func.func @dim1
// CHECK: %[[TAIL:.+]] = stablehlo.slice %arg2 [0:2, 1:4] : (tensor<2x4xf32>) -> tensor<2x3xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg1, %[[TAIL]], dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x5xf32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CAT]], %c, %c_0

// -----

// A single surviving element of the inner update, at a non-zero outer start.
func.func @one_left(%x: tensor<6xf32>, %u1: tensor<2xf32>, %u2: tensor<2xf32>) -> tensor<6xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c2 : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c1 : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
  return %d1 : tensor<6xf32>
}

// Outer covers [1,3), inner [2,4): the inner element 3 survives.
// CHECK-LABEL: func.func @one_left
// CHECK: %[[TAIL:.+]] = stablehlo.slice %arg2 [1:2] : (tensor<2xf32>) -> tensor<1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg1, %[[TAIL]], dim = 0 : (tensor<2xf32>, tensor<1xf32>) -> tensor<3xf32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CAT]], %c

// -----

// The mirror overlap, where the outer update overwrites the tail of the inner
// one, keeps the head of the inner update.
func.func @overwrite_tail(%x: tensor<6xf32>, %u1: tensor<2xf32>, %u2: tensor<3xf32>) -> tensor<6xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c1 : (tensor<6xf32>, tensor<3xf32>, tensor<i64>) -> tensor<6xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c3 : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
  return %d1 : tensor<6xf32>
}

// CHECK-LABEL: func.func @overwrite_tail
// CHECK: %[[HEAD:.+]] = stablehlo.slice %arg2 [0:2] : (tensor<3xf32>) -> tensor<2xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[HEAD]], %arg1, dim = 0 : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CAT]], %c

// -----

// A runtime start on the differing dimension is not rewritten.
func.func @dynamic_start(%x: tensor<4xf32>, %u1: tensor<2xf32>, %u2: tensor<3xf32>, %i: tensor<i64>) -> tensor<4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c1 : (tensor<4xf32>, tensor<3xf32>, tensor<i64>) -> tensor<4xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %i : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  return %d1 : tensor<4xf32>
}

// CHECK-LABEL: func.func @dynamic_start
// CHECK-NOT: stablehlo.concatenate
// CHECK-COUNT-2: stablehlo.dynamic_update_slice

// -----

// Two dimensions differing in start is not a single-dimension overlap.
func.func @two_dims(%x: tensor<4x4xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c1, %c1 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<4x4xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c0, %c0 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<4x4xf32>
  return %d1 : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @two_dims
// CHECK-NOT: stablehlo.concatenate
// CHECK-COUNT-2: stablehlo.dynamic_update_slice

// -----

// The outer update lies inside the inner one, so it is applied to the inner
// update instead.
func.func @outer_within_inner(%x: tensor<6xf32>, %u1: tensor<2xf32>, %u2: tensor<4xf32>) -> tensor<6xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c1 : (tensor<6xf32>, tensor<4xf32>, tensor<i64>) -> tensor<6xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c2 : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
  return %d1 : tensor<6xf32>
}

// CHECK-LABEL: func.func @outer_within_inner
// CHECK: %[[IN:.+]] = stablehlo.dynamic_update_slice %arg2, %arg1, %c
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[IN]], %c
