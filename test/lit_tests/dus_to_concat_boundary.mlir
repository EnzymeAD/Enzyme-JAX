// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dus_to_concat<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// An update that touches the start of the only differing dimension is the
// head of the result.

// CHECK-LABEL: func.func @prefix
// CHECK: %[[T:.+]] = stablehlo.slice %arg0 [1:3]
// CHECK: stablehlo.concatenate %arg1, %[[T]], dim = 0
func.func @prefix(%x: tensor<3xf32>, %u: tensor<1xf32>) -> tensor<3xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c0 : (tensor<3xf32>, tensor<1xf32>, tensor<i64>) -> tensor<3xf32>
  return %r : tensor<3xf32>
}

// -----

// And one that touches the end is its tail.

// CHECK-LABEL: func.func @suffix
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [0:2]
// CHECK: stablehlo.concatenate %[[H]], %arg1, dim = 0
func.func @suffix(%x: tensor<3xf32>, %u: tensor<1xf32>) -> tensor<3xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c2 : (tensor<3xf32>, tensor<1xf32>, tensor<i64>) -> tensor<3xf32>
  return %r : tensor<3xf32>
}

// -----

// With two differing dimensions the inner update is not dropped either.

// CHECK-LABEL: func.func @two_dims
// CHECK: stablehlo.concatenate %arg1, %{{.+}}, dim = 0
// CHECK: stablehlo.concatenate %{{.+}}, %{{.+}}, dim = 1
func.func @two_dims(%x: tensor<4x3xf32>, %u: tensor<2x1xf32>) -> tensor<4x3xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c0, %c2 : (tensor<4x3xf32>, tensor<2x1xf32>, tensor<i64>, tensor<i64>) -> tensor<4x3xf32>
  return %r : tensor<4x3xf32>
}

// -----

// An update in the middle of the only differing dimension keeps both sides.

// CHECK-LABEL: func.func @middle
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [0:1]
// CHECK: %[[M:.+]] = stablehlo.concatenate %arg1, %{{.+}}, dim = 0
// CHECK: stablehlo.concatenate %[[H]], %[[M]], dim = 0
func.func @middle(%x: tensor<4xf32>, %u: tensor<1xf32>) -> tensor<4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c1 : (tensor<4xf32>, tensor<1xf32>, tensor<i64>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// The head and the tail along the second dimension of a rank 2 tensor, the
// first one being fully covered.

// CHECK-LABEL: func.func @prefix_dim1
// CHECK: %[[T:.+]] = stablehlo.slice %arg0 [0:2, 2:5]
// CHECK: stablehlo.concatenate %arg1, %[[T]], dim = 1
func.func @prefix_dim1(%x: tensor<2x5xf32>, %u: tensor<2x2xf32>) -> tensor<2x5xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c0, %c0 : (tensor<2x5xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// CHECK-LABEL: func.func @suffix_dim1
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [0:2, 0:3]
// CHECK: stablehlo.concatenate %[[H]], %arg1, dim = 1
func.func @suffix_dim1(%x: tensor<2x5xf32>, %u: tensor<2x2xf32>) -> tensor<2x5xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c0, %c3 : (tensor<2x5xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// The same on the first dimension, with the second one fully covered.

// CHECK-LABEL: func.func @suffix_dim0
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [0:3, 0:2]
// CHECK: stablehlo.concatenate %[[H]], %arg1, dim = 0
func.func @suffix_dim0(%x: tensor<5x2xf32>, %u: tensor<2x2xf32>) -> tensor<5x2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c3, %c0 : (tensor<5x2xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<5x2xf32>
  return %r : tensor<5x2xf32>
}

// -----

// Two differing dimensions, the update in the far corner.

// CHECK-LABEL: func.func @two_dims_corner
// CHECK: stablehlo.concatenate %{{.+}}, %arg1, dim = 0
// CHECK: stablehlo.concatenate %{{.+}}, %{{.+}}, dim = 1
func.func @two_dims_corner(%x: tensor<4x3xf32>, %u: tensor<2x1xf32>) -> tensor<4x3xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %r = stablehlo.dynamic_update_slice %x, %u, %c2, %c2 : (tensor<4x3xf32>, tensor<2x1xf32>, tensor<i64>, tensor<i64>) -> tensor<4x3xf32>
  return %r : tensor<4x3xf32>
}
