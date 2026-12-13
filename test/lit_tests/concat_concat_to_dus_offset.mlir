// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=concat_concat_to_dus<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The update is offset by the width of the left border along the inner
// concatenation dimension, not along the outer one.
func.func @main(%x: tensor<4x4xf32>, %m0: tensor<2x2xf32>, %m1: tensor<2x2xf32>) -> tensor<4x4xf32> {
  %a0 = stablehlo.slice %x [0:2, 0:1] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %b0 = stablehlo.slice %x [0:2, 3:4] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %a1 = stablehlo.slice %x [2:4, 0:1] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %b1 = stablehlo.slice %x [2:4, 3:4] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %i0 = stablehlo.concatenate %a0, %m0, %b0, dim = 1 : (tensor<2x1xf32>, tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %i1 = stablehlo.concatenate %a1, %m1, %b1, dim = 1 : (tensor<2x1xf32>, tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %r = stablehlo.concatenate %i0, %i1, dim = 0 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  return %r : tensor<4x4xf32>
}

// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %{{.+}}, %{{.+}}, %[[C0]], %[[C1]] :

// -----

// Borders of different widths: the update is offset by the left one.
func.func @asymmetric(%x: tensor<4x6xf32>, %m0: tensor<2x3xf32>, %m1: tensor<2x3xf32>) -> tensor<4x6xf32> {
  %a0 = stablehlo.slice %x [0:2, 0:2] : (tensor<4x6xf32>) -> tensor<2x2xf32>
  %b0 = stablehlo.slice %x [0:2, 5:6] : (tensor<4x6xf32>) -> tensor<2x1xf32>
  %a1 = stablehlo.slice %x [2:4, 0:2] : (tensor<4x6xf32>) -> tensor<2x2xf32>
  %b1 = stablehlo.slice %x [2:4, 5:6] : (tensor<4x6xf32>) -> tensor<2x1xf32>
  %i0 = stablehlo.concatenate %a0, %m0, %b0, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x1xf32>) -> tensor<2x6xf32>
  %i1 = stablehlo.concatenate %a1, %m1, %b1, dim = 1 : (tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x1xf32>) -> tensor<2x6xf32>
  %r = stablehlo.concatenate %i0, %i1, dim = 0 : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<4x6xf32>
  return %r : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @asymmetric
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %{{.+}}, %{{.+}}, %[[C0]], %[[C2]] :

// -----

// The roles of the dimensions swapped: the inner concatenations run along
// dimension 0 and the outer one along dimension 1.
func.func @swapped(%x: tensor<4x4xf32>, %m0: tensor<2x2xf32>, %m1: tensor<2x2xf32>) -> tensor<4x4xf32> {
  %a0 = stablehlo.slice %x [0:1, 0:2] : (tensor<4x4xf32>) -> tensor<1x2xf32>
  %b0 = stablehlo.slice %x [3:4, 0:2] : (tensor<4x4xf32>) -> tensor<1x2xf32>
  %a1 = stablehlo.slice %x [0:1, 2:4] : (tensor<4x4xf32>) -> tensor<1x2xf32>
  %b1 = stablehlo.slice %x [3:4, 2:4] : (tensor<4x4xf32>) -> tensor<1x2xf32>
  %i0 = stablehlo.concatenate %a0, %m0, %b0, dim = 0 : (tensor<1x2xf32>, tensor<2x2xf32>, tensor<1x2xf32>) -> tensor<4x2xf32>
  %i1 = stablehlo.concatenate %a1, %m1, %b1, dim = 0 : (tensor<1x2xf32>, tensor<2x2xf32>, tensor<1x2xf32>) -> tensor<4x2xf32>
  %r = stablehlo.concatenate %i0, %i1, dim = 1 : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
  return %r : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @swapped
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %{{.+}}, %{{.+}}, %[[C1]], %[[C0]] :

// -----

// Three inner concatenations along the outer dimension.
func.func @three_rows(%x: tensor<3x4xf32>, %m0: tensor<1x2xf32>, %m1: tensor<1x2xf32>, %m2: tensor<1x2xf32>) -> tensor<3x4xf32> {
  %a0 = stablehlo.slice %x [0:1, 0:1] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %b0 = stablehlo.slice %x [0:1, 3:4] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %a1 = stablehlo.slice %x [1:2, 0:1] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %b1 = stablehlo.slice %x [1:2, 3:4] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %a2 = stablehlo.slice %x [2:3, 0:1] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %b2 = stablehlo.slice %x [2:3, 3:4] : (tensor<3x4xf32>) -> tensor<1x1xf32>
  %i0 = stablehlo.concatenate %a0, %m0, %b0, dim = 1 : (tensor<1x1xf32>, tensor<1x2xf32>, tensor<1x1xf32>) -> tensor<1x4xf32>
  %i1 = stablehlo.concatenate %a1, %m1, %b1, dim = 1 : (tensor<1x1xf32>, tensor<1x2xf32>, tensor<1x1xf32>) -> tensor<1x4xf32>
  %i2 = stablehlo.concatenate %a2, %m2, %b2, dim = 1 : (tensor<1x1xf32>, tensor<1x2xf32>, tensor<1x1xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %i0, %i1, %i2, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  return %r : tensor<3x4xf32>
}

// CHECK-LABEL: func.func @three_rows
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[MID:.+]] = stablehlo.concatenate %{{.+}}, %{{.+}}, %{{.+}}, dim = 0 : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<3x2xf32>
// CHECK: stablehlo.dynamic_update_slice %{{.+}}, %[[MID]], %[[C0]], %[[C1]] :

// -----

// Borders read from different tensors are not a single slice.
func.func @different_sources(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>, %m0: tensor<2x2xf32>, %m1: tensor<2x2xf32>) -> tensor<4x4xf32> {
  %a0 = stablehlo.slice %x [0:2, 0:1] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %b0 = stablehlo.slice %y [0:2, 3:4] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %a1 = stablehlo.slice %x [2:4, 0:1] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %b1 = stablehlo.slice %y [2:4, 3:4] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %i0 = stablehlo.concatenate %a0, %m0, %b0, dim = 1 : (tensor<2x1xf32>, tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %i1 = stablehlo.concatenate %a1, %m1, %b1, dim = 1 : (tensor<2x1xf32>, tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %r = stablehlo.concatenate %i0, %i1, dim = 0 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  return %r : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @different_sources
// CHECK-NOT: stablehlo.dynamic_update_slice
