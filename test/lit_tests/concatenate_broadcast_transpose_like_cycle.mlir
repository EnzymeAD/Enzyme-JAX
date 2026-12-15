// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=concatenate_broadcast_in_dim;transpose_like_broadcast_concat;broadcast_reshape" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// concatenate_broadcast_in_dim used to pull these broadcasts out of the
// concatenate as one that only permutes and inserts unit dimensions, which
// transpose_like_broadcast_concat moved back onto the operands and
// broadcast_reshape folded into the input again, forever.

// The first operand broadcasts a splat constant.
func.func @splat_first(%a: tensor<4x1x2xf64>) -> tensor<5x1x4x1xf64> {
  %cst = stablehlo.constant dense<2.0> : tensor<4x1x3xf64>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [2, 1, 0] : (tensor<4x1x3xf64>) -> tensor<3x1x4x1xf64>
  %1 = stablehlo.broadcast_in_dim %a, dims = [2, 1, 0] : (tensor<4x1x2xf64>) -> tensor<2x1x4x1xf64>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<3x1x4x1xf64>, tensor<2x1x4x1xf64>) -> tensor<5x1x4x1xf64>
  return %2 : tensor<5x1x4x1xf64>
}

// CHECK-LABEL: func.func @splat_first(
// CHECK-SAME: %[[A:[^ ,:)]+]]: tensor<4x1x2xf64>) -> tensor<5x1x4x1xf64> {
// CHECK-NEXT: %[[CST:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x1x3xf64>
// CHECK-NEXT: %[[V0:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[CST]], dims = [2, 1, 0] : (tensor<4x1x3xf64>) -> tensor<3x1x4x1xf64>
// CHECK-NEXT: %[[V1:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[A]], dims = [2, 1, 0] : (tensor<4x1x2xf64>) -> tensor<2x1x4x1xf64>
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.concatenate %[[V0]], %[[V1]], dim = 0 : (tensor<3x1x4x1xf64>, tensor<2x1x4x1xf64>) -> tensor<5x1x4x1xf64>
// CHECK-NEXT: return %[[V2]] : tensor<5x1x4x1xf64>
// CHECK-NEXT: }

// The broadcasts are permutations that keep a unit dimension.
func.func @permute_unit(%a: tensor<4x1x2xf64>, %b: tensor<4x1x3xf64>) -> tensor<5x1x4xf64> {
  %0 = stablehlo.broadcast_in_dim %b, dims = [2, 1, 0] : (tensor<4x1x3xf64>) -> tensor<3x1x4xf64>
  %1 = stablehlo.broadcast_in_dim %a, dims = [2, 1, 0] : (tensor<4x1x2xf64>) -> tensor<2x1x4xf64>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<3x1x4xf64>, tensor<2x1x4xf64>) -> tensor<5x1x4xf64>
  return %2 : tensor<5x1x4xf64>
}

// CHECK-LABEL: func.func @permute_unit(
// CHECK-SAME: %[[A:[^ ,:)]+]]: tensor<4x1x2xf64>, %[[B:[^ ,:)]+]]: tensor<4x1x3xf64>) -> tensor<5x1x4xf64> {
// CHECK-NEXT: %[[V0:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[B]], dims = [2, 1, 0] : (tensor<4x1x3xf64>) -> tensor<3x1x4xf64>
// CHECK-NEXT: %[[V1:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[A]], dims = [2, 1, 0] : (tensor<4x1x2xf64>) -> tensor<2x1x4xf64>
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.concatenate %[[V0]], %[[V1]], dim = 0 : (tensor<3x1x4xf64>, tensor<2x1x4xf64>) -> tensor<5x1x4xf64>
// CHECK-NEXT: return %[[V2]] : tensor<5x1x4xf64>
// CHECK-NEXT: }
