// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=elementwise_all_transpose_operands_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// Broadcasts that only permute and insert unit dimensions sink below the
// elementwise op, as transposes do.
func.func @sub(%arg0: tensor<3x5xf32>, %arg1: tensor<3x5xf32>) -> tensor<5x1x3xf32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 0] : (tensor<3x5xf32>) -> tensor<5x1x3xf32>
  %1 = stablehlo.broadcast_in_dim %arg1, dims = [2, 0] : (tensor<3x5xf32>) -> tensor<5x1x3xf32>
  %2 = stablehlo.subtract %0, %1 : tensor<5x1x3xf32>
  return %2 : tensor<5x1x3xf32>
}

// CHECK-LABEL: func.func @sub
// CHECK-SAME:    (%[[ARG0:.+]]: tensor<3x5xf32>, %[[ARG1:.+]]: tensor<3x5xf32>)
// CHECK-NEXT:    %[[SUB:.+]] = stablehlo.subtract %[[ARG0]], %[[ARG1]] : tensor<3x5xf32>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SUB]], dims = [2, 0] : (tensor<3x5xf32>) -> tensor<5x1x3xf32>
// CHECK-NEXT:    return %[[BCAST]]

// A splat constant operand is rebuilt at the operand shape.
func.func @compare_splat(%arg0: tensor<3x5xf32>) -> tensor<5x1x3xi1> {
  %cst = stablehlo.constant dense<1.000000e+00> : tensor<5x1x3xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 0] : (tensor<3x5xf32>) -> tensor<5x1x3xf32>
  %1 = stablehlo.compare LT, %0, %cst : (tensor<5x1x3xf32>, tensor<5x1x3xf32>) -> tensor<5x1x3xi1>
  return %1 : tensor<5x1x3xi1>
}

// CHECK-LABEL: func.func @compare_splat
// CHECK-SAME:    (%[[ARG0:.+]]: tensor<3x5xf32>)
// CHECK:         %[[CST:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<3x5xf32>
// CHECK:         %[[CMP:.+]] = stablehlo.compare LT, %[[ARG0]], %[[CST]] : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xi1>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[CMP]], dims = [2, 0] : (tensor<3x5xi1>) -> tensor<5x1x3xi1>
// CHECK-NEXT:    return %[[BCAST]]

// Broadcasts with different dimensions do not commute with the op.
func.func @different_dims(%arg0: tensor<3x5xf32>, %arg1: tensor<5x3xf32>) -> tensor<5x1x3xf32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 0] : (tensor<3x5xf32>) -> tensor<5x1x3xf32>
  %1 = stablehlo.broadcast_in_dim %arg1, dims = [0, 2] : (tensor<5x3xf32>) -> tensor<5x1x3xf32>
  %2 = stablehlo.add %0, %1 : tensor<5x1x3xf32>
  return %2 : tensor<5x1x3xf32>
}

// CHECK-LABEL: func.func @different_dims
// CHECK:         stablehlo.broadcast_in_dim
// CHECK:         stablehlo.broadcast_in_dim
// CHECK:         stablehlo.add {{.*}} : tensor<5x1x3xf32>
