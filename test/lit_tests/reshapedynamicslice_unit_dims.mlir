// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=reshape_dynamic_slice(1)" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// Either unit dimension of the slice may be the one the reshape removes. The
// runtime start belongs to dimension 1, whose extent is one, and must not
// become a start along dimension 0.
// CHECK-LABEL: func.func @main
// CHECK: %[[R:.+]] = stablehlo.reshape %arg0 : (tensor<2x1x5xf32>) -> tensor<2x5xf32>
// CHECK: stablehlo.dynamic_slice %[[R]], %c, %c, sizes = [1, 5]
func.func @main(%x: tensor<2x1x5xf32>, %i: tensor<i32>) -> tensor<1x5xf32> {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %d = stablehlo.dynamic_slice %x, %c, %i, %c, sizes = [1, 1, 5] : (tensor<2x1x5xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x5xf32>
  %r = stablehlo.reshape %d : (tensor<1x1x5xf32>) -> tensor<1x5xf32>
  return %r : tensor<1x5xf32>
}

// -----

// The other unit dimension: the removed one is the leading one and the
// runtime start belongs to the dimension that is kept.
// CHECK-LABEL: func.func @leading
// CHECK: %[[R:.+]] = stablehlo.reshape %arg0 : (tensor<1x6x5xf32>) -> tensor<6x5xf32>
// CHECK: stablehlo.dynamic_slice %[[R]], %arg1, %c, sizes = [2, 5]
func.func @leading(%x: tensor<1x6x5xf32>, %i: tensor<i32>) -> tensor<2x5xf32> {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %d = stablehlo.dynamic_slice %x, %c, %i, %c, sizes = [1, 2, 5] : (tensor<1x6x5xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x5xf32>
  %r = stablehlo.reshape %d : (tensor<1x2x5xf32>) -> tensor<2x5xf32>
  return %r : tensor<2x5xf32>
}

// -----

// A slice of size one in a dimension of a larger extent is not a unit
// dimension of the operand, so the reshape cannot be moved above it.
// CHECK-LABEL: func.func @sliced_unit
// CHECK-NOT: stablehlo.reshape %arg0
// CHECK: stablehlo.dynamic_slice %arg0, %arg1, %c, sizes = [1, 5]
func.func @sliced_unit(%x: tensor<3x5xf32>, %i: tensor<i32>) -> tensor<5xf32> {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %d = stablehlo.dynamic_slice %x, %i, %c, sizes = [1, 5] : (tensor<3x5xf32>, tensor<i32>, tensor<i32>) -> tensor<1x5xf32>
  %r = stablehlo.reshape %d : (tensor<1x5xf32>) -> tensor<5xf32>
  return %r : tensor<5xf32>
}

// -----

// Both removed dimensions are unit dimensions of the operand: the starts of
// both are dropped, whatever they are.
// CHECK-LABEL: func.func @both_unit
// CHECK: %[[R:.+]] = stablehlo.reshape %arg0 : (tensor<1x4x1xf32>) -> tensor<4xf32>
// CHECK: stablehlo.dynamic_slice %[[R]], %arg3, sizes = [2]
func.func @both_unit(%x: tensor<1x4x1xf32>, %i: tensor<i32>, %j: tensor<i32>, %k: tensor<i32>) -> tensor<2xf32> {
  %d = stablehlo.dynamic_slice %x, %i, %k, %j, sizes = [1, 2, 1] : (tensor<1x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x1xf32>
  %r = stablehlo.reshape %d : (tensor<1x2x1xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}
