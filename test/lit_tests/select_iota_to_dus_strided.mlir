// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=select_comp_iota_to_dus<1>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The sliced iota counts 0, 2, 4, 6, so its bounds are not positions.
// CHECK-LABEL: func.func @main
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: stablehlo.select
func.func @main(%t: tensor<4xf32>, %f: tensor<4xf32>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<8xi32>
  %s = stablehlo.slice %i [0:8:2] : (tensor<8xi32>) -> tensor<4xi32>
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %c6 = stablehlo.constant dense<6> : tensor<4xi32>
  %p1 = stablehlo.compare GE, %s, %c2 : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  %p2 = stablehlo.compare LT, %s, %c6 : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  %p = stablehlo.and %p1, %p2 : tensor<4xi1>
  %r = stablehlo.select %p, %t, %f : tensor<4xi1>, tensor<4xf32>
  return %r : tensor<4xf32>
}
