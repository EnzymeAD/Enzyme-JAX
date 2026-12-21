// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=reduce_const_prop" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// i1 is a boolean (false < true), not a signed integer holding -1 or 0.
func.func @max_i1() -> tensor<i1> {
  %c = stablehlo.constant dense<[false, true, false]> : tensor<3xi1>
  %init = stablehlo.constant dense<false> : tensor<i1>
  %0 = stablehlo.reduce(%c init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
  return %0 : tensor<i1>
}

// CHECK-LABEL: func.func @max_i1
// CHECK: %c = stablehlo.constant dense<true> : tensor<i1>

func.func @min_i1() -> tensor<i1> {
  %c = stablehlo.constant dense<[true, false, true]> : tensor<3xi1>
  %init = stablehlo.constant dense<true> : tensor<i1>
  %0 = stablehlo.reduce(%c init: %init) applies stablehlo.minimum across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
  return %0 : tensor<i1>
}

// CHECK-LABEL: func.func @min_i1
// CHECK: %c = stablehlo.constant dense<false> : tensor<i1>
