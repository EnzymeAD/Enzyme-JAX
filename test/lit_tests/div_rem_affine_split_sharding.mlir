// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=div_simplify;rem_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Direct collapse to an existing SSA value declines when sharding differs
// (here %k has no sharding while the divide carries an explicit sharding).
func.func @direct_sharding_mismatch_kept() -> tensor<4x8xi64> {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %lin = stablehlo.add %k8, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @direct_sharding_mismatch_kept()
// CHECK:         stablehlo.divide
// CHECK-SAME:    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>

// Direct collapse succeeds when the existing SSA value has the same sharding.
func.func @direct_same_sharding() -> tensor<4x8xi64> {
  %k = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %lin = stablehlo.add %k8, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @direct_same_sharding()
// CHECK-NEXT:    %[[K:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
// CHECK-NEXT:    return %[[K]]

// Newly materialized ops inherit the replaced op's sdy.sharding.
func.func @new_op_inherits_sharding() -> tensor<4x8xi64> {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %c16 = stablehlo.constant dense<16> : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %s = stablehlo.add %k8, %y : tensor<4x8xi64>
  %lin = stablehlo.add %s, %c16 : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @new_op_inherits_sharding()
// CHECK-NEXT:    %[[C2:.+]] = stablehlo.constant dense<2> : tensor<4x8xi64>
// CHECK-NEXT:    %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4x8xi64>
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.add %[[K]], %[[C2]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
// CHECK-NEXT:    return %[[Q]]

// The broadcast of a divided constant inherits the sdy.sharding, not the
// constant.
func.func @bcast_const_inherits_sharding() -> tensor<4x8xi64> {
  %k_scaled = stablehlo.constant dense<[8, 16, 24, 32]> : tensor<4xi64>
  %kb = stablehlo.broadcast_in_dim %k_scaled, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_const_inherits_sharding()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi64>
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[Q]]

// The broadcast rebuilt from a broadcast-of-multiply term inherits the divide's
// sdy.sharding, not the inner operand.
func.func @bcast_mul_inherits_sharding() -> tensor<4x8xi64> {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c8_1d = stablehlo.constant dense<8> : tensor<4xi64>
  %k8_1d = stablehlo.multiply %k, %c8_1d : tensor<4xi64>
  %kb = stablehlo.broadcast_in_dim %k8_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_mul_inherits_sharding()
// CHECK-NEXT:    %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[Q]]
