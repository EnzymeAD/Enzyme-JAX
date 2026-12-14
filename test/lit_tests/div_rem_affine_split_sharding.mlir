// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=div_simplify;rem_simplify;reshape_broadcast;reshape_iota" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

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

// Broadcast-wrapped multiply quotient inherits sdy.sharding on the final
// broadcast_in_dim.
func.func @bcast_mul_inherits_sharding() -> tensor<4x8xi64> {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c8_1d = stablehlo.constant dense<8> : tensor<4xi64>
  %k8 = stablehlo.multiply %k, %c8_1d : tensor<4xi64>
  %kb = stablehlo.broadcast_in_dim %k8, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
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

// Broadcast-wrapped divided constant inherits sdy.sharding on the final
// broadcast_in_dim only.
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

// Rank-0 broadcast-wrapped multiply quotient inherits sdy.sharding on the final
// rank-0 broadcast_in_dim.
func.func @bcast_rank0_mul_inherits_sharding(%k_in: tensor<i64>) -> tensor<4x8xi64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c8_0d = stablehlo.constant dense<8> : tensor<i64>
  %k = stablehlo.clamp %c0, %k_in, %c3 : tensor<i64>
  %k8 = stablehlo.multiply %k, %c8_0d : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %k8, dims = [] : (tensor<i64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_rank0_mul_inherits_sharding(
// CHECK:         %[[K:.+]] = stablehlo.clamp
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<i64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[Q]]

// Rank-0 broadcast-wrapped constant quotient inherits sdy.sharding on the final
// rank-0 broadcast_in_dim.
func.func @bcast_rank0_const_inherits_sharding() -> tensor<4x8xi64> {
  %c24 = stablehlo.constant dense<24> : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %c24, dims = [] : (tensor<i64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xi64>
  return %q : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_rank0_const_inherits_sharding()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<i64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[Q]]

// ReshapeBroadcast regrouping preserves sdy.sharding on the replacement
// broadcast_in_dim.
func.func @reshape_broadcast_regroup_inherits_sharding(%x: tensor<4xi64>) -> tensor<4x8xi64> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<4xi64>) -> tensor<4x2x4xi64>
  %r = stablehlo.reshape %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4x2x4xi64>) -> tensor<4x8xi64>
  return %r : tensor<4x8xi64>
}
// CHECK-LABEL: func.func @reshape_broadcast_regroup_inherits_sharding(
// CHECK-SAME:    %[[X:.+]]: tensor<4xi64>)
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[B]]

// Multi-axis ReshapeIota tags ONLY the final op with sdy.sharding, leaving
// intermediate iota/constant/multiply ops unsharded.
func.func @reshape_iota_multi_axis_only_final_op_sharded() -> tensor<4x4xi64> {
  %y0 = stablehlo.iota dim = 0 : tensor<2x2x2x2xi64>
  %y1 = stablehlo.iota dim = 1 : tensor<2x2x2x2xi64>
  %x0 = stablehlo.iota dim = 2 : tensor<2x2x2x2xi64>
  %x1 = stablehlo.iota dim = 3 : tensor<2x2x2x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<2x2x2x2xi64>
  %c10 = stablehlo.constant dense<10> : tensor<2x2x2x2xi64>
  %y0_2 = stablehlo.multiply %y0, %c2 : tensor<2x2x2x2xi64>
  %y = stablehlo.add %y0_2, %y1 : tensor<2x2x2x2xi64>
  %y10 = stablehlo.multiply %y, %c10 : tensor<2x2x2x2xi64>
  %x0_2 = stablehlo.multiply %x0, %c2 : tensor<2x2x2x2xi64>
  %x = stablehlo.add %x0_2, %x1 : tensor<2x2x2x2xi64>
  %sum = stablehlo.add %y10, %x : tensor<2x2x2x2xi64>
  %res = stablehlo.reshape %sum {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<2x2x2x2xi64>) -> tensor<4x4xi64>
  return %res : tensor<4x4xi64>
}
// CHECK-LABEL: func.func @reshape_iota_multi_axis_only_final_op_sharded()
// CHECK-NEXT:    %[[C10:.+]] = stablehlo.constant dense<10> : tensor<4x4xi64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 0 : tensor<4x4xi64>
// CHECK-NEXT:    %[[Y10:.+]] = stablehlo.multiply %[[Y]], %[[C10]] : tensor<4x4xi64>
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 1 : tensor<4x4xi64>
// CHECK-NEXT:    %[[RES:.+]] = stablehlo.add %[[Y10]], %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x4xi64>
// CHECK-NEXT:    return %[[RES]]
