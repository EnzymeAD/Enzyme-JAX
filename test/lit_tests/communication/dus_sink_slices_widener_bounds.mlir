// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A multi-level narrow DUS stencil where each level is sliced at two shifted
// offsets: each DUS widens at most once and the second shifted read reuses the
// widened DUS via rotate instead of cloning shifted DUS copies exponentially.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_widened_dus_via_rotate(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %c: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u0n = stablehlo.negate %u0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b0 = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d0 = stablehlo.dynamic_update_slice %b0, %u0n, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s0l = stablehlo.slice %d0 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s0r = stablehlo.slice %d0 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u1 = stablehlo.add %s0l, %s0r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b1 = stablehlo.slice %c [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %b1, %u1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s1l = stablehlo.slice %d1 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s1r = stablehlo.slice %d1 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u2 = stablehlo.multiply %s1l, %s1r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d2 = stablehlo.dynamic_update_slice %c, %u2, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d2 : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_widened_dus_via_rotate
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg1, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[D0]], %[[R0]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R1:.+]] = "enzymexla.rotate"(%[[D1]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[D1]], %[[R1]]
// CHECK: %[[D2:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: return %[[D2]]

// -----

// Shifted reads of an already full-extent DUS do not shift-clone the DUS;
// they rotate the existing DUS result directly.
sdy.mesh @mesh = <["x"=2]>
func.func @no_shift_clone_full_dus(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d0 = stablehlo.dynamic_update_slice %b, %u0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  %sl = stablehlo.slice %d0 [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %d0 [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %a, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_shift_clone_full_dus
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg1, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-DAG: %[[RL:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-DAG: %[[RR:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[SUM:.+]] = stablehlo.add %[[RL]], %[[RR]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg0, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: return %[[D1]]

// -----

// Shifted iota chains fold to depth <= 1 (cancelling back to bare iota or
// combining into a single subtract), and zero-operand ops (`iota` and
// `sdy.constant`) are deduplicated across anchors.
sdy.mesh @mesh = <["x"=2]>
func.func @fold_shifted_iota_and_dedup_zero_ops(
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xi32>, tensor<16xi32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<2> : tensor<16xi32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %shifted = stablehlo.subtract %iota, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %s0 = stablehlo.slice %shifted [3:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<13xi32>
  %s1 = stablehlo.slice %shifted [4:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<12xi32>
  %k0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<13xi32>
  %k1 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<12xi32>
  %u0 = stablehlo.add %s0, %k0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xi32>
  %u1 = stablehlo.add %s1, %k1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xi32>
  %d0 = stablehlo.dynamic_update_slice %a, %u0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<13xi32>, tensor<i32>) -> tensor<16xi32>
  %d1 = stablehlo.dynamic_update_slice %b, %u1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<12xi32>, tensor<i32>) -> tensor<16xi32>
  return %d0, %d1 : tensor<16xi32>, tensor<16xi32>
}

// CHECK-LABEL: func.func @fold_shifted_iota_and_dedup_zero_ops
// CHECK-DAG: %[[M1:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<-1> : tensor<16xi32>
// CHECK-DAG: %[[IOTA:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
// CHECK-NOT: stablehlo.iota
// CHECK: %[[FOLDED:.+]] = stablehlo.subtract %[[IOTA]], %[[M1]]
// CHECK-NOT: stablehlo.subtract
// CHECK: %[[FIVE:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<16xi32>
// CHECK-NOT: sdy.constant
// CHECK: %[[ADD0:.+]] = stablehlo.add %[[IOTA]], %[[FIVE]]
// CHECK: %[[ADD1:.+]] = stablehlo.add %[[FOLDED]], %[[FIVE]]
// CHECK: stablehlo.dynamic_update_slice %arg0
// CHECK: stablehlo.dynamic_update_slice %arg1

// -----

// An unwidenable sharded input whose fallback pad would move data across
// shards (here low=2, high=0 shifts shard 0's row 6 onto shard 1) must not
// fall back to a communicating sharded pad inside widenSlice.
sdy.mesh @mesh = <["x"=2]>
func.func @no_sharded_fallback_pad(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %s0 = stablehlo.slice %narrow [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %s1 = stablehlo.slice %wide [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_sharded_fallback_pad
// CHECK-NOT: stablehlo.pad
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<14xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// A sharded fallback pad that is purely local to each shard (low=1, high=1
// maps [0:7) -> [1:8) on shard 0 and [7:14) -> [8:15) on shard 1 with zero
// cross-device communication) is allowed so the anchor collective is avoided.
sdy.mesh @mesh = <["x"=2]>
func.func @allow_local_sharded_fallback_pad(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s0 = stablehlo.slice %narrow [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %s1 = stablehlo.slice %wide [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @allow_local_sharded_fallback_pad
// CHECK: %[[PAD:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0]
// CHECK: %[[ADD:.+]] = stablehlo.add %[[PAD]], %arg2
// CHECK: %[[SLICE:.+]] = stablehlo.slice %[[ADD]] [1:15]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SLICE]]
// CHECK: return %[[D]]

// -----

// Shifting a full-extent elementwise expression whose inputs would themselves
// require fallback rotates rotates the computed result directly instead of
// duplicating the expression and rotating each input separately.
sdy.mesh @mesh = <["x"=2]>
func.func @rotate_computed_expr_instead_of_cloning_inputs(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %prod = stablehlo.multiply %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
  %sl = stablehlo.slice %prod [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %prod [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @rotate_computed_expr_instead_of_cloning_inputs
// CHECK: %[[PROD:.+]] = stablehlo.multiply %arg1, %arg2
// CHECK-NOT: stablehlo.multiply
// CHECK-DAG: %[[RL:.+]] = "enzymexla.rotate"(%[[PROD]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-DAG: %[[RR:.+]] = "enzymexla.rotate"(%[[PROD]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[SUM:.+]] = stablehlo.add %[[RL]], %[[RR]]
// CHECK: stablehlo.dynamic_update_slice %arg0

// -----

// 2D widening chains external uses to the final 2D-widened value and erases
// dead 1D intermediate ops instead of keeping half-widened tensors alive.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @two_dim_erases_1d_intermediate(
    %dst: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %src: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<16x16xf32>, tensor<14x14xf32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s = stablehlo.slice %src [1:15, 1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>) -> tensor<14x14xf32>
  %sq = stablehlo.multiply %s, %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<14x14xf32>
  %neg = stablehlo.negate %sq {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<14x14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %neg, %c1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>, tensor<14x14xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d, %sq : tensor<16x16xf32>, tensor<14x14xf32>
}

// CHECK-LABEL: func.func @two_dim_erases_1d_intermediate
// CHECK-NOT: tensor<16x14xf32>
// CHECK: %[[SQ:.+]] = stablehlo.multiply %arg1, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<16x16xf32>
// CHECK-DAG: %[[EXT:.+]] = stablehlo.slice %[[SQ]] [1:15, 1:15]
// CHECK-DAG: %[[NEG:.+]] = stablehlo.negate %[[SQ]]
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15, 1:15]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]
// CHECK: return %[[D]], %[[EXT]]
