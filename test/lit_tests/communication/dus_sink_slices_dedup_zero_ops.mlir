// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Zero-operand ops (`iota` and `sdy.constant`) are deduplicated across anchors
// in the same block so downstream ops share identical operands.
sdy.mesh @mesh = <["x"=2]>
func.func @dedup_zero_ops_across_anchors(
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xi32>, tensor<16xi32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %i0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xi32>
  %i1 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xi32>
  %k0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<13xi32>
  %k1 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<12xi32>
  %u0 = stablehlo.multiply %i0, %k0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xi32>
  %u1 = stablehlo.multiply %i1, %k1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xi32>
  %d0 = stablehlo.dynamic_update_slice %a, %u0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<13xi32>, tensor<i32>) -> tensor<16xi32>
  %d1 = stablehlo.dynamic_update_slice %b, %u1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<12xi32>, tensor<i32>) -> tensor<16xi32>
  return %d0, %d1 : tensor<16xi32>, tensor<16xi32>
}

// CHECK-LABEL: func.func @dedup_zero_ops_across_anchors
// CHECK-COUNT-1: %[[IOTA:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
// CHECK-NOT: stablehlo.iota
// CHECK: %[[FIVE:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<16xi32>
// CHECK-NOT: sdy.constant
// CHECK: stablehlo.multiply %{{.+}}, %[[FIVE]]
// CHECK: stablehlo.multiply %{{.+}}, %[[FIVE]]
// CHECK: return

// -----

// PadSinkSlicesComm deduplicates its mask iota and fill constants across two
// pads in the same block (even when visited bottom-up).
sdy.mesh @mesh = <["x"=2]>
func.func @dedup_pad_mask_zero_ops(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %pa = stablehlo.pad %sa, %zero, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
  %pb = stablehlo.pad %sb, %zero, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
  return %pa, %pb : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @dedup_pad_mask_zero_ops
// CHECK-COUNT-1: stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
// CHECK-NOT: stablehlo.iota
// CHECK: return
