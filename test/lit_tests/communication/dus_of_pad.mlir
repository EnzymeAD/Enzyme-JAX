// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_of_pad_comm=1 dus_sink_slices_comm=0 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Narrow sharded DUS whose update is padded along an unsharded dimension:
// splits into a splat fill DUS followed by a DUS of the unpadded slice.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @dus_of_unsharded_pad(
    %dst: tensor<64x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>},
    %src: tensor<63x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> tensor<64x16x32xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %sl = stablehlo.slice %src [0:63, 1:3, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<63x16x32xf32>) -> tensor<63x2x32xf32>
  %p = stablehlo.pad %sl, %zero, low = [1, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<63x2x32xf32>, tensor<f32>) -> tensor<64x2x32xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<64x16x32xf32>, tensor<64x2x32xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<64x16x32xf32>
  return %d : tensor<64x16x32xf32>
}

// CHECK-LABEL: func.func @dus_of_unsharded_pad
// CHECK-SAME: (%[[DST:.+]]: tensor<64x16x32xf32>{{.+}}, %[[SRC:.+]]: tensor<63x16x32xf32>
// CHECK-NOT: stablehlo.pad
// CHECK-DAG: %[[FILL:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} dense<0.000000e+00> : tensor<64x2x32xf32>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SRC]] [0:63, 1:3, 0:32]
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %[[DST]], %[[FILL]], %[[C0]], %[[C0]], %[[C0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<64x16x32xf32>, tensor<64x2x32xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<64x16x32xf32>
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %[[SL]], %[[C1]], %[[C0]], %[[C0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<64x16x32xf32>, tensor<63x2x32xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<64x16x32xf32>
// CHECK: return %[[D1]]

// -----

// Clamps an out-of-bounds start against the padded update size before writing
// the unpadded operand, even when low padding is zero and high padding is
// positive. Also supports a dynamic scalar pad value via broadcast_in_dim.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_pad_clamped_high_pad_dynamic_val(
    %dst: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %src: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %pval: tensor<f32>) -> tensor<4x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c99 = stablehlo.constant dense<99> : tensor<i32>
  %sl = stablehlo.slice %src [0:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x16xf32>) -> tensor<4x1xf32>
  %p = stablehlo.pad %sl, %pval, low = [0, 0], high = [0, 2], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x1xf32>, tensor<f32>) -> tensor<4x3xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %c99 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x16xf32>, tensor<4x3xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  return %d : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @dus_of_pad_clamped_high_pad_dynamic_val
// CHECK-SAME: (%[[DST:.+]]: tensor<4x16xf32>{{.+}}, %[[SRC:.+]]: tensor<4x16xf32>{{.+}}, %[[PVAL:.+]]: tensor<f32>)
// CHECK-NOT: stablehlo.pad
// CHECK-DAG: %[[C13:.+]] = stablehlo.constant dense<13> : tensor<i32>
// CHECK-DAG: %[[C99:.+]] = stablehlo.constant dense<99> : tensor<i32>
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SRC]] [0:4, 0:1]
// CHECK: %[[BC:.+]] = stablehlo.broadcast_in_dim %[[PVAL]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<f32>) -> tensor<4x3xf32>
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %[[DST]], %[[BC]], %[[C0]], %[[C99]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %[[SL]], %[[C0]], %[[C13]]
// CHECK: return %[[D1]]

// -----

// Negative edge padding is left untouched.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_negative_pad_skipped(
    %dst: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %src: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<4x16xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.pad %src, %zero, low = [0, 1], high = [0, -3], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4x2xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x16xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  return %d : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @dus_of_negative_pad_skipped
// CHECK: stablehlo.pad
// CHECK: stablehlo.dynamic_update_slice

// -----

// Non-constant start on a padded dimension is left untouched without creating
// orphan constants for earlier padded dimensions.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_pad_dynamic_start_skipped(
    %dst: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %src: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %dyn: tensor<i32>) -> tensor<8x16xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.pad %src, %zero, low = [1, 1], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4x2xf32>, tensor<f32>) -> tensor<5x3xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %dyn {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x16xf32>, tensor<5x3xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
  return %d : tensor<8x16xf32>
}

// CHECK-LABEL: func.func @dus_of_pad_dynamic_start_skipped
// CHECK-NOT: dense<1>
// CHECK: stablehlo.pad
// CHECK: stablehlo.dynamic_update_slice

// -----

// Pads without any narrowed sharded dimension are left untouched.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_pad_full_sharded_dim_skipped(
    %dst: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %src: tensor<3x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<8x16xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.pad %src, %zero, low = [1, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<3x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x16xf32>, tensor<4x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
  return %d : tensor<8x16xf32>
}

// CHECK-LABEL: func.func @dus_of_pad_full_sharded_dim_skipped
// CHECK: stablehlo.pad
// CHECK: stablehlo.dynamic_update_slice

// -----

// Multi-use pad is left untouched.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_multi_use_pad_skipped(
    %dst: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %src: tensor<7x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>})
    -> (tensor<8x16xf32>, tensor<8x2xf32>) {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.pad %src, %zero, low = [1, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<7x2xf32>, tensor<f32>) -> tensor<8x2xf32>
  %d = stablehlo.dynamic_update_slice %dst, %p, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x16xf32>, tensor<8x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
  return %d, %p : tensor<8x16xf32>, tensor<8x2xf32>
}

// CHECK-LABEL: func.func @dus_of_multi_use_pad_skipped
// CHECK: stablehlo.pad
// CHECK: stablehlo.dynamic_update_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
