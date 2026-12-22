// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// The window [1, 17) that the slice of %narrow widens to starts inside %narrow
// and ends past it. Padding %narrow to read it would give a tensor of extent 17
// (rows [0, 17)) next to the ones of extent 16, so the update is left alone.
sdy.mesh @mesh = <["x"=4]>
func.func @no_pad_to_hull(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s0 = stablehlo.slice %narrow [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s1 = stablehlo.slice %wide [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_pad_to_hull
// CHECK-NOT: stablehlo.pad
// CHECK-NOT: tensor<17xf32>
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<13xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// The window [-1, 15) contains %narrow: it is padded up to the window, a
// tensor of the extent of the others, and the update is computed at that
// extent. One pad then moves data where two slices and the update did.
sdy.mesh @mesh = <["x"=4]>
func.func @pad_to_window(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %s0 = stablehlo.slice %narrow [1:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %s1 = stablehlo.slice %wide [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<12xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_to_window
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[P]], %arg2
// CHECK: %[[S:.+]] = stablehlo.slice %[[ADD]] [2:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK: return %[[D]]
