// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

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
