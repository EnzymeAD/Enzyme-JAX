// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 rotate_spmd=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// `%b` takes the sharding at a slice of `%r`, which is not sharded along
// dim 0, and is the operand of a DUS. Its wide version is `%r` itself:
// `sdy.reshard` gives the widened DUS an operand matching the DUS's sharding
// and survives subsequent `enzyme-hlo-opt` passes.
sdy.mesh @mesh = <["x"=2]>
func.func @reshard_dus_operand(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %r: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %b = stablehlo.slice %r [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.slice %a [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %i = stablehlo.dynamic_update_slice %b, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %i, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @reshard_dus_operand
// CHECK: %[[U:.+]] = stablehlo.slice %arg2 [2:15]
// CHECK-NEXT: %[[B:.+]] = sdy.reshard %arg1 <@mesh, [{"x"}]> : tensor<16xf32>
// CHECK-NEXT: %[[I:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[U]], %{{.+}}
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[I]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// 2D widening of a DUS whose operand needed `sdy.reshard` along dim 0: the
// second dimension widens through `sdy.reshard` cleanly.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @reshard_dus_operand_2d(
    %dst: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %r: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<16x16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %b = stablehlo.slice %r [1:15, 1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>) -> tensor<14x14xf32>
  %u = stablehlo.slice %a [2:14, 2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>) -> tensor<12x12xf32>
  %i = stablehlo.dynamic_update_slice %b, %u, %c1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<14x14xf32>, tensor<12x12xf32>, tensor<i32>, tensor<i32>) -> tensor<14x14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %i, %c1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>, tensor<14x14xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @reshard_dus_operand_2d
// CHECK: %[[U:.+]] = stablehlo.slice %arg2 [2:14, 2:14]
// CHECK-NEXT: %[[B:.+]] = sdy.reshard %arg1 <@mesh, [{"x"}, {"y"}]> : tensor<16x16xf32>
// CHECK-NEXT: %[[I:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[U]], %{{.+}}, %{{.+}}
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[I]] [1:15, 1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]
