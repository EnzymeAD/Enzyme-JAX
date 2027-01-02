// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=slice_rotate},transform-interpreter,enzyme-hlo-remove-transform,optimize-communication{rotate_spmd=1 multirotate_custom_call=1 wrap_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// SliceRotate must preserve sdy.sharding on both the hoisted RotateOp and the
// resulting SliceOps so downstream RotateSpmdOptimize lowers the hoisted rotate
// cleanly without leaving unsharded ops that crash XLA SPMD halo exchange.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @slice_rotate_preserves_sharding(%arg0: tensor<8x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> (tensor<2x16x32xf32>, tensor<3x16x32xf32>) {
  %s0 = stablehlo.slice %arg0 [0:2, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<2x16x32xf32>
  %s1 = stablehlo.slice %arg0 [3:6, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<3x16x32xf32>
  %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<3x16x32xf32>) -> tensor<3x16x32xf32>
  return %r0, %r1 : tensor<2x16x32xf32>, tensor<3x16x32xf32>
}

// CHECK-LABEL: func.func @slice_rotate_preserves_sharding
// CHECK: %[[PRE:.+]] = stablehlo.slice %arg0 [0:6, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<6x16x32xf32>
// CHECK: %[[MR:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[PRE]]) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [0:2, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [3:6, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}

// -----

// The same inside a stablehlo.while body: the loop-carried block argument has
// the sharding of the matching result of the loop.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @slice_rotate_while_block_arg(%arg0: tensor<8x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> tensor<8x16x32xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %res:2 = stablehlo.while(%iter0 = %c0, %iter1 = %arg0) : tensor<i32>, tensor<8x16x32xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>, <@mesh, [{}, {"y"}, {"x"}]>]>}
    cond {
      %cond = stablehlo.compare LT, %iter0, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next0 = stablehlo.add %iter0, %c1 : tensor<i32>
      %s0 = stablehlo.slice %iter1 [0:4, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<4x16x32xf32>
      %s1 = stablehlo.slice %iter1 [4:8, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<4x16x32xf32>
      %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x16x32xf32>
      %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x16x32xf32>
      %next1 = stablehlo.concatenate %r0, %r1, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>, tensor<4x16x32xf32>) -> tensor<8x16x32xf32>
      stablehlo.return %next0, %next1 : tensor<i32>, tensor<8x16x32xf32>
    }
  return %res#1 : tensor<8x16x32xf32>
}

// CHECK-LABEL: func.func @slice_rotate_while_block_arg
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[IT:.+]] = %arg0)
// CHECK: do {
// CHECK: %[[MR:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[IT]]) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [0:4, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [4:8, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
