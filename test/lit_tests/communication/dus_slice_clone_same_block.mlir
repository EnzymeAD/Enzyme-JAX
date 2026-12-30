// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A slice in an outer block used by both another op in the same block and a DUS
// inside a nested while region: the slice cloning step must only clone into
// nested blocks and must not hoist a clone to the top of its own block above
// its operand definition.
sdy.mesh @mesh = <["y"=2]>
func.func @slice_used_in_same_block_and_while(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> (tensor<16xf32>, tensor<8xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %neg = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
  %s = stablehlo.slice %neg [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<8xf32>
  %same_blk = stablehlo.add %s, %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<8xf32>
  %res:2 = stablehlo.while(%iter0 = %c0, %iter1 = %a) : tensor<i32>, tensor<16xf32>
    cond {
      %cond = stablehlo.compare LT, %iter0, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next0 = stablehlo.add %iter0, %c1 : tensor<i32>
      %next1 = stablehlo.dynamic_update_slice %iter1, %s, %c0 : (tensor<16xf32>, tensor<8xf32>, tensor<i32>) -> tensor<16xf32>
      stablehlo.return %next0, %next1 : tensor<i32>, tensor<16xf32>
    }
  return %res#1, %same_blk : tensor<16xf32>, tensor<8xf32>
}

// CHECK-LABEL: func.func @slice_used_in_same_block_and_while
// CHECK: %[[NEG:.+]] = stablehlo.negate %arg0
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[NEG]] [0:8]
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[S]], %[[S]]
// CHECK: stablehlo.while
// CHECK: do {
// CHECK-NEXT: %[[CLONE:.+]] = stablehlo.slice %[[NEG]] [0:8]
// CHECK: stablehlo.dynamic_update_slice %{{.+}}, %[[CLONE]]
// CHECK: return %{{.+}}, %[[ADD]]
