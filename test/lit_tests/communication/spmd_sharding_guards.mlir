// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{rotate_spmd=1 multirotate_custom_call=1 wrap_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Dynamic-shaped and out-of-bounds ops must fail pattern matching cleanly
// instead of asserting or emitting invalid stablehlo.slice IR.
sdy.mesh @mesh = <["y"=2]>
func.func @dynamic_and_oob_guards(
    %dyn: tensor<?xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
    %dyn_unsh: tensor<?xf32>,
    %stat: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>) {
  %r_dyn = "enzymexla.rotate"(%dyn) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_dyn_unsh = "enzymexla.rotate"(%dyn_unsh) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %mr_dyn:3 = "enzymexla.multi_rotate"(%dyn) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>)
  %w_dyn = "enzymexla.wrap"(%dyn) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_oob_dim = "enzymexla.rotate"(%stat) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r_oob_amt = "enzymexla.rotate"(%stat) <{amount = 20 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  return %r_dyn, %r_dyn_unsh, %mr_dyn#0, %w_dyn, %r_oob_dim, %r_oob_amt : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @dynamic_and_oob_guards
// CHECK-NOT: _SPMDInternalOp_
// CHECK-NOT: stablehlo.slice
// CHECK: "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 1 : i32, dimension = 2 : i32}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 20 : i32, dimension = 0 : i32}>
