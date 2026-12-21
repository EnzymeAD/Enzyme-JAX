// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{periodic_concat=1 rotate_comm=1 rotate_spmd=1 wrap_comm=1 wrap_to_rotate=1 wrap_custom_call=1 extend_comm=1 concat_two_operands_comm=1 dus_to_pad_manual_comp_comm=1 multirotate_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0})" %s | FileCheck %s

// A single-device sharding has no dimension shardings, so no dimension is
// sharded and there is no communication to optimize.
sdy.mesh @single = <[], device_ids=[0]>
func.func @single_device_sharding(
    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@single, []>},
    %arg1: tensor<2xf32> {sdy.sharding = #sdy.sharding<@single, []>},
    %arg2: tensor<0xf32> {sdy.sharding = #sdy.sharding<@single, []>})
    -> (tensor<16xf32>, tensor<16xf32>, tensor<18xf32>, tensor<17xf32>, tensor<14xf32>, tensor<18xf32>, tensor<20xf32>, tensor<16xf32>, tensor<16xf32>) {
  %pad_val = stablehlo.constant dense<0.0> : tensor<f32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %r = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %mr:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>, <@single, []>, <@single, []>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %w = "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<16xf32>) -> tensor<18xf32>
  %mp:2 = "enzymexla.multi_pad"(%arg0, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>, <@single, []>]>} : (tensor<16xf32>, tensor<f32>) -> (tensor<17xf32>, tensor<17xf32>)
  %ms:2 = "enzymexla.multi_slice"(%arg0) <{amount = 1 : i32, dimension = 0 : i32, limit_indices = array<i64: 14>, start_indices = array<i64: 0>, strides = array<i64: 1>}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>, <@single, []>]>} : (tensor<16xf32>) -> (tensor<14xf32>, tensor<14xf32>)
  %e = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<16xf32>) -> tensor<18xf32>
  %cat3 = stablehlo.concatenate %arg1, %arg0, %arg1, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<2xf32>, tensor<16xf32>, tensor<2xf32>) -> tensor<20xf32>
  %cat2 = stablehlo.concatenate %arg0, %arg2, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<16xf32>, tensor<0xf32>) -> tensor<16xf32>
  %dus = stablehlo.dynamic_update_slice %arg0, %arg1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@single, []>]>} : (tensor<16xf32>, tensor<2xf32>, tensor<i32>) -> tensor<16xf32>
  return %r, %mr#0, %w, %mp#0, %ms#0, %e, %cat3, %cat2, %dus : tensor<16xf32>, tensor<16xf32>, tensor<18xf32>, tensor<17xf32>, tensor<14xf32>, tensor<18xf32>, tensor<20xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @single_device_sharding
// CHECK-SAME: (%[[A:.+]]: tensor<16xf32>{{.+}}, %[[B:.+]]: tensor<2xf32>{{.+}}, %[[C:.+]]: tensor<0xf32>
// CHECK-NEXT: stablehlo.constant
// CHECK-NEXT: %[[ONE:.+]] = stablehlo.constant
// CHECK-NEXT: "enzymexla.rotate"(%[[A]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: "enzymexla.rotate"(%[[A]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: "enzymexla.wrap"(%[[A]])
// CHECK-NEXT: "enzymexla.multi_pad"(%[[A]],
// CHECK-NEXT: "enzymexla.multi_slice"(%[[A]])
// CHECK-NEXT: "enzymexla.extend"(%[[A]])
// CHECK-NEXT: stablehlo.concatenate %[[B]], %[[A]], %[[B]], dim = 0
// CHECK-NEXT: stablehlo.concatenate %[[A]], %[[C]], dim = 0
// CHECK-NEXT: stablehlo.dynamic_update_slice %[[A]], %[[B]], %[[ONE]]
// CHECK-NEXT: return
