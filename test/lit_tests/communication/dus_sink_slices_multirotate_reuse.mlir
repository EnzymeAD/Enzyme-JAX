// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Widening a slice of an _SPMDInternalOp_MultiRotate result whose shifted
// offset lands within the call's existing [right_amount, left_amount] range
// reuses that result directly instead of emitting another rotate.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_multirotate_result(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %s = stablehlo.slice %mr#0 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_multirotate_result
// CHECK: %[[MR:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MR]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// When a fallback rotate on a same-dimension _SPMDInternalOp_MultiRotate result
// lands outside its [right_amount, left_amount] range, unwrap onto the base
// operand and combine the shift amount instead of chaining a second rotate.
sdy.mesh @mesh = <["x"=2]>
func.func @unwrap_multirotate_fallback_rotate(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  %s = stablehlo.slice %mr#0 [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @unwrap_multirotate_fallback_rotate
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 2 : i32, dimension = 0 : i32}>
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[ROT]]
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// Shifting along dim 0 commutes through a cross-dimension enzymexla.multi_rotate
// (dim 1) and reuses an existing result of the upstream dim-0 multi_rotate
// without emitting a new rotate along dim 0.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @commute_cross_dim_enzymexla_multirotate(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %b: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr0:3 = "enzymexla.multi_rotate"(%a) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %mr1:3 = "enzymexla.multi_rotate"(%mr0#0) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %s = stablehlo.slice %mr1#0 [0:14, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<14x16xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>, tensor<14x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @commute_cross_dim_enzymexla_multirotate
// CHECK: %[[MR0:.+]]:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[MR1:.+]]:3 = "enzymexla.multi_rotate"(%[[MR0]]#1) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MR1]]#0
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15, 0:16]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]
