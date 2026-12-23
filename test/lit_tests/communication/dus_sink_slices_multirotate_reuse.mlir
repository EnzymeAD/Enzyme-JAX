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

// Same reuse for an unlowered enzymexla.multi_rotate op.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_enzymexla_multirotate_result(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr:3 = "enzymexla.multi_rotate"(%a) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %s = stablehlo.slice %mr#0 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_enzymexla_multirotate_result
// CHECK: %[[MR:.+]]:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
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

// Widening a narrow enzymexla.multi_rotate along another dimension widens its
// operand and reuses the sibling results from the single widened multi_rotate.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @widen_cross_dim_enzymexla_multirotate(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %b: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s = stablehlo.slice %a [1:15, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %mr:3 = "enzymexla.multi_rotate"(%s) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<14x16xf32>) -> (tensor<14x16xf32>, tensor<14x16xf32>, tensor<14x16xf32>)
  %u = stablehlo.add %mr#0, %mr#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<14x16xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>, tensor<14x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @widen_cross_dim_enzymexla_multirotate
// CHECK: %[[MR:.+]]:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK-NOT: enzymexla.multi_rotate
// CHECK: %[[ADD:.+]] = stablehlo.add %[[MR]]#0, %[[MR]]#2
// CHECK: %[[W:.+]] = stablehlo.slice %[[ADD]] [1:15, 0:16]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// Shifting -7 by -1 reaches -8, the only available half turn.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_right_half_turn(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr:9 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=0,right_amount=8,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %s = stablehlo.slice %mr#7 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_right_half_turn
// CHECK: %[[MR:.+]]:9 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MR]]#8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]
