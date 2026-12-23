// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Shifted reads of a full-extent elementwise expression whose inputs are slices
// that would each need fallback rotates instead rotate the expression directly.
sdy.mesh @mesh = <["x"=2]>
func.func @rotate_computed_expr_instead_of_cloning_inputs(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %sa = stablehlo.slice %a [0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %sb = stablehlo.slice %b [0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %prod = stablehlo.multiply %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
  %sl = stablehlo.slice %prod [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %prod [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @rotate_computed_expr_instead_of_cloning_inputs
// CHECK: %[[PROD:.+]] = stablehlo.multiply %{{.+}}, %{{.+}}
// CHECK-NOT: stablehlo.multiply
// CHECK-DAG: %[[RL:.+]] = "enzymexla.rotate"(%[[PROD]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-DAG: %[[RR:.+]] = "enzymexla.rotate"(%[[PROD]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[SUM:.+]] = stablehlo.add %[[RL]], %[[RR]]
// CHECK: stablehlo.dynamic_update_slice %arg0

// -----

// A concatenate along another dimension is recomputed on the shifted windows
// like an elementwise op. Its operands here are slices that move their own
// windows, so nothing is rotated.
sdy.mesh @mesh = <["x"=2]>
func.func @recompute_shifted_concat_along_other_dim(
    %dst: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %a: tensor<18x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %b: tensor<18x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %p = stablehlo.slice %a [1:17, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<18x2xf32>) -> tensor<16x2xf32>
  %q = stablehlo.slice %b [1:17, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<18x2xf32>) -> tensor<16x2xf32>
  %v = stablehlo.concatenate %p, %q, dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x2xf32>, tensor<16x2xf32>) -> tensor<16x4xf32>
  %sl = stablehlo.slice %v [0:14, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<14x4xf32>
  %sr = stablehlo.slice %v [2:16, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<14x4xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<14x4xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i32>, tensor<i32>) -> tensor<16x4xf32>
  return %d : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @recompute_shifted_concat_along_other_dim
// CHECK-NOT: enzymexla.rotate
// CHECK-DAG: %[[AL:.+]] = stablehlo.slice %arg1 [0:16, 0:2]
// CHECK-DAG: %[[AR:.+]] = stablehlo.slice %arg1 [2:18, 0:2]
// CHECK-DAG: %[[BL:.+]] = stablehlo.slice %arg2 [0:16, 0:2]
// CHECK-DAG: %[[BR:.+]] = stablehlo.slice %arg2 [2:18, 0:2]
// CHECK-DAG: %[[CL:.+]] = stablehlo.concatenate %[[AL]], %[[BL]], dim = 1
// CHECK-DAG: %[[CR:.+]] = stablehlo.concatenate %[[AR]], %[[BR]], dim = 1
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[SUM:.+]] = stablehlo.add %[[CL]], %[[CR]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[SUM]] [1:15, 0:4]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// Shifting along dim 0 commutes through a cross-dimension enzymexla.multi_rotate
// (dim 1) and reuses an existing result of the upstream dim-0 multi_rotate
// without emitting a new rotate along dim 0.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @recompute_shifted_cross_dim_enzymexla_multirotate(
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

// CHECK-LABEL: func.func @recompute_shifted_cross_dim_enzymexla_multirotate
// CHECK: %[[MR0:.+]]:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[MR1:.+]]:3 = "enzymexla.multi_rotate"(%[[MR0]]#1) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MR1]]#0
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15, 0:16]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// Same for lowered _SPMDInternalOp_MultiRotate custom calls: shifting along
// dim 0 commutes through dim-1 _SPMDInternalOp_MultiRotate to reuse dim-0 #1.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @recompute_shifted_cross_dim_spmd_multirotate(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %b: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr0:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %mr1:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%mr0#0) {backend_config = "dimension=1,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %s = stablehlo.slice %mr1#0 [0:14, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<14x16xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>, tensor<14x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @recompute_shifted_cross_dim_spmd_multirotate
// CHECK: %[[MR0:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[MR1:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[MR0]]#1)
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MR1]]#0
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15, 0:16]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// When a speculative shifted recompute through a cross-dimension multi-rotate
// fails on a sibling operand, Checkpoint rollback clears the speculative
// aliases so a subsequent read of another result does not reuse an erased op.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @rollback_shifted_cross_dim_aliases(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %b: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %c: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr0:3 = "enzymexla.multi_rotate"(%a) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %mr1:3 = "enzymexla.multi_rotate"(%mr0#0) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  // %b is a block argument (cannot shift without fallback), so shifting %sum
  // creates a speculative widened %mr1 (recording %mr1#2 in aliases) and then
  // rolls back when %b fails; the second slice reads %mr1#2 directly.
  %sum = stablehlo.add %mr1#0, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<16x16xf32>
  %s0 = stablehlo.slice %sum [0:14, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %s1 = stablehlo.slice %mr1#2 [0:14, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<14x16xf32>
  %d = stablehlo.dynamic_update_slice %c, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>, tensor<14x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @rollback_shifted_cross_dim_aliases
// CHECK: %[[MR0:.+]]:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: %[[MR1:.+]]:3 = "enzymexla.multi_rotate"(%[[MR0]]#0) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: %[[MR1S:.+]]:3 = "enzymexla.multi_rotate"(%[[MR0]]#1) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: %[[SUM:.+]] = stablehlo.add %[[MR1]]#0, %arg1
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%[[SUM]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK: %[[U:.+]] = stablehlo.add %[[ROT]], %[[MR1S]]#2
// CHECK: %[[W:.+]] = stablehlo.slice %[[U]] [1:15, 0:16]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg2, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// Shifting rows changes the MultiSlice input but not its column windows.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @recompute_shifted_cross_dim_spmd_multislice(
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %b: tensor<16x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x14xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %mr0:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>)
  %ms:3 = stablehlo.custom_call @_SPMDInternalOp_MultiSlice(%mr0#0) {backend_config = "dimension=1,amount=2,start_indices=[0, 0],limit_indices=[16, 14],strides=[1, 1],bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>, <@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> (tensor<16x14xf32>, tensor<16x14xf32>, tensor<16x14xf32>)
  %s = stablehlo.slice %ms#2 [0:14, 0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x14xf32>) -> tensor<14x14xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<14x14xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x14xf32>, tensor<14x14xf32>, tensor<i32>, tensor<i32>) -> tensor<16x14xf32>
  return %d : tensor<16x14xf32>
}

// CHECK-LABEL: func.func @recompute_shifted_cross_dim_spmd_multislice
// CHECK: %[[MR0:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[MS:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiSlice(%[[MR0]]#1)
// CHECK-SAME: limit_indices=[16, 14]
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[MS]]#2
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [1:15, 0:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]
