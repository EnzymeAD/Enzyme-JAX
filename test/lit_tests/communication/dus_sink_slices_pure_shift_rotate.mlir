// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// When widening a pure shift of an elementwise expression whose operand already
// has a dominating rotation by the requested shift, reuse that rotation instead
// of rotating the elementwise result.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_existing_dominating_rotation(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %mr:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %mul = stablehlo.multiply %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
  %s = stablehlo.slice %mul [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %s, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %mr#0 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_existing_dominating_rotation
// CHECK: %[[MR:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[M:.+]] = stablehlo.multiply %[[MR]]#0, %[[MR]]#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[SL:.+]] = stablehlo.slice %[[M]] [0:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[SL]]
// CHECK: return %[[D]], %[[MR]]#0

// -----

// Extending an existing same-direction MultiRotate on `%a` (left=1 -> left=2)
// composes directly onto `%a` instead of rotating the downstream select, and
// incremental halo cost accounting recognizes that it adds 0 collectives.
sdy.mesh @mesh = <["x"=2]>
func.func @compose_same_dir_multirotate_extend(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c14 = stablehlo.constant dense<14> : tensor<16xi32>
  %zero = stablehlo.constant dense<0.0> : tensor<16xf32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %mask = stablehlo.compare LT, %iota, %c14, SIGNED {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<16xi32>) -> tensor<16xi1>
  %mr:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %sel = stablehlo.select %mask, %mr#0, %zero {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi1>, tensor<16xf32>
  %s = stablehlo.slice %sel [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %s, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %mr#0 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @compose_same_dir_multirotate_extend
// CHECK: %[[MR:.+]]:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 2 : i32, dimension = 0 : i32}>
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[ROT]], %{{.+}} : tensor<16xi1>, tensor<16xf32>
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SEL]] [0:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[SL]]
// CHECK: return %[[D]], %[[MR]]#0

// -----

// Same-direction composition also applies to an unlowered enzymexla.rotate.
sdy.mesh @mesh = <["x"=2]>
func.func @compose_same_dir_rotate_op(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c14 = stablehlo.constant dense<14> : tensor<16xi32>
  %zero = stablehlo.constant dense<0.0> : tensor<16xf32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %mask = stablehlo.compare LT, %iota, %c14, SIGNED {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<16xi32>) -> tensor<16xi1>
  %r = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %sel = stablehlo.select %mask, %r, %zero {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi1>, tensor<16xf32>
  %s = stablehlo.slice %sel [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %s, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %r : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @compose_same_dir_rotate_op
// CHECK: %[[R1:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[R2:.+]] = "enzymexla.rotate"(%arg0) <{amount = 2 : i32, dimension = 0 : i32}>
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[R2]], %{{.+}} : tensor<16xi1>, tensor<16xf32>
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SEL]] [0:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[SL]]
// CHECK: return %[[D]], %[[R1]]

// -----

// Do not compose into an opposite-direction rotation of `%a` when the existing
// MultiRotate only rotates left (`right_amount=0`).
sdy.mesh @mesh = <["x"=2]>
func.func @no_compose_opposite_direction(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<16xi32>
  %zero = stablehlo.constant dense<0.0> : tensor<16xf32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %mask = stablehlo.compare GE, %iota, %c2, SIGNED {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<16xi32>) -> tensor<16xi1>
  %mr:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  %sel = stablehlo.select %mask, %mr#1, %zero {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi1>, tensor<16xf32>
  %s = stablehlo.slice %sel [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %s, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %mr#0 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @no_compose_opposite_direction
// CHECK-NOT: "enzymexla.rotate"(%arg0) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK: return

// -----

// A rotation defined AFTER the widened op does not dominate it and must not be
// reused there.
sdy.mesh @mesh = <["x"=2]>
func.func @no_reuse_non_dominating_rotation(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %mul = stablehlo.multiply %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
  %s = stablehlo.slice %mul [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %b, %s, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  %late = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  return %d, %late : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @no_reuse_non_dominating_rotation
// CHECK: %[[M:.+]] = stablehlo.multiply %arg0, %arg0
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1
// CHECK: %[[LATE:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: return %[[D]], %[[LATE]]
