// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_sink_slices_max_extra_percent=300 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Widening a slice of an existing enzymexla.rotate along the same dimension
// composes with (or cancels) the underlying rotate instead of stacking nested
// rotate(rotate(x, ...), ...) chains.
sdy.mesh @mesh = <["x"=2]>
func.func @compose_nested_rotates(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %rot = "enzymexla.rotate"(%a) <{amount = 15 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s1 = stablehlo.slice %rot [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %s2 = stablehlo.slice %rot [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u1 = stablehlo.negate %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %u2 = stablehlo.negate %s2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d1 = stablehlo.dynamic_update_slice %b, %u1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  %d2 = stablehlo.dynamic_update_slice %b, %u2, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d1, %d2 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @compose_nested_rotates
// CHECK-NOT: "enzymexla.rotate"(%{{[^a]}}
// CHECK-DAG: %[[NEG_A:.+]] = stablehlo.negate %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK-DAG: %[[R1:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[NEG_R1:.+]] = stablehlo.negate %[[R1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W1:.+]] = stablehlo.slice %[[NEG_A]] [0:13]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W1]]
// CHECK: %[[W2:.+]] = stablehlo.slice %[[NEG_R1]] [0:13]
// CHECK: %[[D2:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W2]]
// CHECK-NEXT: return %[[D1]], %[[D2]]

// -----

// The composed rotation is a rotation of the underlying operand, so an
// equivalent rotation that already exists is reused. Stacking a second rotation
// on %rot and leaving RotateOp::fold to compose the pair would instead leave a
// duplicate of %r1.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_existing_rotate(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %r1 = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %rot = "enzymexla.rotate"(%a) <{amount = 15 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %rot [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %r1 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_existing_rotate
// CHECK: %[[R1:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[R1]]
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [0:13]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]], %[[R1]]

// -----

// The update reads rows 2 to 6 of %rot, which are rows 3 to 7 of %a, and writes
// them at offset 3: the shift exactly undoes the rotation. The read stays
// within the first shard, so a new rotation would not be allowed (it would move
// data where the original read moved none), but none is needed: the update is
// recomputed on %a itself and the rotation goes away. The window covers 5 of
// the 16 rows, hence the raised dus_sink_slices_max_extra_percent.
sdy.mesh @mesh = <["x"=2]>
func.func @cancel_rotate_without_moving_data(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %rot = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %rot [2:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<5xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<5xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<5xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @cancel_rotate_without_moving_data
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[NEG:.+]] = stablehlo.negate %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [3:8]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// A rotation along another dimension commutes with the widening: it becomes
// the same rotation of the widened operand. It is widened once; the other
// window read here is a shift of it, not a second rotation of another operand.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @widen_rotate_along_other_dimension(%a: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %b: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<16x8xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %n = stablehlo.slice %a [1:16, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x8xf32>) -> tensor<15x8xf32>
  %r = "enzymexla.rotate"(%n) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<15x8xf32>) -> tensor<15x8xf32>
  %s0 = stablehlo.slice %r [0:14, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<15x8xf32>) -> tensor<14x8xf32>
  %s1 = stablehlo.slice %r [1:15, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<15x8xf32>) -> tensor<14x8xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<14x8xf32>
  %d = stablehlo.dynamic_update_slice %b, %u, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x8xf32>, tensor<14x8xf32>, tensor<i32>, tensor<i32>) -> tensor<16x8xf32>
  return %d : tensor<16x8xf32>
}

// CHECK-LABEL: func.func @widen_rotate_along_other_dimension
// CHECK-NOT: stablehlo.pad
// CHECK: %[[R:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x8xf32>) -> tensor<16x8xf32>
// CHECK-NEXT: %[[S:.+]] = "enzymexla.rotate"(%[[R]]) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x8xf32>) -> tensor<16x8xf32>
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[R]], %[[S]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<16x8xf32>
// CHECK-NEXT: %[[W:.+]] = stablehlo.slice %[[ADD]] [1:15, 0:8]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %[[W]]
// CHECK-NEXT: return %[[D]]
