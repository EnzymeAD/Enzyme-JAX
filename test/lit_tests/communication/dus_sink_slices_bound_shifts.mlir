// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A multi-level narrow DUS stencil where each level is sliced at two shifted
// offsets: each DUS widens once and the second shifted read reuses the widened
// DUS via rotate instead of cloning shifted DUS copies.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_widened_dus_via_rotate(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %c: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u0n = stablehlo.negate %u0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b0 = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d0 = stablehlo.dynamic_update_slice %b0, %u0n, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s0l = stablehlo.slice %d0 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s0r = stablehlo.slice %d0 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u1 = stablehlo.add %s0l, %s0r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b1 = stablehlo.slice %c [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %b1, %u1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s1l = stablehlo.slice %d1 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s1r = stablehlo.slice %d1 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u2 = stablehlo.multiply %s1l, %s1r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d2 = stablehlo.dynamic_update_slice %c, %u2, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d2 : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_widened_dus_via_rotate
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg1, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[D0]], %[[R0]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R1:.+]] = "enzymexla.rotate"(%[[D1]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[D1]], %[[R1]]
// CHECK: %[[D2:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: return %[[D2]]

// -----

// Shifted reads of a full-extent DUS whose base is a slice do not shift-clone
// the DUS; they rotate the existing DUS result directly.
sdy.mesh @mesh = <["x"=2]>
func.func @no_shift_clone_full_dus(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %b0 = stablehlo.slice %b [0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %d0 = stablehlo.dynamic_update_slice %b0, %u0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  %sl = stablehlo.slice %d0 [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %d0 [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %a, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_shift_clone_full_dus
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %{{.+}}, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-DAG: %[[RL:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-DAG: %[[RR:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[SUM:.+]] = stablehlo.add %[[RL]], %[[RR]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg0, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: return %[[D1]]

// -----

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

// A chain exceeding kMaxShiftRecomputeOps (16) even when its slices fit inside
// a wider source rolls back the speculative shift and rotates the chain once
// per shift instead of cloning all ops.
sdy.mesh @mesh = <["x"=2]>
func.func @shift_budget_rotates_long_chain(
    %dst: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %big: tensor<36xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<32xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s0 = stablehlo.slice %big [2:34] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<36xf32>) -> tensor<32xf32>
  %e0 = stablehlo.negate %s0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e1 = stablehlo.abs %e0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e2 = stablehlo.negate %e1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e3 = stablehlo.abs %e2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e4 = stablehlo.negate %e3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e5 = stablehlo.abs %e4 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e6 = stablehlo.negate %e5 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e7 = stablehlo.abs %e6 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e8 = stablehlo.negate %e7 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e9 = stablehlo.abs %e8 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e10 = stablehlo.negate %e9 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e11 = stablehlo.abs %e10 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e12 = stablehlo.negate %e11 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e13 = stablehlo.abs %e12 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e14 = stablehlo.negate %e13 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e15 = stablehlo.abs %e14 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %e16 = stablehlo.negate %e15 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<32xf32>
  %sl = stablehlo.slice %e16 [0:30] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<32xf32>) -> tensor<30xf32>
  %sr = stablehlo.slice %e16 [2:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<32xf32>) -> tensor<30xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<30xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<32xf32>, tensor<30xf32>, tensor<i32>) -> tensor<32xf32>
  return %d : tensor<32xf32>
}

// CHECK-LABEL: func.func @shift_budget_rotates_long_chain
// CHECK: stablehlo.slice %arg1 [2:34]
// CHECK-NOT: stablehlo.slice %arg1
// CHECK-DAG: "enzymexla.rotate"(%{{.+}}) <{amount = 31 : i32, dimension = 0 : i32}>
// CHECK-DAG: "enzymexla.rotate"(%{{.+}}) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: stablehlo.dynamic_update_slice %arg0

// -----

// Shifted reads of a full-extent pad rotate the pad instead of cloning it with
// negative edge padding.
sdy.mesh @mesh = <["x"=2]>
func.func @no_shift_clone_pad(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %a, %z, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
  %sl = stablehlo.slice %p [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %p [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_shift_clone_pad
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0]
// CHECK-NOT: stablehlo.pad
// CHECK-DAG: "enzymexla.rotate"(%[[P]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-DAG: "enzymexla.rotate"(%[[P]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: stablehlo.dynamic_update_slice %arg0
