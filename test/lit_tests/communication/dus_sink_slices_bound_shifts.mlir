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
