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
// windows, so nothing is rotated: two of the four slices then move data,
// where the two slices of the operands and the two reads of the concatenate
// did.
sdy.mesh @mesh = <["x"=2]>
func.func @recompute_shifted_concat_along_other_dim(
    %dst: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %a: tensor<20x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %b: tensor<20x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %p = stablehlo.slice %a [3:19, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<20x2xf32>) -> tensor<16x2xf32>
  %q = stablehlo.slice %b [3:19, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<20x2xf32>) -> tensor<16x2xf32>
  %v = stablehlo.concatenate %p, %q, dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x2xf32>, tensor<16x2xf32>) -> tensor<16x4xf32>
  %sl = stablehlo.slice %v [0:14, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<14x4xf32>
  %sr = stablehlo.slice %v [2:16, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<14x4xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<14x4xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i32>, tensor<i32>) -> tensor<16x4xf32>
  return %d : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @recompute_shifted_concat_along_other_dim
// CHECK-NOT: enzymexla.rotate
// CHECK-DAG: %[[AL:.+]] = stablehlo.slice %arg1 [2:18, 0:2]
// CHECK-DAG: %[[AR:.+]] = stablehlo.slice %arg1 [4:20, 0:2]
// CHECK-DAG: %[[BL:.+]] = stablehlo.slice %arg2 [2:18, 0:2]
// CHECK-DAG: %[[BR:.+]] = stablehlo.slice %arg2 [4:20, 0:2]
// CHECK-DAG: %[[CL:.+]] = stablehlo.concatenate %[[AL]], %[[BL]], dim = 1
// CHECK-DAG: %[[CR:.+]] = stablehlo.concatenate %[[AR]], %[[BR]], dim = 1
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[SUM:.+]] = stablehlo.add %[[CL]], %[[CR]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[SUM]] [1:15, 0:4]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]
