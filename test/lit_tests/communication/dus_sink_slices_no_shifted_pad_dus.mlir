// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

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
