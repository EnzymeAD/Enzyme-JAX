// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// On two devices the slices [1, 14) of %a and %b stay where they are: the
// first device keeps rows [1, 8), the second rows [8, 14). Only the update
// moves data, one row, to write them at offset 2. Computing the update on all
// of %dst would rotate both %a and %b, two exchanges for that one, so the
// update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @no_rotate_of_unmoved_slices(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %s0 = stablehlo.slice %a [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %s1 = stablehlo.slice %b [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_rotate_of_unmoved_slices
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<13xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// The slices [2, 15) each move a row already (the first device reads rows
// [2, 9)), and so does the update. A rotation of %a and of %b stands in for
// the exchanges of their slices, and the update no longer needs one.
sdy.mesh @mesh = <["x"=2]>
func.func @rotate_moved_slices(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s0 = stablehlo.slice %a [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %s1 = stablehlo.slice %b [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @rotate_moved_slices
// CHECK-DAG: %[[RA:.+]] = "enzymexla.rotate"(%arg1) <{amount = 2 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-DAG: %[[RB:.+]] = "enzymexla.rotate"(%arg2) <{amount = 2 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[U:.+]] = stablehlo.add %[[RA]], %[[RB]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[U]] [0:13]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]
// CHECK-NEXT: return %[[D]]

// -----

// The slice [1, 14) of %rot moves no data either, but %rot is a rotation
// already: the shift of the update folds into it, one exchange where the
// rotation and the update made two.
sdy.mesh @mesh = <["x"=2]>
func.func @fold_into_rotate(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %rot = "enzymexla.rotate"(%a) <{amount = 15 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %rot [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @fold_into_rotate
// CHECK: %[[R:.+]] = "enzymexla.rotate"(%arg1) <{amount = 14 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[U:.+]] = stablehlo.negate %[[R]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[U]] [2:15]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]
// CHECK-NEXT: return %[[D]]
