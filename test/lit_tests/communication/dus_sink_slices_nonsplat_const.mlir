// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A pad of a slice of a non-splat constant: widening the constant by
// (lo=-1, hi=+1) folds directly into a shifted/zero-padded constant rather than
// emitting an unfolded slice+pad that would re-trigger PadSinkSlicesComm forever.
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_slice_of_non_splat_const() -> tensor<16xf32> {
  %cst = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]> : tensor<16xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.slice %cst [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %p = stablehlo.pad %s, %zero, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  return %p : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_of_slice_of_non_splat_const
// CHECK-DAG: %[[ZERO:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<0.000000e+00> : tensor<16xf32>
// CHECK-DAG: %[[FOLDED:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<[2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01, 0.000000e+00]> : tensor<16xf32>
// CHECK-NOT: stablehlo.pad
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[FOLDED]], %[[ZERO]]
// CHECK-NEXT: return %[[SEL]]

// -----

// A DUS update combining a sliced argument with a shifted 2-D non-splat
// constant and a shifted i1 mask constant: both constants fold directly without
// creating unfolded PadOp(SliceOp(constant)) chains.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_with_shifted_non_splat_const(%base: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}, %a: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) -> tensor<2x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]]> : tensor<2x8xf32>
  %mask = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<[[true, false, true, false, true, false, true, false], [false, true, false, true, false, true, false, true]]> : tensor<2x8xi1>
  %sa = stablehlo.slice %a [0:2, 1:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2x8xf32>) -> tensor<2x7xf32>
  %sc = stablehlo.slice %cst [0:2, 1:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2x8xf32>) -> tensor<2x7xf32>
  %sm = stablehlo.slice %mask [0:2, 1:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2x8xi1>) -> tensor<2x7xi1>
  %u = stablehlo.select %sm, %sa, %sc {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<2x7xi1>, tensor<2x7xf32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2x8xf32>, tensor<2x7xf32>, tensor<i32>, tensor<i32>) -> tensor<2x8xf32>
  return %d : tensor<2x8xf32>
}

// CHECK-LABEL: func.func @dus_with_shifted_non_splat_const
// CHECK-DAG: %[[MASK:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<{{\[\[}}false, true, false, true, false, true, false, false], [true, false, true, false, true, false, true, false{{\]\]}}> : tensor<2x8xi1>
// CHECK-DAG: %[[CST:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} dense<{{\[\[}}2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 0.000000e+00], [1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01, 1.700000e+01, 1.800000e+01, 0.000000e+00{{\]\]}}> : tensor<2x8xf32>
// CHECK-NOT: stablehlo.pad
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 1 : i32}>
// CHECK: %[[SEL:.+]] = stablehlo.select %[[MASK]], %[[ROT]], %[[CST]]
// CHECK: %[[W:.+]] = stablehlo.slice %[[SEL]] [0:2, 0:7]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]
// CHECK-NEXT: return %[[D]]
