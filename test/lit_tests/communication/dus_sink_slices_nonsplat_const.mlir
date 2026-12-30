// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0},enzyme-hlo-generate-td{patterns=slice_simplify;pad_simplify(1024)},transform-interpreter,enzyme-hlo-remove-transform)" --split-input-file %s | FileCheck %s --check-prefix=FOLD

// A pad of a slice of a non-splat constant is how the widener shifts such a
// constant. Sinking it would build the same pad again, without end, so it is
// left as it is; `slice_simplify` and `pad_simplify` fold it.
sdy.mesh @mesh = <["y"=2]>
func.func @pad_of_slice_of_non_splat_const() -> tensor<16xf32> {
  %cst = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]> : tensor<16xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.slice %cst [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %p = stablehlo.pad %s, %zero, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  return %p : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_of_slice_of_non_splat_const
// CHECK: %[[S:.+]] = stablehlo.slice %{{.+}} [1:16]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[S]], %{{.+}}, low = [0], high = [1], interior = [0]
// CHECK-NEXT: return %[[P]]

// FOLD-LABEL: func.func @pad_of_slice_of_non_splat_const
// FOLD-NEXT: %[[C:.+]] = stablehlo.constant{{.*}}dense<[2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01, 0.000000e+00]> : tensor<16xf32>
// FOLD-NEXT: return %[[C]]

// -----

// The interior of a field with a halo, scaled by a table of constants, is
// read one row to each side of the window the update is written at. The
// update is computed at the full extent from the field and the table shifted
// each way: the field by moving its slices, the table by a slice and a pad.
sdy.mesh @mesh = <["y"=2]>
func.func @dus_of_shifted_non_splat_const(%base: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}, %field: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %table = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]> : tensor<16xf32>
  %a = stablehlo.slice %field [2:18] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<20xf32>) -> tensor<16xf32>
  %t = stablehlo.multiply %a, %table {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
  %hi = stablehlo.slice %t [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %lo = stablehlo.slice %t [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.subtract %hi, %lo {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @dus_of_shifted_non_splat_const
// CHECK: %[[TABLE:.+]] = stablehlo.constant {{.*}}dense<[1.000000e+00,
// CHECK: %[[S0:.+]] = stablehlo.slice %[[TABLE]] [0:15]
// CHECK-NEXT: %[[TLO:.+]] = stablehlo.pad %[[S0]], %{{.+}}, low = [1], high = [0], interior = [0]
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[TABLE]] [1:16]
// CHECK-NEXT: %[[THI:.+]] = stablehlo.pad %[[S1]], %{{.+}}, low = [0], high = [1], interior = [0]
// CHECK-NEXT: %[[FLO:.+]] = stablehlo.slice %arg1 [1:17]
// CHECK-NEXT: %[[FHI:.+]] = stablehlo.slice %arg1 [3:19]
// CHECK-NEXT: %[[LO:.+]] = stablehlo.multiply %[[FLO]], %[[TLO]]
// CHECK-NEXT: %[[HI:.+]] = stablehlo.multiply %[[FHI]], %[[THI]]
// CHECK-NEXT: %[[U:.+]] = stablehlo.subtract %[[HI]], %[[LO]]
// CHECK-NEXT: %[[W:.+]] = stablehlo.slice %[[U]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]
// CHECK-NEXT: return %[[D]]

// FOLD-LABEL: func.func @dus_of_shifted_non_splat_const
// FOLD-DAG: %[[TLO:.+]] = stablehlo.constant{{.*}}dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01]> : tensor<16xf32>
// FOLD-DAG: %[[THI:.+]] = stablehlo.constant{{.*}}dense<[2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01, 0.000000e+00]> : tensor<16xf32>
// FOLD-NOT: stablehlo.pad
// FOLD: %[[LO:.+]] = stablehlo.multiply %{{.+}}, %[[TLO]]
// FOLD-NEXT: %[[HI:.+]] = stablehlo.multiply %{{.+}}, %[[THI]]
// FOLD-NEXT: %[[U:.+]] = stablehlo.subtract %[[HI]], %[[LO]]
