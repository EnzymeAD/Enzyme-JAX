// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 rotate_spmd=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// `%p` is computed from constants and is read one row to the right of the
// window. A pad is not recomputed on a shifted window, and `rotate_spmd` does
// not turn a rotation of a constant expression into a halo exchange. Shifting
// `%p` with signed edge padding avoids leaving an unlowered `enzymexla.rotate`
// and lets the DUS sink.
sdy.mesh @mesh = <["x"=2]>
func.func @pad_shifted_constant_expression(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %w = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]> : tensor<14xf32>
  %p = stablehlo.pad %w, %zero, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
  %sp = stablehlo.slice %p [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sa = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.multiply %sa, %sp {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_shifted_constant_expression
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[P:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [1], high = [1], interior = [0]
// CHECK-NEXT: %[[PS:.+]] = stablehlo.pad %[[P]], %{{.+}}, low = [-1], high = [1], interior = [0]
// CHECK-NEXT: %[[M:.+]] = stablehlo.multiply %arg1, %[[PS]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[M]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// `%n` is not sharded along dim 0 and is read at two windows of the same
// widened extent. Shifting its first widening locally with signed edge padding
// avoids an unlowered `enzymexla.rotate` and sinks the sharded DUS.
sdy.mesh @mesh = <["x"=2]>
func.func @pad_unsharded_same_extent_reuse(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %r: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s = stablehlo.slice %r [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %n = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : tensor<14xf32>
  %sl = stablehlo.slice %n [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %sr = stablehlo.slice %n [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_unsharded_same_extent_reuse
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[N:.+]] = stablehlo.negate %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : tensor<16xf32>
// CHECK-NEXT: %[[NS:.+]] = stablehlo.pad %[[N]], %{{.+}}, low = [-1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[N]], %[[NS]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [1:14]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// An unsharded leaf read shifted by one row shifts locally with signed edge
// padding instead of failing the DUS sink.
sdy.mesh @mesh = <["x"=2]>
func.func @pad_unsharded_shifted_leaf(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %r: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %sr = stablehlo.slice %r [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %n = stablehlo.negate %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %n, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_unsharded_shifted_leaf
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[RS:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [-1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK-NEXT: %[[N:.+]] = stablehlo.negate %[[RS]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[N]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// The window `[1, 17)` on `%r`, whose 14 rows are not sharded along dim 0, has
// another size than `%r`. One pad builds it: it drops the first row and adds
// three.
sdy.mesh @mesh = <["x"=2]>
func.func @pad_unsharded_other_extent(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %r: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %sr = stablehlo.slice %r [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %n = stablehlo.negate %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %n, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_unsharded_other_extent
// CHECK: %[[RS:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [-1], high = [3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK-NEXT: %[[N:.+]] = stablehlo.negate %[[RS]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[N]] [1:13]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]
