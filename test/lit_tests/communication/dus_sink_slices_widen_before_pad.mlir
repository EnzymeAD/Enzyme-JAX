// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// `%t` (`tensor<15xf32>`) is read by a shifted slice `[0:14]` before a
// non-shifted slice `[1:15]` (with DUS offset 2, target extent 16). Shifted
// widening of `%t` by `(2, -1)` fails because `%sa` cannot emit a fallback
// inside a shifted recompute, so `widenSlice` widens `%t` non-shifted by
// `(1, 0)` and rotates the wide `%t` instead of failing on a sharded fallback
// pad; the second slice then reuses that wide `%t`.
sdy.mesh @mesh = <["x"=2]>
func.func @shifted_slice_before_nonshifted_slice(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %sb = stablehlo.slice %b [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %t = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<15xf32>
  %s0 = stablehlo.slice %t [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>) -> tensor<14xf32>
  %s1 = stablehlo.slice %t [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>) -> tensor<14xf32>
  %u = stablehlo.multiply %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @shifted_slice_before_nonshifted_slice
// CHECK-NOT: stablehlo.pad
// CHECK: %[[T:.+]] = stablehlo.add %arg1, %arg2 {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[R:.+]] = "enzymexla.rotate"(%[[T]]) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-NEXT: %[[U:.+]] = stablehlo.multiply %[[R]], %[[T]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[U]] [2:16]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// A shifted slice of an intermediate slice (`%v1 = slice %a [2:16]`): widening
// `%v1` non-shifted by `(2, 0)` recovers `%a` directly and serves `%v3` with a
// single rotation of `%a`.
sdy.mesh @mesh = <["x"=4]>
func.func @shifted_slice_of_slice(
    %dst: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xi32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %v1 = stablehlo.slice %a [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<14xi32>
  %v2 = stablehlo.slice %v1 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xi32>) -> tensor<13xi32>
  %v3 = stablehlo.slice %v1 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xi32>) -> tensor<13xi32>
  %u = stablehlo.multiply %v2, %v3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xi32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<13xi32>, tensor<i32>) -> tensor<16xi32>
  return %d : tensor<16xi32>
}

// CHECK-LABEL: func.func @shifted_slice_of_slice
// CHECK-NOT: stablehlo.pad
// CHECK: %[[R:.+]] = "enzymexla.rotate"(%arg1) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK-NEXT: %[[U:.+]] = stablehlo.multiply %arg1, %[[R]] {{.+}}: tensor<16xi32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[U]] [3:16]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// The non-shifted probe disables widening `PadOp` and `DynamicUpdateSliceOp`
// ancestors so shifted reads of pads/DUS are not widened into wider pads +
// rotations.
sdy.mesh @mesh = <["x"=2]>
func.func @do_not_widen_pad_ancestor_on_shifted_read(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %p = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %t = stablehlo.add %p, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %s = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @do_not_widen_pad_ancestor_on_shifted_read
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %{{.+}} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NEXT: return %[[D]]

// -----

// An unsharded intermediate widened non-shifted must not emit an
// `enzymexla.rotate` (which `rotate_spmd` would not lower); it rolls back the
// probe and uses the local fallback pad.
sdy.mesh @mesh = <["x"=2]>
func.func @do_not_rotate_unsharded_wide_value(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %sb = stablehlo.slice %b [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %t = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : tensor<15xf32>
  %s = stablehlo.slice %t [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<15xf32>) -> tensor<14xf32>
  %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @do_not_rotate_unsharded_wide_value
// CHECK-NOT: enzymexla.rotate
// CHECK: stablehlo.pad
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %{{.+}}
// CHECK-NEXT: return %[[D]]

// -----

// Widened unshifted, `%v1` is a rotation of `%a`, and the window then asks for
// a rotation of that: two collectives where the DUS moved two rows in one. The
// update is left alone.
sdy.mesh @mesh = <["x"=4]>
func.func @keep_update_when_rotations_cost_more(
    %dst: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xi32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %v1 = stablehlo.slice %a [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<15xi32>
  %v2 = stablehlo.slice %v1 [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xi32>) -> tensor<14xi32>
  %d = stablehlo.dynamic_update_slice %dst, %v2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<14xi32>, tensor<i32>) -> tensor<16xi32>
  return %d : tensor<16xi32>
}

// CHECK-LABEL: func.func @keep_update_when_rotations_cost_more
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[V1:.+]] = stablehlo.slice %arg1 [0:15]
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[V1]] [0:14]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[V2]]
// CHECK-NEXT: return %[[D]]
